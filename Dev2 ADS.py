"""Simule et analyse l'imagerie d'une particule en marche aléatoire 2D.

Le script suit quatre étapes: simulation de la trajectoire, calcul du TA-MSD,
formation des images puis localisation du centroïde dans chaque image.
"""

# %% Dépendances
import warnings
from dataclasses import dataclass

from IPython.display import HTML
from matplotlib import animation
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as sig
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.special import erf


# %% Paramètres et simulation de la marche aléatoire


def simulate_random_walk(
    duration_s,
    sampling_frequency_hz,
    step_speed_um_per_second,
    random_seed,
):
    """Génère une marche aléatoire 2D et les grandeurs temporelles associées."""
    number_of_steps = duration_s * sampling_frequency_hz
    time_step = 1 / sampling_frequency_hz
    time_interval = np.arange(number_of_steps + 1) * time_step
    step_size = step_speed_um_per_second * time_step

    rng = np.random.default_rng(random_seed)
    step_directions = rng.choice([-1, 0, 1], size=(number_of_steps, 2))
    displacements = step_size * step_directions
    positions = np.vstack(
        (
            np.zeros((1, 2)),
            np.cumsum(displacements, axis=0),
        )
    )

    return (
        number_of_steps,
        time_step,
        time_interval,
        step_size,
        step_directions,
        displacements,
        positions,
    )


# Paramètres physiques de la trajectoire.
times = 180
increments_per_second = 500
step_speed_um_per_second = 1
seed = 42

(
    number_of_steps,
    time_step,
    time_interval,
    step_size,
    step_directions,
    displacements,
    positions,
) = simulate_random_walk(
    times,
    increments_per_second,
    step_speed_um_per_second,
    seed,
)

assert displacements.shape == (number_of_steps, 2)
assert np.isin(step_directions, [-1, 0, 1]).all()
assert np.isclose(
    step_size * increments_per_second,
    step_speed_um_per_second,
)

position_min = positions.min(axis=0)
position_max = positions.max(axis=0)
plot_center = (position_min + position_max) / 2
trajectory_span = (position_max - position_min).max()
plot_span = max(1.1 * trajectory_span, 10 * step_size)


def configure_trajectory_axes(axis):
    axis.set_xlim(plot_center[0] - plot_span / 2, plot_center[0] + plot_span / 2)
    axis.set_ylim(plot_center[1] - plot_span / 2, plot_center[1] + plot_span / 2)
    axis.set_aspect("equal", adjustable="box")
    axis.axhline(0, color="#30343f", linewidth=0.8)
    axis.axvline(0, color="#30343f", linewidth=0.8)
    axis.set_xlabel("x (µm)")
    axis.set_ylabel("y (µm)")
    axis.set_title(
        "Marche aléatoire 2D - "
        f"seed = {seed}, vitesse de pas = {step_speed_um_per_second:g} µm/s"
    )
    axis.grid(True, linestyle=":", alpha=0.45)


def plot_trajectory(trajectory_positions, duration_s):
    """Trace la trajectoire complète en distinguant départ et arrivée."""
    figure, axis = plt.subplots(figsize=(7, 7))
    configure_trajectory_axes(axis)
    axis.plot(
        trajectory_positions[:, 0],
        trajectory_positions[:, 1],
        color="#4f6d7a",
        linewidth=0.8,
        alpha=0.7,
        label="Trajectoire",
    )
    axis.scatter(
        0,
        0,
        s=100,
        color="#3a7d44",
        edgecolor="black",
        zorder=3,
        label="Départ",
    )
    axis.plot(
        trajectory_positions[-1, 0],
        trajectory_positions[-1, 1],
        marker="o",
        markersize=11,
        markerfacecolor="#d1495b",
        markeredgecolor="black",
        linestyle="none",
        zorder=4,
        label="Particule",
    )
    axis.text(
        0.02,
        0.97,
        f"t = {duration_s:.0f} s",
        transform=axis.transAxes,
        va="top",
    )
    axis.legend(loc="best")
    figure.tight_layout()
    return figure, axis


fig_trajectory, ax_trajectory = plot_trajectory(positions, times)

plt.show()


# %% Calcul du TA-MSD de la trajectoire simulée


def calculate_time_averaged_msd(trajectory_positions, sample_times):
    trajectory_positions = np.asarray(trajectory_positions, dtype=float)
    sample_times = np.asarray(sample_times, dtype=float)

    if trajectory_positions.ndim != 2:
        raise ValueError("Les positions doivent avoir la forme (temps, dimensions).")
    if len(trajectory_positions) != len(sample_times):
        raise ValueError("Il faut un temps par position.")
    if len(sample_times) < 3:
        raise ValueError("Au moins trois positions sont requises pour calculer le TA-MSD.")

    time_steps = np.diff(sample_times)
    if not np.allclose(time_steps, time_steps[0]):
        raise ValueError("Les temps doivent être uniformément espacés.")
    frame_dt = time_steps[0]
    if frame_dt <= 0:
        raise ValueError("Le pas temporel doit être strictement positif.")

    number_of_samples = len(trajectory_positions)
    maximum_lag = number_of_samples - 1
    lag_times = np.arange(maximum_lag + 1) * frame_dt
    msd_components = np.zeros((maximum_lag + 1, trajectory_positions.shape[1]))
    pair_counts = np.arange(number_of_samples, 0, -1)

    for lag in range(1, maximum_lag + 1):
        lag_displacements = (
            trajectory_positions[lag:] - trajectory_positions[:-lag]
        )
        msd_components[lag] = np.mean(lag_displacements**2, axis=0)

    return lag_times, msd_components, pair_counts


number_of_dimensions = positions.shape[1]
msd_time_interval, msd_components, msd_pair_counts = calculate_time_averaged_msd(
    positions,
    time_interval,
)
msd_x = msd_components[:, 0]
msd_y = msd_components[:, 1]
msd_total = msd_x + msd_y


def diffusion_model(time, diffusion_coefficient):
    return 2 * number_of_dimensions * diffusion_coefficient * time


def fit_diffusion_coefficient(
    lag_times,
    total_msd,
    expected_coefficient,
    model,
):
    """Ajuste un modèle diffusif sur le premier quart des décalages temporels."""
    maximum_fit_lag = max(2, (len(lag_times) - 1) // 4)
    fit_slice = slice(1, maximum_fit_lag + 1)
    fit_parameters, fit_covariance = curve_fit(
        model,
        lag_times[fit_slice],
        total_msd[fit_slice],
        p0=(expected_coefficient,),
        bounds=(0, np.inf),
    )

    diffusion_coefficient = fit_parameters[0]
    diffusion_coefficient_error = np.sqrt(fit_covariance[0, 0])
    fitted_msd = model(lag_times, diffusion_coefficient)

    residuals = total_msd[fit_slice] - fitted_msd[fit_slice]
    fitted_values = total_msd[fit_slice]
    r_squared = 1 - np.sum(residuals**2) / np.sum(
        (fitted_values - fitted_values.mean()) ** 2
    )

    return (
        maximum_fit_lag,
        diffusion_coefficient,
        diffusion_coefficient_error,
        fitted_msd,
        r_squared,
    )


expected_diffusion_coefficient = step_size**2 * increments_per_second / 3
(
    maximum_fit_lag,
    diffusion_coefficient,
    diffusion_coefficient_error,
    msd_fit,
    r_squared,
) = fit_diffusion_coefficient(
    msd_time_interval,
    msd_total,
    expected_diffusion_coefficient,
    diffusion_model,
)


def plot_msd(
    axis,
    lag_times,
    component_values,
    total_values,
    fitted_values,
    maximum_fit_lag,
    result_text,
    title,
):
    """Trace les composantes du TA-MSD, leur somme et le modèle ajusté."""
    axis.plot(
        lag_times,
        component_values[:, 0],
        color="#2a6fbb",
        linewidth=1.8,
        label=r"$MSD_x(\tau)=\langle[x(t+\tau)-x(t)]^2\rangle_t$",
    )
    axis.plot(
        lag_times,
        component_values[:, 1],
        color="#d1495b",
        linewidth=1.8,
        label=r"$MSD_y(\tau)=\langle[y(t+\tau)-y(t)]^2\rangle_t$",
    )
    axis.plot(
        lag_times,
        total_values,
        color="#3a7d44",
        linewidth=2,
        label=r"$MSD=MSD_x+MSD_y$",
    )
    axis.plot(
        lag_times[: maximum_fit_lag + 1],
        fitted_values[: maximum_fit_lag + 1],
        color="#20242c",
        linestyle="--",
        linewidth=2,
        label=r"Ajustement $MSD=2ND\tau$",
    )
    axis.text(
        0.04,
        0.96,
        result_text,
        transform=axis.transAxes,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    axis.set(
        xlabel="Décalage temporel τ (s)",
        ylabel="Déplacement quadratique moyen (µm²)",
        title=title,
    )
    axis.grid(True, linestyle=":", alpha=0.45)
    axis.legend(loc="lower right")


trajectory_msd_result_text = (
    f"N = {number_of_dimensions}\n"
    f"D = ({diffusion_coefficient:.3e} ± "
    f"{diffusion_coefficient_error:.1e}) µm²/s\n"
    f"R² = {r_squared:.4f}\n"
    f"TA-MSD, seed = {seed}\n"
    f"Fit sur {maximum_fit_lag} lags ({msd_time_interval[maximum_fit_lag]:g} s)"
)
trajectory_msd_title = (
    "TA-MSD de la marche aléatoire 2D - "
    f"vitesse de pas = {step_speed_um_per_second:g} µm/s"
)

fig_msd, ax_msd = plt.subplots(figsize=(9, 6))
plot_msd(
    ax_msd,
    msd_time_interval,
    msd_components,
    msd_total,
    msd_fit,
    maximum_fit_lag,
    trajectory_msd_result_text,
    trajectory_msd_title,
)
fig_msd.tight_layout()

plt.show()

print(
    f"Diffusion de la trajectoire simulée : "
    f"D = ({diffusion_coefficient:.3e} ± "
    f"{diffusion_coefficient_error:.1e}) µm²/s"
)
# %% Animation de la trajectoire simulée


def sample_trajectory_for_animation(
    step_displacements,
    trajectory_positions,
    steps_per_frame,
):
    """Regroupe les pas fins pour produire une position par image animée."""
    number_of_steps = len(step_displacements)
    frame_indices = np.arange(0, number_of_steps + 1, steps_per_frame)
    if frame_indices[-1] != number_of_steps:
        frame_indices = np.append(frame_indices, number_of_steps)

    frame_displacements = np.add.reduceat(
        step_displacements,
        np.arange(0, number_of_steps, steps_per_frame),
        axis=0,
    )
    frame_positions = np.vstack(
        (
            np.zeros((1, 2), dtype=int),
            np.cumsum(frame_displacements, axis=0),
        )
    )

    assert len(frame_indices) == len(frame_positions)
    assert np.allclose(frame_positions, trajectory_positions[frame_indices])
    assert frame_indices[-1] == number_of_steps

    return frame_indices, frame_positions


frame_indices, second_positions = sample_trajectory_for_animation(
    displacements,
    positions,
    increments_per_second,
)

animation_fps = 1
fig_animation, ax_animation = plt.subplots(figsize=(7, 7))
configure_trajectory_axes(ax_animation)

trajectory_line, = ax_animation.plot(
    [],
    [],
    color="#4f6d7a",
    linewidth=0.8,
    alpha=0.7,
    label="Trajectoire",
)
ax_animation.scatter(
    0,
    0,
    s=100,
    color="#3a7d44",
    edgecolor="black",
    zorder=3,
    label="Départ",
)
particle, = ax_animation.plot(
    [],
    [],
    marker="o",
    markersize=11,
    markerfacecolor="#d1495b",
    markeredgecolor="black",
    linestyle="none",
    zorder=4,
    label="Particule",
)
time_text = ax_animation.text(
    0.02,
    0.97,
    "",
    transform=ax_animation.transAxes,
    va="top",
)
ax_animation.legend(loc="best")
fig_animation.tight_layout()


def update_animation(frame_number):
    position_index = frame_indices[frame_number]
    trajectory_line.set_data(
        positions[: position_index + 1, 0],
        positions[: position_index + 1, 1],
    )
    particle.set_data(
        [second_positions[frame_number, 0]],
        [second_positions[frame_number, 1]],
    )
    time_text.set_text(f"t = {time_interval[position_index]:.0f} s")
    return trajectory_line, particle, time_text


def animation_to_html(animation_object, frames_per_second, embed_limit_mb):
    """Convertit une animation en vidéo HTML5, ou en JavaScript sans ffmpeg."""
    plt.rcParams["animation.embed_limit"] = embed_limit_mb
    if animation.writers.is_available("ffmpeg"):
        animation_html = animation_object.to_html5_video()
    else:
        animation_html = animation_object.to_jshtml(
            fps=frames_per_second,
            default_mode="once",
        )
    return HTML(animation_html)


particle_animation = animation.FuncAnimation(
    fig_animation,
    update_animation,
    frames=len(frame_indices),
    interval=1000,
    blit=True,
    repeat=False,
)

plt.close(fig_animation)
animation_to_html(particle_animation, animation_fps, 50)
# %% Modèle optique: plan objet et fonction d'étalement du point
# Quatre paramètres contrôlent l'image: la taille des pixels, le rayon e² de la
# PSF, l'intensité de l'émetteur et le bruit de fond. Le plan objet associe à
# chaque pixel le flux de photons émis avant leur propagation par la PSF.

def object_plane_creator(FOV, Px_size, intensities, positions):
    """Creates a numpy array representing the object being observed according to the projection of the camera's pixels on the object plane.

    Args:
        FOV (_float_): The width of the field of view of the camera's detector in the object plane, in meters. Assumes a square FOV.
        Px_size (_float_): The width of a pixel in the object plane, in meters. Assumes square pixels.
        intensities (_1D array / list of floats_): A list containing the intensities of each emitter placed in frame in photons per second.
        positions (_2D array / list of tuples_): A list containing (x, y) tuples containing floats that represent the position of each emitter in meters relative to the upper left corner of the detector. Each float in the tuple should not be larger than the specified FOV value.

    Returns:
        _2D array_: The 2D array representing the real objects in the object plane of the simulated system. Each pixel has a value associated with the amount of photons emitted from it each second.
    """
    Px_num = round(FOV/Px_size) #finds the number of pixels in the FOV
    obj_plane = np.zeros((Px_num, Px_num)) #creates an empty object plane
    for i in range(len(intensities)): #places the emitters in the object plane
        location = round(positions[i][0]/Px_size), round(positions[i][1]/Px_size)
        obj_plane[location[0],location[1]] += intensities[i]
    return obj_plane

#this is a gaussian psf
def gauss_psf_builder(e2_radius, Px_size, padding, det_prob):
    """Creates a numpy array representing the gaussian point spread function of a system, then normalizes it across space and multiplies 
    it by the probability of detection. The resulting function is a representation of the fraction of emitted photons recieved on each pixel 
    of the image plane when looking at a single pixel in the object plane.

    Args:
        e2_radius (_float_): The radius of the PSF where the exponential in its formula equals e^(-2), in meters and in the object plane. Assumes a radially symmetrical PSF.
        Px_size (_float_): The width of a pixel in the object plane, in meters. Assumes square pixels
        padding (_int_): The amount of times the e2_radius of the psf should fit in the length and width array representing the psf. Larger intergers result in values closer to 0 around the edges of the array, but slow down processing. A value of 6 or higher is recommended.
        det_prob (_float_): Number between 1 and 0 that represents the probability that a photon emitted in the object plane is collected and detected in the system.

    Returns:
        _2D array_: the 2D array representing the psf in the system on the object plane of the simulated system. Each pixel has a value associated with the probability of recieving a photon emitted from the emitting point being looked at. The entire array is normalized so its sum is equal to the specified detection probability.
    """
    psf_px =  round(padding * e2_radius/Px_size) #finds how many pixels wide the array is
    if psf_px % 2 == 0: #forces an odd size so the gaussian peak sits on the central pixel
        psf_px += 1     #(avoids the half-pixel shift introduced by 'same' convolution with an even kernel)
    base = np.ones((psf_px, psf_px)) #Creates a base array of ones
    psf_prob_mask = np.exp(-2*((np.arange(0, psf_px, 1)-(psf_px-1)/2)/(e2_radius/Px_size))**2) #Generates a 1D gaussian profile for the PSF
    twoD_psf = np.swapaxes(base*psf_prob_mask[:,np.newaxis], 0, 1)*psf_prob_mask[:,np.newaxis] #Multiplies the array along its two axis by the gaussian profile
    twoD_psf = det_prob*twoD_psf / np.sum(twoD_psf) #Normalizes the array so it's sum over all of space (here all of its elements) is equal to detection probability
    return twoD_psf


object_plane = object_plane_creator(0.01, 100e-06, [10000], [(0.005, 0.005)])
psf = gauss_psf_builder(500e-06, 100e-06, 6, 0.6)
plt.imshow(object_plane, interpolation='none')
plt.show()
plt.imshow(psf, interpolation='none')
plt.colorbar()
plt.show()
# %% Formation d'une image avec bruit photonique et bruit gaussien
def take_image(obj_plane, twoD_psf, exp_time):
    """Creates an array representing the image created by the simulated system while taking into account the photon shot noise. This image does not include noise from sources other than the observed emitters in the object field.

    Args:
        obj_plane (_2D array_): The array representing the object plane of the system with pixel intensities representing the emission on each pixel in photons per second.
        twoD_psf (_2D_array_): The array representing the psf of the system, with each pixel value being a probability of collecting a photon emitted by a single pixel in the object plane.
        exp_time (_float_): The time during which photons are accumulated on the detector of the system, in seconds.

    Returns:
        _2D array_: The image taken by the simulated system, constructed while including the contribution of photon shot noise. The value of each pixel represents the amount of photons recieved on it.
    """
    im_plane = sig.convolve(obj_plane, twoD_psf, "same") #This creates an image where each pixel is the expected number of detected photons per second on that pixel
    
    im_plane[im_plane < 0] = 0 #Resets numerical errors that might have gone negative to a value of 0
    
    im_plane = np.random.poisson(im_plane*exp_time) 
    # The above line determines a random number of photons for each pixel using a poisson distribution
    # with an expected value of (photon/s)*exposure.
    
    return im_plane

def gaussian_noise_generator(image, mean, exp_time, std):
    """Adds a layer of gaussian noise on the image, with the average intensity determined by the average noise counts per second per pixel and the variation determined by the standard deviation of the noise.

    Args:
        image (2D_array): The image on which the noise is added.
        mean (_float_): The average number of noise counts on each pixel per second. If the noise is time-independant, use the average number of noise counts per pixel.
        exp_time (_float_): The time during which photons are accumulated on the detector of the system, in seconds. If the noise is time-independant, use 1.
        std (_float_): The standard deviation of the noise distribution.

    Returns:
        _2D array_: An array repesenting the image with the added gaussian noise counts. The value of each pixel is the number of counts on the pixel, including signal and noise counts.
    """
    noise = np.random.normal(mean*exp_time, std, np.shape(image))
    return image+noise


# %% Exemple d'image pour un émetteur immobile
# Paramètres de l'acquisition et du système optique, en unités SI.
integration_time = 2
FOV = 0.05e-4
pixel_size = 0.05e-06
emission = 10000
PSF_e2 = 0.2e-6
det_prob = 0.3

object_plane = object_plane_creator(
    FOV,
    pixel_size,
    [emission],
    [(FOV / 2, FOV / 2)],
)

# Paramètres du bruit temporel dépendant de la durée de pose.
td_noise_counts = 100  # Comptages par pixel et par seconde.
td_sigma = 10

psf = gauss_psf_builder(PSF_e2, pixel_size, 6, det_prob)
image_plane = take_image(object_plane, psf, integration_time)
image_plane = gaussian_noise_generator(
    image_plane,
    td_noise_counts,
    integration_time,
    td_sigma,
)

fig_static_image, ax_static_image = plt.subplots(figsize=(10, 10))
fig_static_image.subplots_adjust(bottom=0.3)
static_image_artist = ax_static_image.imshow(image_plane, interpolation="none")
fig_static_image.colorbar(static_image_artist, ax=ax_static_image)
ax_static_image.set_title(
    f"Émission = {emission} photons/s, intégration = {integration_time} s, "
    f"rayon PSF = {round(PSF_e2 / pixel_size)} pixels"
)
plt.show()


# %% Film du plan image pour la particule en mouvement


@dataclass(frozen=True)
class ImageSequence:
    """Images simulées et métadonnées temporelles associées."""

    frames: np.ndarray
    photon_counts: np.ndarray
    durations_s: np.ndarray
    start_times_s: np.ndarray
    end_times_s: np.ndarray
    in_fov_fractions: np.ndarray
    reference_positions_um: np.ndarray
    field_of_view_m: float

    @property
    def mid_times_s(self):
        return (self.start_times_s + self.end_times_s) / 2

    @property
    def duration_s(self):
        return self.durations_s.sum()

    @property
    def fps(self):
        return len(self.frames) / self.duration_s


def simulate_image_sequence(
    trajectory_positions_um,
    number_of_steps,
    time_step_s,
    exposure_time_s,
    field_of_view_m,
    pixel_size_m,
    emission_rate,
    psf,
    noise_rate,
    noise_std,
    random_seed,
):
    """Intègre la trajectoire pendant chaque pose et forme les images bruitées."""
    image_pixels = round(field_of_view_m / pixel_size_m)
    actual_field_of_view_m = image_pixels * pixel_size_m
    half_field_of_view_m = actual_field_of_view_m / 2
    samples_per_exposure = max(1, int(round(exposure_time_s / time_step_s)))

    frames = []
    photon_counts = []
    durations_s = []
    start_times_s = []
    end_times_s = []
    in_fov_fractions = []
    reference_positions_um = []
    in_fov_sample_count = 0
    integrated_emitted_photons = 0.0

    np.random.seed(random_seed)

    for start_index in range(0, number_of_steps, samples_per_exposure):
        stop_index = min(start_index + samples_per_exposure, number_of_steps)
        frame_positions_um = trajectory_positions_um[start_index:stop_index]
        frame_duration_s = (stop_index - start_index) * time_step_s

        frame_positions_m = frame_positions_um * 1e-6
        in_fov = np.all(
            (frame_positions_m >= -half_field_of_view_m)
            & (frame_positions_m < half_field_of_view_m),
            axis=1,
        )
        visible_positions_m = frame_positions_m[in_fov]
        detector_pixels = np.floor(
            (
                np.column_stack(
                    (visible_positions_m[:, 1], visible_positions_m[:, 0])
                )
                + half_field_of_view_m
            )
            / pixel_size_m
        ).astype(int)

        assert np.all((detector_pixels >= 0) & (detector_pixels < image_pixels))
        occupied_pixels, dwell_counts = np.unique(
            detector_pixels,
            axis=0,
            return_counts=True,
        )
        time_averaged_intensities = (
            emission_rate * dwell_counts / len(frame_positions_um)
        )
        frame_object_plane = object_plane_creator(
            actual_field_of_view_m,
            pixel_size_m,
            time_averaged_intensities,
            occupied_pixels * pixel_size_m,
        )
        signal_frame = take_image(
            frame_object_plane,
            psf,
            frame_duration_s,
        )
        noisy_frame = gaussian_noise_generator(
            signal_frame,
            noise_rate,
            frame_duration_s,
            noise_std,
        )

        frames.append(noisy_frame)
        photon_counts.append(signal_frame.sum())
        durations_s.append(frame_duration_s)
        start_times_s.append(start_index * time_step_s)
        end_times_s.append(stop_index * time_step_s)
        in_fov_fractions.append(np.mean(in_fov))
        if in_fov.any():
            reference_positions_um.append(frame_positions_um[in_fov].mean(axis=0))
        else:
            reference_positions_um.append((np.nan, np.nan))
        in_fov_sample_count += np.count_nonzero(in_fov)
        integrated_emitted_photons += frame_object_plane.sum() * frame_duration_s

    sequence = ImageSequence(
        frames=np.stack(frames),
        photon_counts=np.asarray(photon_counts, dtype=float),
        durations_s=np.asarray(durations_s),
        start_times_s=np.asarray(start_times_s),
        end_times_s=np.asarray(end_times_s),
        in_fov_fractions=np.asarray(in_fov_fractions),
        reference_positions_um=np.asarray(reference_positions_um),
        field_of_view_m=actual_field_of_view_m,
    )

    expected_duration_s = number_of_steps * time_step_s
    in_fov_time_s = in_fov_sample_count * time_step_s
    assert np.isclose(sequence.duration_s, expected_duration_s)
    assert np.isclose(len(sequence.frames) / sequence.fps, expected_duration_s)
    assert np.isclose(integrated_emitted_photons, emission_rate * in_fov_time_s)

    return sequence


trajectory_psf_radius = PSF_e2
trajectory_psf = gauss_psf_builder(
    trajectory_psf_radius,
    pixel_size,
    6,
    det_prob,
)

image_sequence = simulate_image_sequence(
    positions,
    number_of_steps,
    time_step,
    integration_time,
    FOV,
    pixel_size,
    emission,
    trajectory_psf,
    td_noise_counts,
    td_sigma,
    seed,
)

image_frames = image_sequence.frames
frame_photon_counts = image_sequence.photon_counts
frame_durations = image_sequence.durations_s
frame_start_times = image_sequence.start_times_s
frame_end_times = image_sequence.end_times_s
frame_in_fov_fractions = image_sequence.in_fov_fractions
frame_reference_positions_um = image_sequence.reference_positions_um
frame_mid_times = image_sequence.mid_times_s
movie_duration = image_sequence.duration_s
movie_fps = image_sequence.fps

trajectory_fov = image_sequence.field_of_view_m
trajectory_fov_um = trajectory_fov * 1e6
half_fov = trajectory_fov / 2


# %% Localisation sous-pixel des centroïdes
localization_sigma_px = PSF_e2 / (2 * pixel_size)
localization_roi_half_width = max(4, int(np.ceil(4 * localization_sigma_px)))


def pixel_integrated_gaussian(
    pixel_coordinates,
    total_photons,
    x_centroid_px,
    y_centroid_px,
    sigma_px,
    background,
):
    pixel_x, pixel_y = pixel_coordinates
    denominator = np.sqrt(2) * sigma_px
    fraction_x = 0.5 * (
        erf((pixel_x + 0.5 - x_centroid_px) / denominator)
        - erf((pixel_x - 0.5 - x_centroid_px) / denominator)
    )
    fraction_y = 0.5 * (
        erf((pixel_y + 0.5 - y_centroid_px) / denominator)
        - erf((pixel_y - 0.5 - y_centroid_px) / denominator)
    )
    return background + total_photons * fraction_x * fraction_y


@dataclass(frozen=True)
class LocalizationResults:
    """Paramètres ajustés et incertitudes obtenus pour chaque image."""

    positions_um: np.ndarray
    uncertainties_nm: np.ndarray
    photon_counts: np.ndarray
    psf_sigmas_um: np.ndarray
    backgrounds: np.ndarray
    background_noise: np.ndarray

    @property
    def success(self):
        return np.isfinite(self.positions_um).all(axis=1)


def fit_centroid_in_frame(frame, expected_sigma_px, roi_half_width):
    """Ajuste une gaussienne pixel-intégrée autour du pixel le plus lumineux."""
    background_initial = np.median(frame)
    background_mad = np.median(np.abs(frame - background_initial))
    background_std = max(1.4826 * background_mad, np.finfo(float).eps)
    peak_row, peak_column = np.unravel_index(np.argmax(frame), frame.shape)

    if frame[peak_row, peak_column] - background_initial <= 6 * background_std:
        return None, None, background_std

    row_min = max(0, peak_row - roi_half_width)
    row_max = min(frame.shape[0], peak_row + roi_half_width + 1)
    column_min = max(0, peak_column - roi_half_width)
    column_max = min(frame.shape[1], peak_column + roi_half_width + 1)

    roi = frame[row_min:row_max, column_min:column_max]
    roi_y, roi_x = np.mgrid[row_min:row_max, column_min:column_max]
    positive_signal = np.clip(roi - background_initial, 0, None)
    initial_photons = positive_signal.sum()
    if initial_photons <= 0:
        return None, None, background_std

    initial_x = np.sum(roi_x * positive_signal) / initial_photons
    initial_y = np.sum(roi_y * positive_signal) / initial_photons
    lower_bounds = (
        0,
        column_min - 0.5,
        row_min - 0.5,
        0.5,
        -np.inf,
    )
    upper_bounds = (
        np.inf,
        column_max - 0.5,
        row_max - 0.5,
        roi_half_width,
        np.inf,
    )
    initial_parameters = (
        initial_photons,
        np.clip(initial_x, lower_bounds[1] + 1e-6, upper_bounds[1] - 1e-6),
        np.clip(initial_y, lower_bounds[2] + 1e-6, upper_bounds[2] - 1e-6),
        expected_sigma_px,
        background_initial,
    )
    fit_standard_deviation = np.sqrt(positive_signal + background_std**2)
    fit_coordinates = np.vstack((roi_x.ravel(), roi_y.ravel()))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            fit_parameters, fit_covariance = curve_fit(
                pixel_integrated_gaussian,
                fit_coordinates,
                roi.ravel(),
                p0=initial_parameters,
                sigma=fit_standard_deviation.ravel(),
                absolute_sigma=True,
                bounds=(lower_bounds, upper_bounds),
                maxfev=20_000,
            )
    except (RuntimeError, ValueError, FloatingPointError):
        return None, None, background_std

    return fit_parameters, fit_covariance, background_std


def localize_centroids(
    frames,
    expected_sigma_px,
    roi_half_width,
    pixel_size_m,
    half_field_of_view_m,
):
    """Localise le centroïde dans chaque image et conserve les ajustements valides."""
    number_of_frames = len(frames)
    positions_um = np.full((number_of_frames, 2), np.nan)
    uncertainties_nm = np.full((number_of_frames, 2), np.nan)
    photon_counts = np.full(number_of_frames, np.nan)
    psf_sigmas_um = np.full(number_of_frames, np.nan)
    backgrounds = np.full(number_of_frames, np.nan)
    background_noise = np.full(number_of_frames, np.nan)

    for frame_number, frame in enumerate(frames):
        fit_parameters, fit_covariance, background_std = fit_centroid_in_frame(
            frame,
            expected_sigma_px,
            roi_half_width,
        )
        background_noise[frame_number] = background_std
        if fit_parameters is None:
            continue

        fitted_photons, x_centroid_px, y_centroid_px, sigma_px, background = (
            fit_parameters
        )
        positions_um[frame_number] = (
            (np.array([x_centroid_px, y_centroid_px]) + 0.5) * pixel_size_m
            - half_field_of_view_m
        ) * 1e6
        parameter_errors = np.sqrt(np.clip(np.diag(fit_covariance), 0, None))
        if np.isfinite(parameter_errors[[1, 2]]).all():
            uncertainties_nm[frame_number] = (
                parameter_errors[[1, 2]] * pixel_size_m * 1e9
            )
        photon_counts[frame_number] = fitted_photons
        psf_sigmas_um[frame_number] = sigma_px * pixel_size_m * 1e6
        backgrounds[frame_number] = background

    results = LocalizationResults(
        positions_um=positions_um,
        uncertainties_nm=uncertainties_nm,
        photon_counts=photon_counts,
        psf_sigmas_um=psf_sigmas_um,
        backgrounds=backgrounds,
        background_noise=background_noise,
    )
    if not results.success.any():
        raise RuntimeError("Aucune particule n'a été détectée dans les frames.")

    return results


def calculate_localization_metrics(
    localization_results,
    reference_positions_um,
    pixel_size_m,
    psf_e2_radius_m,
):
    """Calcule l'erreur théorique, les erreurs observées et leurs RMSE."""
    pixel_size_um = pixel_size_m * 1e6
    psf_sigma_um = psf_e2_radius_m * 1e6 / 2
    mean_squared_error_um2 = np.full(
        len(localization_results.positions_um),
        np.nan,
    )
    valid_photon_count = (
        localization_results.success & (localization_results.photon_counts > 0)
    )
    mean_squared_error_um2[valid_photon_count] = (
        (psf_sigma_um**2 + pixel_size_um**2 / 12)
        / localization_results.photon_counts[valid_photon_count]
        + 8
        * np.pi
        * psf_sigma_um**4
        * localization_results.background_noise[valid_photon_count] ** 2
        / (
            pixel_size_um**2
            * localization_results.photon_counts[valid_photon_count] ** 2
        )
    )

    errors_nm = (
        localization_results.positions_um - reference_positions_um
    ) * 1e3
    valid_comparison = localization_results.success & np.isfinite(
        reference_positions_um
    ).all(axis=1)
    coordinate_rmse_nm = np.sqrt(
        np.mean(errors_nm[valid_comparison] ** 2, axis=0)
    )
    radial_rmse_nm = np.sqrt(
        np.mean(np.sum(errors_nm[valid_comparison] ** 2, axis=1))
    )

    return mean_squared_error_um2, errors_nm, coordinate_rmse_nm, radial_rmse_nm


localization_results = localize_centroids(
    image_frames,
    localization_sigma_px,
    localization_roi_half_width,
    pixel_size,
    half_fov,
)

number_of_frames = len(image_frames)
centroid_positions_um = localization_results.positions_um
centroid_uncertainties_nm = localization_results.uncertainties_nm
fitted_photon_counts = localization_results.photon_counts
fitted_psf_sigmas_um = localization_results.psf_sigmas_um
fitted_backgrounds = localization_results.backgrounds
frame_background_noise = localization_results.background_noise
centroid_fit_success = localization_results.success

(
    mean_squared_localization_error_um2,
    localization_errors_nm,
    coordinate_rmse_nm,
    radial_rmse_nm,
) = calculate_localization_metrics(
    localization_results,
    frame_reference_positions_um,
    pixel_size,
    PSF_e2,
)


# %% Précision de localisation et TA-MSD de la trajectoire reconstruite
centroid_result_columns = (
    "frame",
    "time_s",
    "x_um",
    "y_um",
    "sigma_x_nm",
    "sigma_y_nm",
)
centroid_results = np.column_stack(
    (
        np.arange(number_of_frames),
        frame_mid_times,
        centroid_positions_um,
        centroid_uncertainties_nm,
    )
)

image_positions_um = centroid_positions_um[centroid_fit_success]
image_times_s = (
    frame_mid_times[centroid_fit_success]
    - frame_mid_times[centroid_fit_success][0]
)
image_time_interval, image_msd_components, image_msd_pair_counts = (
    calculate_time_averaged_msd(image_positions_um, image_times_s)
)
image_number_of_dimensions = image_positions_um.shape[1]
image_msd_total = image_msd_components.sum(axis=1)


def image_diffusion_model(time, diffusion_coefficient):
    return 2 * image_number_of_dimensions * diffusion_coefficient * time


image_expected_diffusion_coefficient = step_size**2 * increments_per_second / 3
(
    image_maximum_fit_lag,
    image_diffusion_coefficient,
    image_diffusion_coefficient_error,
    image_msd_fit,
    image_msd_r_squared,
) = fit_diffusion_coefficient(
    image_time_interval,
    image_msd_total,
    image_expected_diffusion_coefficient,
    image_diffusion_model,
)

fig_localization, (ax_centroids, ax_image_msd) = plt.subplots(
    1,
    2,
    figsize=(13, 5),
)
ax_centroids.plot(
    frame_reference_positions_um[:, 0],
    frame_reference_positions_um[:, 1],
    color="0.7",
    linewidth=1,
    label="Centroïde réel pendant la pose",
)
centroid_scatter = ax_centroids.scatter(
    centroid_positions_um[centroid_fit_success, 0],
    centroid_positions_um[centroid_fit_success, 1],
    c=frame_mid_times[centroid_fit_success],
    s=22,
    cmap="viridis",
    label="Centroïde calculé",
)
ax_centroids.set(
    xlabel="x (µm)",
    ylabel="y (µm)",
    title="Localisation du centroïde par frame",
)
ax_centroids.set_aspect("equal", adjustable="box")
ax_centroids.grid(True, linestyle=":", alpha=0.45)
ax_centroids.legend(loc="best")
fig_localization.colorbar(centroid_scatter, ax=ax_centroids, label="Temps (s)")

image_msd_result_text = (
    f"N = {image_number_of_dimensions}\n"
    f"D = ({image_diffusion_coefficient:.3e} ± "
    f"{image_diffusion_coefficient_error:.1e}) µm²/s\n"
    f"R² = {image_msd_r_squared:.4f}\n"
    "TA-MSD des centroïdes, 1 trajectoire\n"
    f"Fit sur {image_maximum_fit_lag} lags "
    f"({image_time_interval[image_maximum_fit_lag]:g} s)"
)
plot_msd(
    ax_image_msd,
    image_time_interval,
    image_msd_components,
    image_msd_total,
    image_msd_fit,
    image_maximum_fit_lag,
    image_msd_result_text,
    "TA-MSD des centroïdes du plan image",
)
fig_localization.tight_layout()
plt.show()

print(f"Ajustements valides : {centroid_fit_success.sum()}/{number_of_frames}")
print(
    f"RMSE de localisation : x = {coordinate_rmse_nm[0]:.1f} nm, "
    f"y = {coordinate_rmse_nm[1]:.1f} nm, radial = {radial_rmse_nm:.1f} nm"
)
print(
    f"Diffusion mesurée dans le plan image : "
    f"D = ({image_diffusion_coefficient:.3e} ± "
    f"{image_diffusion_coefficient_error:.1e}) µm²/s"
)
# %% Animation des images et des centroïdes localisés

assert len(centroid_positions_um) == len(image_frames)
assert len(frame_start_times) == len(image_frames)

fig_image_movie, ax_image_movie = plt.subplots(figsize=(7, 7))
image_artist = ax_image_movie.imshow(
    image_frames[0],
    origin="lower",
    extent=(
        -trajectory_fov_um / 2,
        trajectory_fov_um / 2,
        -trajectory_fov_um / 2,
        trajectory_fov_um / 2,
    ),
    interpolation="none",
)
ax_image_movie.scatter(
    positions[0, 0],
    positions[0, 1],
    s=80,
    color="black",
    label="Départ",
)
centroid_marker, = ax_image_movie.plot(
    [],
    [],
    marker="x",
    markersize=16,
    markeredgewidth=2.5,
    color="red",
    linestyle="none",
    label="Centroïde calculé",
)
movie_time_text = ax_image_movie.text(
    0.02,
    0.98,
    "",
    transform=ax_image_movie.transAxes,
    va="top",
    color="white",
    bbox={"facecolor": "black", "alpha": 0.72, "edgecolor": "none"},
)
ax_image_movie.set(
    xlabel="x (µm)",
    ylabel="y (µm)",
    title=(
        "Localisation du centroïde dans le plan image\n"
        f"pose = {integration_time:g} s, durée du film = {movie_duration:g} s"
    ),
)
ax_image_movie.legend(loc="upper right")
fig_image_movie.colorbar(
    image_artist,
    ax=ax_image_movie,
    label="Photons détectés par pixel et par pose",
)
fig_image_movie.tight_layout()


def update_image_movie(frame_number):
    image_artist.set_data(image_frames[frame_number])

    if centroid_fit_success[frame_number]:
        centroid_x_um, centroid_y_um = centroid_positions_um[frame_number]
        centroid_marker.set_data([centroid_x_um], [centroid_y_um])
        localization_error_nm = (
            np.sqrt(mean_squared_localization_error_um2[frame_number]) * 1e3
        )
        centroid_text = (
            f"x_c = {centroid_x_um:.4f} µm\n"
            f"y_c = {centroid_y_um:.4f} µm\n"
            f"Δx_rms = {localization_error_nm:.1f} nm"
        )
    else:
        centroid_marker.set_data([], [])
        centroid_text = "Centroïde non détecté"

    movie_time_text.set_text(
        f"Frame {frame_number + 1}/{len(image_frames)}\n"
        f"t = {frame_start_times[frame_number]:g}–"
        f"{frame_end_times[frame_number]:g} s\n"
        f"N_ajusté = {fitted_photon_counts[frame_number]:.0f} photons\n"
        f"{centroid_text}"
    )
    return image_artist, centroid_marker, movie_time_text


image_movie = animation.FuncAnimation(
    fig_image_movie,
    update_image_movie,
    frames=len(image_frames),
    interval=1000 / movie_fps,
    blit=True,
    repeat=False,
)

plt.close(fig_image_movie)
animation_to_html(image_movie, movie_fps, 100)