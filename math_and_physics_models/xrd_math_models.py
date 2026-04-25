import numpy as np
from scipy import optimize

"""
XRD peak fitting using a pseudo-Voigt profile.

The pseudo-Voigt function approximates the Voigt profile (Gaussian–
Lorentzian convolution) as a linear combination of Gaussian and
Lorentzian components. The fit quality is evaluated via the root mean
square error (RMSE), which is minimized using scipy.optimize.
"""


def gaussian_f(x, A, center, sigma):
    return A * np.exp(-0.5 * ((x - center) / sigma)**2)


def lorentzian_f(x, A, center, gamma):
    return A * (gamma**2) / ((x - center)**2 + gamma**2)


def pseudo_voigt_f(x, A, center, fwhm, eta):
    # fwhm -> sigma, gamma
    sigma = fwhm / (2*np.sqrt(2*np.log(2)))  # Gaussian sigma
    gamma = fwhm / 2.0                       # Lorentzian HWHM
    return eta * lorentzian_f(x, A, center, gamma) + (1 - eta) * gaussian_f(x, A, center, sigma)


def background_f(x, m, background_at_x0, background_reference_two_theta_deg):
    return m * (x - background_reference_two_theta_deg) + background_at_x0


def doublet_model_f(params, x, lam_k1, lam_k2, ratio, background_reference_two_theta_deg):

    A1, two_theta_ka1_deg, fwhm, eta, m, background_at_x0 = params
    theta1 = np.deg2rad(two_theta_ka1_deg / 2.0)
    theta2 = np.arcsin(np.sin(theta1)*(lam_k2/lam_k1))   # relates the peak position of the lam_k1 peak to the lam_k2 peak
    two_theta_ka2_deg = np.rad2deg(2*theta2)

    fit_peak_k1_f = pseudo_voigt_f(x, A1, two_theta_ka1_deg, fwhm, eta)
    fit_peak_k2_f = pseudo_voigt_f(x, A1 * ratio, two_theta_ka2_deg, fwhm, eta) # implements the physical constrain: Intensity of Peak2 = ratio* Peak1
    return fit_peak_k1_f + fit_peak_k2_f + background_f(
        x,
        m,
        background_at_x0,
        background_reference_two_theta_deg,
    )


def residuals_f(y_measured, y_modeled):
    return np.asarray(y_measured, dtype=float) - np.asarray(y_modeled, dtype=float)


def mean_square_error_f(residuals):
    residuals = np.asarray(residuals, dtype=float)
    return float(np.mean(residuals**2))


def root_mean_square_error_f(residuals):
    return float(np.sqrt(mean_square_error_f(residuals)))


def residual_vector_doublet(
    params,
    x,
    y,
    lam_k1,
    lam_k2,
    ratio,
    background_reference_two_theta_deg,
):
    y_modeled = doublet_model_f(
        params,
        x,
        lam_k1,
        lam_k2,
        ratio,
        background_reference_two_theta_deg,
    )
    return residuals_f(y, y_modeled)



"""Our measure of error (cost) is the mean square error"""

def mean_square_error_pseudo_voight(params, x, y, lam_k1, lam_k2, ratio, background_reference_two_theta_deg):
    residuals = residual_vector_doublet(
        params,
        x,
        y,
        lam_k1,
        lam_k2,
        ratio,
        background_reference_two_theta_deg,
    )
    return mean_square_error_f(residuals)


def fit_doublet_peaks(x, y, lam_k1, lam_k2, ratio, initial_guess, bounds, background_reference_two_theta_deg):
    lower_bounds, upper_bounds = zip(*bounds)
    result = optimize.least_squares(
        residual_vector_doublet,
        x0=np.asarray(initial_guess, dtype=float),
        bounds=(
            np.asarray(lower_bounds, dtype=float),
            np.asarray(upper_bounds, dtype=float),
        ),
        args=(x, y, lam_k1, lam_k2, ratio, background_reference_two_theta_deg),
        method="trf",
    )
    return result


def integral_intensity_of_peak_k1(amplitude, fwhm, eta):
    """
    Return the total background-subtracted Kalpha1 peak area of the pseudo-Voigt model.

    The integral is evaluated analytically over the full 2theta domain, so the
    result is independent of the measured scan window and the selected ROI.
    The returned unit is counts*deg because amplitude is in counts and FWHM is
    in 2theta degrees.
    """
    gaussian_area_factor = np.sqrt(np.pi / (4.0 * np.log(2.0)))
    lorentzian_area_factor = np.pi / 2.0
    shape_area_factor = eta * lorentzian_area_factor + (1.0 - eta) * gaussian_area_factor
    return float(amplitude * fwhm * shape_area_factor)


def _covariance_matrix_from_least_squares_result(result):
    optimized_params = np.asarray(result.x, dtype=float)
    parameter_count = optimized_params.size

    covariance_matrix = np.full((parameter_count, parameter_count), np.nan, dtype=float)

    residuals = np.asarray(getattr(result, "fun", []), dtype=float)
    jacobian = np.asarray(getattr(result, "jac", []), dtype=float)
    degrees_of_freedom = residuals.size - parameter_count

    if (not bool(result.success)) or residuals.size == 0 or jacobian.size == 0 or degrees_of_freedom <= 0:
        return covariance_matrix

    residual_sum_squares = float(np.sum(residuals ** 2))
    residual_variance = residual_sum_squares / degrees_of_freedom
    jacobian_t_jacobian = jacobian.T @ jacobian
    covariance_matrix = residual_variance * np.linalg.pinv(jacobian_t_jacobian)
    return covariance_matrix


def parameter_uncertainties_from_least_squares_result(result):
    covariance_matrix = _covariance_matrix_from_least_squares_result(result)
    return np.sqrt(np.maximum(np.diag(covariance_matrix), 0.0))













