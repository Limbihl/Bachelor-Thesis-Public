import numpy as np
from math_and_physics_models import constants as const


# takes in two_theta_deg in degree
def calculate_d_from_theta(two_theta_deg: float | np.ndarray) -> float | np.ndarray:
    lamda = const.LAM_K1
    two_theta_rad = np.deg2rad(two_theta_deg)
    d= lamda / (2*np.sin(two_theta_rad/2))
    return d


def calculate_kalpha2_two_theta_from_kalpha1(two_theta_kalpha1_deg: float | np.ndarray) -> float | np.ndarray:
    theta_kalpha1_rad = np.deg2rad(np.asarray(two_theta_kalpha1_deg, dtype=float) / 2.0)
    theta_kalpha2_rad = np.arcsin(np.sin(theta_kalpha1_rad) * (const.LAM_K2 / const.LAM_K1))
    two_theta_kalpha2_deg = np.rad2deg(2.0 * theta_kalpha2_rad)
    if np.isscalar(two_theta_kalpha1_deg):
        return float(two_theta_kalpha2_deg)
    return two_theta_kalpha2_deg

