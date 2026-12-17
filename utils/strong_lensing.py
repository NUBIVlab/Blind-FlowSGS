import caustics
import numpy as np
import torch
from caustics.lenses.func.sie import convergence_sie
from caustics.light.func.sersic import brightness_sersic, k_sersic


def q_theta_from_e1_e2(e1, e2):
    # Total ellipticity
    e = np.sqrt(e1**2 + e2**2)

    # Axis ratio.
    q = (1 - e) / (1 + e)

    # Angle (radians).
    theta = 0.5 * np.arctan2(e2, e1)

    return q, theta

def e1_e2_from_q_theta(q, theta):
    e = (1 - q) / (1 + q)
    e1 = e * np.cos(2 * theta)
    e2 = e * np.sin(2 * theta)
    return e1, e2


def sersic_2d(x, y, x0, y0, q, phi, n, Re, Ie):
    xp = (x - x0) * np.cos(phi) + (y - y0) * np.sin(phi)
    yp = -(x - x0) * np.sin(phi) + (y - y0) * np.cos(phi)
    r  = np.sqrt(xp**2 + (yp / q)**2)

    bn = 2.0 * n - 1.0 / 3.0
    return Ie * np.exp(-bn * ((r / Re)**(1.0 / n) - 1.0))


def sie_2d(x, y, x0, y0, q, phi, b):
    """
    Returns the 2D surface mass density (convergence) for an SIE profile.
    
    Parameters:
    - x, y: Coordinate grids
    - x0, y0: Center of the profile
    - q: Axis ratio (semi-minor / semi-major)
    - phi: Position angle in radians
    - b: Einstein radius (scale factor for mass)
    """
    # 1. Coordinate transformation (Rotation and Centering)
    xp = (x - x0) * np.cos(phi) + (y - y0) * np.sin(phi)
    yp = -(x - x0) * np.sin(phi) + (y - y0) * np.cos(phi)
    
    # 2. Elliptical radius calculation
    # For SIE, the mass follows 1/r scaling
    r_ell = np.sqrt(q**2 * xp**2 + yp**2)
    
    # 3. Surface mass density (convergence kappa)
    # The factor of 0.5 * sqrt(q) is a standard normalization
    # but check your specific library's convention (e.g., Lenstronomy vs. Gravlens)
    kappa = (b * np.sqrt(q)) / (2.0 * r_ell)
    
    return kappa


# def sie_lenstronomy(pixel_scale: float, n_pixels: int, theta_E: float, q: float, phi: float, center_x: float, center_y: float):
#     x_grid, y_grid = util.make_grid(numPix=n_pixels, deltapix=pixel_scale)
#     e1, e2 = e1_e2_from_q_theta(q, phi)
#     kwargs_lens = {'theta_E': theta_E, 'e1': e1, 'e2': e2, 'center_x': center_x, 'center_y': center_y}
#     lens_mass = LensModel(lens_model_list=['SIE'])
#     return np.log10(util.array2image(lens_mass.kappa(x_grid, y_grid, [kwargs_lens]))) # kappa is the projected surface mass density.


# def sersic_lenstronomy(pixel_scale: float, n_pixels: int, amp: float, R_sersic: float, n_sersic: float, q: float, phi: float, center_x: float, center_y: float):
#     x_grid, y_grid = util.make_grid(numPix=n_pixels, deltapix=pixel_scale)
#     e1, e2 = e1_e2_from_q_theta(q, phi)
#     kwargs_source = {'amp': amp, 'R_sersic': R_sersic, 'n_sersic': n_sersic, 'e1': e1, 'e2': e2, 'center_x': center_x, 'center_y': center_y}
#     source_light = LightModel(light_model_list=['SERSIC_ELLIPSE'])
#     return util.array2image(source_light.surface_brightness(x_grid, y_grid, [kwargs_source]))


def sersic_caustics(pixel_scale: float, img_size: int, x0: float, y0: float, q: float, phi: float, n: float, Re: float, Ie: float):
    x_grid, y_grid = caustics.utils.meshgrid(pixel_scale, img_size, dtype=torch.float32)
    x_grid, y_grid = x_grid.to(Re.device), y_grid.to(Re.device)
    return brightness_sersic(x_grid, y_grid, q, phi, n, Re, Ie, x0, y0, k=k_sersic(n), s=0)


def sie_caustics(pixel_scale: float, img_size: int, x0: float, y0: float, q: float, phi: float, Rein: float):
    x_grid, y_grid = caustics.utils.meshgrid(pixel_scale, img_size, dtype=torch.float32)
    x_grid, y_grid = x_grid.to(Rein.device), y_grid.to(Rein.device)
    return convergence_sie(x_grid, y_grid, q, phi, Rein, x0, y0, s=0.0)

# Position angles enter the SIE and Sersic profiles only through cos/sin of 2*phi,
# so phi and phi + pi describe the same object. Statistics over inferred angles
# must respect that period, otherwise samples split across two equivalent modes
# and the plain mean lands halfway between them.
ANGLE_PERIOD = float(np.pi)


def fold_angle(phi):
    """Fold a position angle into a single period [0, pi)."""
    return torch.remainder(phi, ANGLE_PERIOD)


def angle_mean(phi, dim: int=0, keepdim: bool=False):
    """Circular mean of pi-periodic position angles."""
    doubled = 2.0 * phi  # doubling maps period pi onto the full circle
    mean = torch.atan2(torch.sin(doubled).mean(dim, keepdim=keepdim),
                       torch.cos(doubled).mean(dim, keepdim=keepdim))
    return fold_angle(0.5 * mean)


def angle_std(phi, dim: int=0, keepdim: bool=False):
    """Circular standard deviation of pi-periodic position angles, in radians."""
    doubled = 2.0 * phi
    resultant = torch.sqrt(torch.sin(doubled).mean(dim, keepdim=keepdim) ** 2
                           + torch.cos(doubled).mean(dim, keepdim=keepdim) ** 2)
    return 0.5 * torch.sqrt(-2.0 * torch.log(resultant.clamp(min=1e-12, max=1.0)))


def angle_error(phi, target):
    """Smallest absolute separation between two pi-periodic position angles."""
    delta = fold_angle(phi - target)
    return torch.minimum(delta, ANGLE_PERIOD - delta)
