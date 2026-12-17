import astropy.units as u
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits


def band_to_wavelength(band: str) -> float:
    """Convert band name to wavelength in nanometers."""
    band_to_wavelength_map = {
        'u': 365.0,
        'g': 475.0,
        'r': 620.0,
        'i': 750.1,
        'z': 870.0,
        'y': 1020.0
    }
    return band_to_wavelength_map.get(band, None)


def surface_brightness_to_image(
    hdul: fits.HDUList,
    band: str = 'SUBARU_HSC.I',
    detector_pixel_scale: float = 0.2,
    image_size: tuple = 128,
    zero_point: float = 28.36,
    exp_time: float = 30,
    z: float = None
) -> torch.Tensor:

    ## Step 0: Load surface brightness profile and parameters from HDU list.
    hdu = hdul[band]
    header = hdu.header
    surface_brightness = hdu.data #* u.Unit(header['BUNIT'])
    z = header['REDSHIFT'] if z is None else z
    sim_pixel_scale = header['CDELT1'] * u.Unit(header['CTYPE1'])
    
    ## Step 1: Define the TNG50-1 Cosmology.
    cosmology = FlatLambdaCDM(
        H0=67.74 * u.km / u.s / u.Mpc,
        Om0=0.3089,
        Ob0=0.0486,
        name="TNG50-1 (Planck 2015)"
    )

    ## Step 2: Convert Simulation's Physical Scale to Angular Scale.
    # Calculate the angular diameter distance to the object.
    Da = cosmology.angular_diameter_distance(z)
    
    # Convert simulation pixel size from pc to an angle on the sky.
    sim_pixel_angular_size = (sim_pixel_scale / Da * u.rad).to(u.arcsec)

    ## Step 3: Convert Apparent Surface Brightness to Flux.
    # Flux units will be counts/sec/arcsec^2.
    flux_per_arcsec2 = 10 ** (-0.4 * (surface_brightness - zero_point))

    ## Step 4: Resample the Simulation Image onto the Detector's Pixel Grid.
    # Calculate the ratio of the pixel scales.
    scale_ratio = sim_pixel_angular_size.to(u.arcsec).value / detector_pixel_scale
    
    # Create the output image grid (same FoV for simplicity, but different pixel number).
    out_height = int(surface_brightness.shape[0] * scale_ratio)
    out_width = int(surface_brightness.shape[1] * scale_ratio)
    
    # Interpolate the flux profile onto the new grid.
    flux_per_arcsec2 = torch.from_numpy(flux_per_arcsec2)
    if scale_ratio > 1.0:
        resampled_flux_per_arcsec2 = F.interpolate(flux_per_arcsec2[None, None], size=(out_height, out_width), mode='bilinear', align_corners=False)
    else:
        resampled_flux_per_arcsec2 = F.interpolate(flux_per_arcsec2[None, None], size=(out_height, out_width), mode='area')
    
    cropped_flux_per_arcsec2 = TF.center_crop(resampled_flux_per_arcsec2, (image_size, image_size)).squeeze(0).squeeze(0)

    ## Step 5: Calculate Final Counts per Pixel.
    # Area of one detector pixel in arcsec^2.
    detector_pixel_area = detector_pixel_scale ** 2
    # Flux in counts/sec/pixel.
    flux_per_pixel = cropped_flux_per_arcsec2 * detector_pixel_area
    # Final counts per pixel.
    final_image_counts = flux_per_pixel * exp_time
    
    return final_image_counts
