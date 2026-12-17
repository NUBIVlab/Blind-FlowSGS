from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from astropy.io import fits
from tqdm import tqdm

from forward_operators import ImageSIE
from utils.distributions import *
from utils.name import get_name_gt
from utils.strong_lensing import *
from utils.tng import surface_brightness_to_image
from utils.visualization import visualize_data_strong_lensing

from .base import BaseDataGenerator


class ImageSIEDataGenerator(BaseDataGenerator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lens_data_path = self.data_config.lens.data_path
        self.source_data_path = self.data_config.source.data_path
        self.lens_params = self.data_config.lens.params
        self.lens_light = bool(OmegaConf.select(self.operator_config, 'lens_light', default=True))
        self.source_params = self.data_config.source.params
        self.dataset_path = Path(self.source_data_path) / str(self.data_config.source.snapshot) / self.name_data
        self.name_lens_mass = get_name_gt('lens_mass', self.seed)
        self.name_lens_light = get_name_gt('lens_light', self.seed)
        self.name_source_light = get_name_gt('source_light', self.seed)

        self.files = list((Path(self.source_data_path) / str(self.data_config.source.snapshot) / 'skirt_images_hsc_idealized').iterdir())
        self.files.sort()
        self.num_train = self.data_config.num_train
        self.sequence = np.arange(len(self.files))
        np.random.RandomState(self.seed).shuffle(self.sequence)
  
        # Create directories.
        for split in ['train', 'test']:
            (self.dataset_path / split).mkdir(parents=True, exist_ok=True)
            (self.dataset_path / split / self.name_source_light).mkdir(parents=True, exist_ok=True)
            (self.dataset_path / split / self.name_lens_mass).mkdir(parents=True, exist_ok=True)
            (self.dataset_path / split / self.name_lens_light).mkdir(parents=True, exist_ok=True)
            (self.dataset_path / split / f'measurements_{self.name_operator}').mkdir(parents=True, exist_ok=True)
        (self.dataset_path / f'vis_{self.name_operator}').mkdir(parents=True, exist_ok=True)
        

    def generate_data(self):
        self.logger.info('Start generating data for %s using %s and %s dataset (seed %s).', self.operator_config.name, self.data_config.lens.name, self.data_config.source.name, self.seed)

        for idx in tqdm(range(0, len(self.files)), desc='Generating data', total=len(self.files)):
            self.seed_sample(idx)
            split = 'train' if idx < self.num_train else 'test'
            
            file = self.files[self.sequence[idx]]
            # Closed explicitly: astropy memory-maps by default, so leaving one HDUList open
            # per file kept all ~11k mappings alive and drove the process out of memory part
            # way through a full run. surface_brightness_to_image resamples into fresh
            # tensors, so nothing returned here aliases the mapping.
            with fits.open(file) as hdul:
                source_light_img = surface_brightness_to_image(
                    hdul=hdul,
                    band='SUBARU_HSC.' + self.data_config.band.title(),
                    detector_pixel_scale=self.data_config.pixel_scale,
                    image_size=self.data_config.img_size,
                    zero_point=self.operator_config.zero_point[self.data_config.band],
                    exp_time=self.operator_config.exp_time,
                    z=self.data_config.z
                ).unsqueeze(0)

            # except:
            #     self.logger.warning(f'Failed processing file: {file}.')
            #     continue

            flag = True
            while flag:
                redshifts = torch.tensor([
                    sample_from_distribution(self.source_params.z), # z_s
                    sample_from_distribution(self.lens_params.z), # z_l
                ])
                lens_mass_params = torch.tensor([
                    sample_from_distribution(self.lens_params.mass.x0), # x0
                    sample_from_distribution(self.lens_params.mass.y0), # y0
                    sample_from_distribution(self.lens_params.mass.q), # q
                    sample_from_distribution(self.lens_params.mass.phi), # phi
                    sample_from_distribution(self.lens_params.mass.Rein), # Einstein radius [arcsec].
                ])
                lens_light_params = torch.tensor([
                    sample_from_distribution(self.lens_params.light.x0), # x0
                    sample_from_distribution(self.lens_params.light.y0), # y0
                    sample_from_distribution(self.lens_params.light.q), # q
                    sample_from_distribution(self.lens_params.light.phi), # phi
                    sample_from_distribution(self.lens_params.light.n), # n
                    sample_from_distribution(self.lens_params.light.Re), # Re
                    1.0, # Ie
                ])
                total_flux_lens_light = sersic_caustics(self.data_config.pixel_scale, self.data_config.img_size, *lens_light_params).sum()
                Ie_lens_light = sample_from_distribution(self.lens_params.light.total_flux) / total_flux_lens_light
                source_light_img = source_light_img / source_light_img.sum() * sample_from_distribution(self.source_params.total_flux)
                if self.data_config.normalize:
                    norm_factor = source_light_img.quantile(self.data_config.norm_percentile / 100.0)
                    source_light_img = source_light_img / norm_factor
                    Ie_lens_light = Ie_lens_light / norm_factor
                # The draw above is kept even when the light is switched off: the truncated
                # priors reject-sample, so skipping it would slide the RNG stream and change
                # the source flux and the noise realization drawn after it. Zeroing the value
                # instead leaves every other quantity in this sample bit-identical.
                lens_light_params[-1] = Ie_lens_light if self.lens_light else 0.0
                lens_light_img = sersic_caustics(self.data_config.pixel_scale, self.data_config.img_size, *lens_light_params)
                source_light_params = torch.tensor([
                    sample_from_distribution(self.source_params.x0), # x0
                    sample_from_distribution(self.source_params.y0), # y0
                    *source_light_img.flatten(), 
                    self.data_config.pixel_scale
                ])
                
                data = {
                    'redshifts': redshifts.unsqueeze(0).cuda(), 
                    'lens_mass': lens_mass_params.unsqueeze(0).cuda(), 
                    'source_light': source_light_params.unsqueeze(0).cuda(), 
                    'lens_light': lens_light_params.unsqueeze(0).cuda()
                }
                measurements = ImageSIE(
                    pixel_scale=self.data_config.pixel_scale, 
                    img_size=self.data_config.img_size, 
                    sigma_noise=self.operator_config.sigma_noise,
                    lens_light=self.lens_light
                )(data).squeeze(0).detach().cpu()
                lens_kappa = sie_caustics(self.data_config.pixel_scale, self.data_config.img_size, *lens_mass_params)
                flag = torch.isnan(measurements).any() or torch.isnan(lens_kappa).any() or lens_mass_params[-1] <= 0.0
                if flag:
                    self.logger.warning('Unsuccessful simulation (NaN, Inf, or negative Einstein radius), re-generating...')

            measurements = measurements.numpy()
            np.save(self.dataset_path / split / self.name_lens_mass / f'lens_mass_{idx % self.num_train}.npy', lens_mass_params)
            np.save(self.dataset_path / split / self.name_source_light / f'source_light_{idx % self.num_train}.npy', source_light_params)
            # Without deflector light there are no lens-light parameters to record, and the
            # directory is not operator-keyed -- writing zeros here would destroy the ground
            # truth belonging to the with-lens-light dataset.
            if self.lens_light:
                np.save(self.dataset_path / split / self.name_lens_light / f'lens_light_{idx % self.num_train}.npy', lens_light_params)
            np.save(self.dataset_path / split / f'measurements_{self.name_operator}' / f'measurements_{idx % self.num_train}.npy', measurements)
            if idx >= self.num_train and idx < self.num_train + self.n_vis:
                visualize_data_strong_lensing(
                    source_light=source_light_img.squeeze(0),
                    lens_kappa=lens_kappa,
                    lens_light=lens_light_img,
                    measurements=measurements,
                    idx=idx,
                    dataset_path=self.dataset_path,
                    name_operator=self.name_operator,
                    cmap=self.data_config.cmap
                )
                    
        self.logger.info('Data generation completed.')

