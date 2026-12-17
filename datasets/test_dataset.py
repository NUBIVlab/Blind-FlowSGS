from pathlib import Path
from typing import List

import numpy as np
import torch

from utils.name import get_name_gt

from .base import BaseDataset


class StrongLensingDataset(BaseDataset):
    def __init__(self, data_path: str, snapshot: int, name_data: str, name_operator: str, idx_list: List[int]=None, seed: int=None, **kwargs):
        super().__init__(name_data, name_operator, idx_list, **kwargs)
        self._dataset_path = Path(data_path) / str(snapshot) / self.name_data / 'test'
        self._lens_mass_path = self._dataset_path / get_name_gt('lens_mass', seed)
        self._lens_light_path = self._dataset_path / get_name_gt('lens_light', seed)
        self._source_light_path = self._dataset_path / get_name_gt('source_light', seed)
        self._obs_path = self._dataset_path / f'measurements_{self.name_operator}'


    def __getitem__(self, idx):
        data_idx = self.idx_map(idx)
        lens_mass = torch.from_numpy(np.load(self._lens_mass_path / f'lens_mass_{data_idx}.npy'))
        # Absent when the dataset was generated without deflector light (see the operator's
        # lens_light flag); a zero Sersic is the correct stand-in for "no lens light".
        lens_light_file = self._lens_light_path / f'lens_light_{data_idx}.npy'
        lens_light = (torch.from_numpy(np.load(lens_light_file)) if lens_light_file.exists()
                      else torch.zeros(7, dtype=lens_mass.dtype))
        source_light = torch.from_numpy(np.load(self._source_light_path / f'source_light_{data_idx}.npy'))
        obs = torch.from_numpy(np.load(self._obs_path / f'measurements_{data_idx}.npy'))
        return {'lens_mass': lens_mass, 'lens_light': lens_light, 'source_light': source_light, 'measurement': obs, 'redshifts': torch.tensor([0.0, 0.0])}



# class ImageSIEDataset(BaseDataset):
#     def __init__(self, data_path: str, name_data: str, name_operator: str, idx_list: List[int]=None, **kwargs):
#         super().__init__(name_data, name_operator, idx_list, **kwargs)
#         self._dataset_path = os.path.join(data_path, self.name_data, 'test')
#         self._source_light_path = os.path.join(self._dataset_path, f'source_light_{self.name_operator}')
#         self._obs_path = os.path.join(self._dataset_path, f'measurements_{self.name_operator}')

#     def __getitem__(self, idx):
#         source_light = torch.from_numpy(np.load(os.path.join(self._source_light_path, f'source_light_{idx}.npy')))
#         obs = torch.from_numpy(np.load(os.path.join(self._obs_path, f'measurements_{idx}.npy')))
#         return {'lens_mass': lens_mass, 'lens_light': lens_light, 'source_light': source_light, 'measurement': obs, 'redshifts': torch.tensor([0.0, 0.0])}}