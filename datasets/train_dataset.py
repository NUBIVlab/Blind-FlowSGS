from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from utils.name import get_name_gt


class TNGGalaxyDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        img_size: int,
        snapshot: int,
        name_data: str,
        split: str='train',
        num_train: int=None,
        norm: str='global_clipped_linear',
        norm_clip: float=1.0,
        norm_gamma: float=1.0,
        seed: int=None,
        **kwargs
    ):
        super().__init__()
        self.dataset_path = Path(data_path) / str(snapshot) / name_data
        self.source_light_path = self.dataset_path / 'train' / get_name_gt('source_light', seed)
        self.img_size = img_size
        self.split = split
        self.num_samples = int(num_train * 0.9) if split == 'train' else int(num_train * 0.1)
        self.norm = norm
        self.norm_clip = float(norm_clip)
        self.norm_gamma = float(norm_gamma)
        self.transforms = transforms.Compose([
            transforms.Normalize(mean=(0.5, ), std=(0.5, )),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
        ])
        
    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        source_light_params = torch.from_numpy(np.load(self.source_light_path / f'source_light_{idx}.npy'))
        source_light_image = source_light_params[2:-1].view(1, self.img_size, self.img_size)
        # rescaled = torch.clamp(source_light_image, 0.0, self.norm_clip) / self.norm_clip
        rescaled = source_light_image / self.norm_clip

        if self.norm == 'global_clipped_linear':
            normalized = rescaled
        elif self.norm == 'global_clipped_asinh':
            asinh_one = torch.asinh(torch.ones((), dtype=source_light_image.dtype, device=source_light_image.device))
            normalized = torch.asinh(rescaled) / asinh_one
        elif self.norm == 'global_clipped_gamma':
            normalized = torch.pow(rescaled, self.norm_gamma)
        else:
            raise ValueError(f'Unknown TNG source normalization: {self.norm}.')

        return self.transforms(normalized)
