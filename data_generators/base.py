import logging
from abc import ABC, abstractmethod

import numpy as np
import torch
from omegaconf import DictConfig

from utils.logger import setup_logger
from utils.name import *


class BaseDataGenerator(ABC):
    def __init__(self, operator: DictConfig, dataset: DictConfig, n_vis: int=20, seed: int=0, **kwargs):
        # self.inverse_problem_config = inverse_problem_config
        self.operator_config = operator
        self.data_config = dataset
        self.name_data = get_name_data(self.data_config)
        self.name_operator = get_name_operator(self.operator_config)
        # self.data_path = self.data_config.data_path
        self.logger = setup_logger("Data Generator", level=logging.INFO)
        self.n_vis = n_vis
        self.seed = seed

    def seed_sample(self, sample_idx: int):
        """Reseed every RNG used to draw one sample, so that a sample is a function of
            (`seed`, `sample_idx`) alone. Regenerating a single index, a subset, or a longer
            run then reproduces exactly the same lensing system.

            Both global RNGs are seeded: torch's draws the lens and source parameters
            (`utils.distributions.sample_from_distribution`) and the measurement noise
            (`BaseOperator.__call__`, on the GPU -- `torch.manual_seed` covers CUDA too);
            numpy's is seeded alongside it so any numpy draw follows the same rule. The
            train/test shuffle of `ImageSIEDataGenerator` deliberately keeps its own
            `np.random.RandomState(seed)`, so the split is fixed by `seed` alone and is not
            perturbed by the per-sample reseeding.

            `seed=None` generates unseeded, the behaviour from before seeding existed: the RNGs
            are left untouched and each run draws fresh data. Note that unseeded data shares the
            path of seeded data, so the two overwrite each other.

            Parameters:
                sample_idx (int): index of the sample about to be generated.
        """
        if self.seed is not None:
            sample_seed = int(np.random.SeedSequence([self.seed, sample_idx]).generate_state(1)[0])
            np.random.seed(sample_seed)
            torch.manual_seed(sample_seed)

    @abstractmethod
    def generate_data(self):
        raise NotImplementedError
