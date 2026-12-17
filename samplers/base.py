from abc import ABC, abstractmethod
from typing import Dict, Tuple

import torch
from torch import nn

from forward_operators import BaseOperator


class BaseSampler(ABC):
    def __init__(self, img_shape: Tuple[int, int, int], model: nn.Module, forward_operator: BaseOperator=None, device: str='cuda', **kwargs):
        self.img_shape = img_shape
        self.model = model
        self.forward_operator = forward_operator
        self.device = device
    
    @abstractmethod
    def __call__(self, measurement: torch.Tensor, num_samples: int, verbose: bool = True, **kwargs) -> Dict[str, torch.Tensor]:
        pass
