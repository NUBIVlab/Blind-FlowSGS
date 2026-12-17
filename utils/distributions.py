from abc import ABC, abstractmethod

import torch


class BaseDistribution(ABC):
    def __init__(self, params):
        self.params = params

    @abstractmethod
    def sample(self, size: int) -> torch.Tensor:
        pass
    
    @abstractmethod
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        pass


class GaussianDistribution(BaseDistribution):
    def __init__(self, params):
        super().__init__(params)

    def sample(self, size: tuple=()) -> torch.Tensor:
        return torch.normal(self.params.mean, self.params.std, size=size)
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        ### TODO ###
        pass
    
    
class TruncatedGaussianDistribution(BaseDistribution):
    def __init__(self, params):
        super().__init__(params)

    def sample(self, size: tuple=()) -> torch.Tensor:
        while True:
            x = torch.normal(self.params.mean, self.params.std, size=size)
            if x > self.params.min and x < self.params.max:
                return x
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        ### TODO ###
        pass
    

class UniformDistribution(BaseDistribution):
    def __init__(self, params):
        super().__init__(params)

    def sample(self, size: tuple=()) -> torch.Tensor:
        return torch.rand(size=size) * (self.params.max - self.params.min) + self.params.min
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        ### TODO ###
        pass
    
    
class LogNormalDistribution(BaseDistribution):
    def __init__(self, params):
        super().__init__(params)

    def sample(self, size: tuple=()) -> torch.Tensor:
        return torch.exp(torch.normal(self.params.log_mean, self.params.log_std, size=size))
        
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        ### TODO ###
        pass
    
    
class TruncatedLogNormalDistribution(BaseDistribution):
    def __init__(self, params):
        super().__init__(params)

    def sample(self, size: tuple=()) -> torch.Tensor:
        while True:
            x = torch.normal(self.params.log_mean, self.params.log_std, size=size)
            if x > self.params.log_min and x < self.params.log_max:
                return torch.exp(x)
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        ### TODO ###
        pass


def sample_from_distribution(params, size: tuple=()) -> torch.Tensor:
    if 'mean' and 'std' in params.keys():
        if 'min' and 'max' in params.keys():
            return TruncatedGaussianDistribution(params).sample(size)
        else:
            return GaussianDistribution(params).sample(size)
    elif 'log_mean' and 'log_std' in params.keys():
        if 'log_min' and 'log_max' in params.keys():
            return TruncatedLogNormalDistribution(params).sample(size)
        else:
            return LogNormalDistribution(params).sample(size)
    elif 'min' and 'max' in params.keys():
        return UniformDistribution(params).sample(size)
    else:
        raise ValueError(f"Invalid distribution parameters: {params}")
    