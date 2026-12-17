"""
    Initialization of the lens parameters for the blind samplers.

    PRISM, GibbsDDRM and BlindFlowSGS all start their iteration from a draw of the whitened
    lens parameters u. The draw is collected here so the samplers cannot drift apart.
"""

import torch

from utils.prior import prior_clamp_whitened, prior_unwhiten


class LensParamInitializer:
    """Draws the initial whitened lens parameters from the prior.

    Args:
        prior: the prior specs (see utils.prior); also defines the whitened bounds.
    """

    def __init__(self, prior, device='cuda'):
        self.prior = prior
        self.param_dim = len(prior)
        self.device = device
        self._uniform = torch.tensor(
            [spec['type'] == 'uniform' for spec in prior], device=device
        ).unsqueeze(0)

    def _sample_prior(self, num_samples):
        """Draw the initial whitened parameters from the prior: N(0, 1) for the
        Gaussian families, U[-1, 1] for the uniform ones."""
        u = torch.randn(num_samples, self.param_dim, device=self.device)
        u = torch.where(self._uniform, 2.0 * torch.rand_like(u) - 1.0, u)
        return prior_clamp_whitened(u, self.prior)

    def __call__(self, measurement=None, num_samples=1):
        """Returns (u, phi): the initial parameters in whitened and in physical units."""
        u = self._sample_prior(num_samples)
        return u, prior_unwhiten(u, self.prior)
