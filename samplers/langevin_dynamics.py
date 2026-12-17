import numpy as np
import torch
import tqdm

from utils.prior import (prior_clamp_whitened, prior_grad_logp_whitened,
                         prior_reflect_whitened, prior_unwhiten,
                         prior_unwhiten_jacobian)


class LangevinDynamics:
    """Langevin Dynamics sampling method."""
    def __init__(self, num_steps: int, lr: float, tau: float=0.01, lr_min_ratio: float=1.0, clip: float=None,
                 precond: str=None, max_step: float=None, precond_every: int=0, **kwargs):
        """Initializes the Langevin dynamics sampler with the given parameters.

            Parameters:
                num_steps (int): Number of steps in the sampling process.
                lr (float): Learning rate.
                tau (float): Noise parameter.
                lr_min_ratio (float): Minimum learning rate ratio.
                clip (float): Optional max per-sample L2 norm for the gradient.
                precond (str): None, or 'fisher' to precondition the parameter step (sample_params)
                    with the inverse Gauss-Newton curvature instead of clipping its gradient.
                max_step (float): 'fisher' only; trust region on the norm of each preconditioned
                    drift, in whitened units (None: no cap).
                precond_every (int): 'fisher' only; recompute the curvature every this many steps
                    (0: once per call, at the starting point).
        """
        super().__init__()
        self.num_steps = num_steps
        self.lr = lr
        self.tau = tau
        self.lr_min_ratio = lr_min_ratio
        self.clip = clip
        if precond not in (None, 'none', 'fisher'):
            raise ValueError(f'Unknown precond: {precond}.')
        self.precond = None if precond == 'none' else precond
        self.max_step = max_step
        self.precond_every = int(precond_every)

    def _clip_grad(self, gradient):
        """Clip the per-sample gradient to a max L2 norm (no-op if clip is None)."""
        if self.clip is None:
            return gradient
        flat = gradient.flatten(start_dim=1)
        norm = flat.norm(dim=1, keepdim=True)
        scale = (self.clip / (norm + 1e-12)).clamp(max=1.0)
        return (flat * scale).view_as(gradient)

    def sample(self, x0hat, operator, measurement, sigma, ratio, verbose=False):
        """Non-blind image likelihood step: Langevin dynamics on the image.

            Parameters:
                x0hat (torch.Tensor): Initial state.
                operator (Operator): Operator module.
                measurement (torch.Tensor): Measurement tensor.
                sigma (float): Current sigma value.
                ratio (float): Current step ratio.
                record (bool): Whether to record the trajectory.
                verbose (bool): Whether to display progress bar.

            Returns:
                torch.Tensor: The final sampled state.
        """
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        lr = self.get_lr(ratio)
        x0hat = x0hat.detach()
        x = x0hat.clone().detach().requires_grad_(True)
        optimizer = torch.optim.SGD([x], lr)
        for _ in pbar:
            optimizer.zero_grad()

            gradient = operator.gradient(x, measurement) / (2 * self.tau ** 2)
            gradient += (x - x0hat) / sigma ** 2
            x.grad = gradient

            optimizer.step()
            # Free gradient and its computation graph immediately to avoid VRAM buildup over steps.
            x.grad = None
            with torch.no_grad():
                epsilon = torch.randn_like(x)
                x.data = x.data + np.sqrt(2 * lr) * epsilon

            # early stopping with NaN
            if torch.isnan(x).any():
                del optimizer
                return torch.zeros_like(x)

        out = x.detach()
        del optimizer
        return out
    
    
    def sample_image(self, x0hat, operator, phi, measurement, sigma, ratio, verbose=False):
        """Blind image likelihood step: Langevin on the source image with phi fixed.

        Combines the blind data-consistency gradient (w.r.t. the model-space
        source image) with the split-Gibbs coupling to x0hat.
        """
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        lr = self.get_lr(ratio)
        x0hat = x0hat.detach()
        phi = phi.detach()
        x = x0hat.clone().detach().requires_grad_(True)
        optimizer = torch.optim.SGD([x], lr)
        for _ in pbar:
            optimizer.zero_grad()
            gradient = self._clip_grad(operator.gradient_x(x, phi, measurement) / (2 * self.tau ** 2))
            gradient += (x - x0hat) / sigma ** 2
            x.grad = gradient
            optimizer.step()
            x.grad = None
            with torch.no_grad():
                epsilon = torch.randn_like(x)
                x.data = x.data + np.sqrt(2 * lr) * epsilon
            if torch.isnan(x).any():
                del optimizer
                return torch.zeros_like(x)
        out = x.detach()
        del optimizer
        return out

    def sample_params(self, u0hat, operator, source_images, measurement, sigma, ratio, prior_specs, verbose=False):
        """Blind parameter likelihood step: Langevin on phi with the source image fixed.

        Runs in the whitened coordinates of utils.prior, where every parameter
        carries unit prior scale, so a single lr / clip / sigma is appropriate
        for all of them. Gradient = data-consistency (pulled through d(phi)/d(u))
        + split-Gibbs coupling. The prior is deliberately absent: split-Gibbs
        applies it in the separate proximal step, and including it here as well
        would target p(y|phi) * p(phi)^2.
        """
        if self.precond == 'fisher':
            return self._sample_params_fisher(u0hat, operator, source_images, measurement, sigma, ratio, prior_specs, verbose)
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        lr = self.get_lr(ratio)
        u0hat = u0hat.detach()
        source_images = source_images.detach()
        u = u0hat.clone()
        for _ in pbar:
            phi = prior_unwhiten(u, prior_specs)
            gradient = operator.gradient_phi(source_images, phi, measurement)
            gradient = self._clip_grad(gradient * prior_unwhiten_jacobian(u, prior_specs) / (2 * self.tau ** 2))
            gradient = gradient + (u - u0hat) / sigma ** 2
            u = u - lr * gradient + np.sqrt(2 * lr) * torch.randn_like(u)
            u = prior_reflect_whitened(u, prior_specs)

            # early stopping with NaN
            if torch.isnan(u).any():
                return u0hat.clone()
        return prior_clamp_whitened(u, prior_specs)

    def _sample_params_fisher(self, u0hat, operator, source_images, measurement, sigma, ratio, prior_specs, verbose=False):
        """sample_params with a Gauss-Newton preconditioner instead of gradient clipping.

        The lens likelihood is badly conditioned: the Einstein radius and centre move the image
        far more than the axis ratio or angle, so a step small enough for the stiff directions
        leaves the soft ones frozen, and clipping trades that for a fixed step size. Here the
        drift and the noise are both scaled by M = G^{-1}, with the curvature of the split-Gibbs
        target at u0hat,
            G = J^T J / tau^2 + I / sigma^2 ,   J = d(simulated image) / du ,
        held fixed through the step, so this is preconditioned Langevin on the same target and
        lr is in units of that curvature (lr = 1 is a Gauss-Newton step on a quadratic).

        The curvature is a local one: a chain that moves where the image responds very
        differently (a lens centre far from the ring) would overshoot with it, and the centre
        has no bound to stop it. `max_step` caps each drift and `precond_every` refreshes G.

        sigma=None targets the parameter conditional p(y | x, phi) p(phi) itself (the direct
        step of sample_params_ula): no coupling to u0hat, the prior enters through its score,
        and G = J^T J / tau^2 + I, the identity being the curvature of the whitened prior (used
        for the uniform dimensions too, where it only keeps G well conditioned -- any fixed
        positive-definite preconditioner leaves the target unchanged).
        """
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        lr = self.get_lr(ratio)
        u0hat = u0hat.detach()
        source_images = source_images.detach()
        eye = torch.eye(u0hat.shape[1], device=u0hat.device, dtype=u0hat.dtype)

        def factor(u):
            J = operator.jacobian_phi(source_images, prior_unwhiten(u, prior_specs))
            J = J * prior_unwhiten_jacobian(u, prior_specs).unsqueeze(1)
            prior_curv = eye if sigma is None else eye / sigma ** 2
            return torch.linalg.cholesky_ex(J.mT @ J / self.tau ** 2 + prior_curv)[0]   # G = L L^T

        u = u0hat.clone()
        for step in pbar:
            if step == 0 or (self.precond_every > 0 and step % self.precond_every == 0):
                L = factor(u)
            phi = prior_unwhiten(u, prior_specs)
            gradient = operator.gradient_phi(source_images, phi, measurement)
            gradient = gradient * prior_unwhiten_jacobian(u, prior_specs) / (2 * self.tau ** 2)
            if sigma is None:
                gradient = gradient - prior_grad_logp_whitened(u, prior_specs)
            else:
                gradient = gradient + (u - u0hat) / sigma ** 2
            drift = lr * torch.cholesky_solve(gradient.unsqueeze(-1), L).squeeze(-1)
            if self.max_step is not None:
                norm = drift.norm(dim=1, keepdim=True)
                drift = drift * (self.max_step / (norm + 1e-12)).clamp(max=1.0)
            # L^{-T} xi has covariance G^{-1}, the noise matching the preconditioned drift.
            noise = torch.linalg.solve_triangular(L.mT, torch.randn_like(u).unsqueeze(-1), upper=True).squeeze(-1)
            u_next = prior_reflect_whitened(u - drift + np.sqrt(2 * lr) * noise, prior_specs)
            # A chain whose simulation is not finite keeps its last state; the others move on.
            u = torch.where(torch.isfinite(u_next).all(dim=1, keepdim=True), u_next, u)
        return prior_clamp_whitened(u, prior_specs)

    def sample_params_ula(self, u0, operator, source_images, measurement, ratio, prior_specs, verbose=False):
        """Blind parameter step of GibbsDDRM: unadjusted Langevin on phi with the source fixed.

        Same whitened coordinates as sample_params, but it targets the parameter
        conditional itself, p(y | x, phi) p(phi), rather than a split-Gibbs likelihood
        step: there is no coupling to u0, and the prior enters through its score.
        With precond='fisher' it runs the Gauss-Newton-preconditioned version of the same step.
        """
        if self.precond == 'fisher':
            return self._sample_params_fisher(u0, operator, source_images, measurement, None, ratio, prior_specs, verbose)
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        lr = self.get_lr(ratio)
        u0 = u0.detach()
        source_images = source_images.detach()
        u = u0.clone()
        for _ in pbar:
            phi = prior_unwhiten(u, prior_specs)
            gradient = operator.gradient_phi(source_images, phi, measurement)
            gradient = self._clip_grad(gradient * prior_unwhiten_jacobian(u, prior_specs) / (2 * self.tau ** 2))
            gradient = gradient - prior_grad_logp_whitened(u, prior_specs)
            u_next = prior_reflect_whitened(u - lr * gradient + np.sqrt(2 * lr) * torch.randn_like(u), prior_specs)
            # A chain whose simulation is not finite keeps its last state; the others move on.
            u = torch.where(torch.isfinite(u_next).all(dim=1, keepdim=True), u_next, u)
        return prior_clamp_whitened(u, prior_specs)

    def sample_latent(self, z0hat, operator, decoder, measurement, sigma, ratio, verbose=False):
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        lr = self.get_lr(ratio)
        z0hat = z0hat.detach()
        z = z0hat.clone().detach().requires_grad_(True)
        optimizer = torch.optim.SGD([z], lr)
        for _ in pbar:
            optimizer.zero_grad()
            x = operator.unnormalize(decoder(z))
            loss = operator.loss(x, measurement).sum()
            gradient = torch.autograd.grad(loss, z)[0] / (2 * self.tau ** 2)
            gradient += (z - z0hat) / sigma ** 2
            z.grad = gradient

            optimizer.step()
            # Free gradient and its computation graph immediately to avoid VRAM buildup over steps.
            z.grad = None
            with torch.no_grad():
                epsilon = torch.randn_like(z)
                z.data = z.data + np.sqrt(2 * lr) * epsilon

            # Early stopping with NaN.
            if torch.isnan(z).any():
                del optimizer
                return torch.zeros_like(z)

        out = z.detach()
        del optimizer
        return out
    

    def get_lr(self, ratio):
        """Computes the learning rate based on the given ratio."""
        p = 1
        multiplier = (1 ** (1 / p) + ratio * (self.lr_min_ratio ** (1 / p) - 1 ** (1 / p))) ** p
        return multiplier * self.lr