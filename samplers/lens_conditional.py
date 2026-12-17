import torch

from utils.prior import prior_unwhiten, prior_whiten

from .langevin_dynamics import LangevinDynamics


class LensConditionalSampler:
    """Extra lens samples from p(lens | source, y) for each joint (source, lens) sample.

    The marginal lens posterior is a mixture of conditionals over the source posterior,
        p(l | y) = E_{(x0, l') ~ p(x0, l' | y)} [ p(l | x0, y) ]
                 ~ (1/n) sum_i p(l | x0^(i), y),
    so a dense estimate of it needs many lens draws but only a few joint ones. Each joint
    sample i seeds `per_source - 1` short chains on p(l | x0^(i), y) that start at its lens
    sample l^(i) with the source held fixed; the joint draw is kept as the first of the
    group. A run of n joint samples then returns n sources and n * per_source lens samples,
    ordered so that lens sample j belongs to source j // per_source.

    The chains use the ULA kernel of the samplers' own lens step (sample_params_ula: whitened
    coordinates, prior score, gradient clipping), at a fixed step size.
    """

    def __init__(self, per_source: int=1, num_steps: int=200, lr: float=5e-4, clip: float=1e2, tau: float=0.1):
        self.per_source = int(per_source)
        if self.per_source < 1:
            raise ValueError(f'lens_conditional.per_source must be >= 1, got {per_source}.')
        self.lgvd = LangevinDynamics(num_steps=int(num_steps), lr=float(lr), tau=float(tau),
                                     clip=None if clip is None else float(clip))

    def __call__(self, outputs: dict, operator, measurement: torch.Tensor, prior_specs: list) -> dict:
        """Expand outputs['samples_lens_mass'] (and samples_lens_light) to per_source draws each."""
        if self.per_source == 1:
            return outputs
        source = outputs['samples']
        n, k = source.shape[0], self.per_source
        lens_light = outputs.get('samples_lens_light')
        phi = outputs['samples_lens_mass'] if lens_light is None else torch.cat([outputs['samples_lens_mass'], lens_light], dim=1)
        if phi.shape[1] != len(prior_specs):
            raise ValueError(f'Lens samples have {phi.shape[1]} parameters but the prior has {len(prior_specs)}.')

        with torch.enable_grad():   # the lens gradient needs autograd even under an outer no_grad
            u = self.lgvd.sample_params_ula(
                prior_whiten(phi, prior_specs).repeat_interleave(k - 1, dim=0), operator,
                source.repeat_interleave(k - 1, dim=0), measurement, ratio=0.0, prior_specs=prior_specs)
        draws = prior_unwhiten(u, prior_specs).view(n, k - 1, -1)
        phi = torch.cat([phi.unsqueeze(1), draws], dim=1).reshape(n * k, -1)

        outputs = dict(outputs)
        outputs['samples_lens_mass'] = phi[:, :5].contiguous()
        if lens_light is not None:
            outputs['samples_lens_light'] = phi[:, 5:12].contiguous()
        outputs['lens_per_source'] = k
        return outputs
