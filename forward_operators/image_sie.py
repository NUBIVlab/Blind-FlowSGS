"""
    Forward operator for pixelated-image source + SIE lens model.
"""

import math
from typing import Optional

import caustics
import torch
from torch.autograd import grad

from .base import BaseOperator


class ImageSIE(BaseOperator):
    def __init__(
        self,
        pixel_scale: float = 0.1,
        img_size: int = 64,
        norm_percentile: float = 99.0,
        norm: Optional[str] = None,
        norm_clip: Optional[float] = None,
        norm_gamma: Optional[float] = None,
        normalization: Optional[str] = None,
        normalization_clip: Optional[float] = None,
        normalization_gamma: Optional[float] = None,
        non_blind: bool = False,
        blind: bool = False,
        lens_light: bool = True,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.pixel_scale = pixel_scale
        self.img_size = img_size
        self.norm_percentile = norm_percentile
        self.norm = norm if norm is not None else (normalization or 'per_image_asinh')
        self.norm_clip = float(norm_clip if norm_clip is not None else (normalization_clip or 1.0))
        self.norm_gamma = float(norm_gamma if norm_gamma is not None else (normalization_gamma or 1.0))
        self.normalization = self.norm
        self.normalization_clip = self.norm_clip
        self.normalization_gamma = self.norm_gamma
        self.non_blind = non_blind
        self.blind = blind
        # When the deflector contributes no light, it is dropped from the simulator entirely
        # rather than carried with Ie = 0. Keeping it would leave the blind samplers inferring
        # seven lens-light parameters whose likelihood is exactly flat, so phi shrinks from
        # [lens_mass(5), lens_light(7)] to [lens_mass(5)].
        self.lens_light = lens_light
        self._non_blind_context = None
        self._blind_context = None
        self._non_blind_jacobian = None
        cosmology = caustics.FlatLambdaCDM()
        sie = caustics.SIE(cosmology=cosmology, name="lens")
        src = caustics.Pixelated(name="source", shape=(img_size, img_size))
        lnslt = caustics.Sersic(name="lenslight") if lens_light else None
        self.simulator = caustics.LensSource(
            lens=sie,
            source=src,
            lens_light=lnslt,
            pixelscale=pixel_scale,
            pixels_x=img_size
        ).to(self.device)
        self.simulator = torch.vmap(self.simulator)

    @property
    def param_dim(self):
        """Length of the phi vector the blind samplers infer."""
        return 12 if self.lens_light else 5

    def forward(self, data, **kwargs):
        parts = [data['redshifts'], data['lens_mass'], data['source_light']]
        if self.lens_light:
            parts.append(data['lens_light'])
        return self.simulator(torch.cat(parts, dim=-1), **kwargs)

    # def _pack_source_params(self, data: dict):
    #     source = data['source_light']
    #     batch_size = source.shape[0]
    #     image = source[:, 0].flatten(start_dim=1)
    #     center = self._source_center(data, batch_size, source.device, source.dtype)
    #     pixel_scale = torch.full((batch_size, 1), self.pixel_scale, device=source.device)
    #     return torch.cat([center, image, pixel_scale], dim=-1)

    # def _source_center(self, data: dict, batch_size: int, device, dtype):
    #     center = data.get('source_center', None)
    #     if center is None:
    #         center = data.get('source_position', None)
    #     if center is None:
    #         return torch.zeros(batch_size, 2, device=device, dtype=dtype)
    #     return center.to(device=device, dtype=dtype).view(batch_size, 2)

    def load_parameters(self, data: dict):
        if self.blind:
            # Only the truly-known context is cached; lens_mass / lens_light are inferred.
            self._blind_context = {
                'redshifts': data['redshifts'].detach(),
                'source_center': data['source_light'][:, :2].detach(),
                'source_pixel_scale': data['source_light'][:, -1:].detach(),
            }
        if not self.non_blind:
            return
        self._non_blind_jacobian = None
        self._non_blind_context = {
            'redshifts': data['redshifts'].detach(),
            'lens_mass': data['lens_mass'].detach(),
            **({'lens_light': data['lens_light'].detach()} if self.lens_light else {}),
            'source_center': data['source_light'][:, :2].detach(),
            'source_pixel_scale': data['source_light'][:, -1:].detach(),
        }

    def _repeat_blind_context(self, key, batch_size, device, dtype):
        if self._blind_context is None:
            raise RuntimeError('ImageSIE blind mode requires load_parameters(data) before sampling.')
        value = self._blind_context[key].to(device=device, dtype=dtype)
        if value.shape[0] == batch_size:
            return value
        if value.shape[0] != 1:
            raise ValueError(f'Cannot repeat blind context {key} with batch size {value.shape[0]} to {batch_size}.')
        return value.repeat(batch_size, *([1] * (value.dim() - 1)))

    def build_blind_data(self, source_images, phi):
        """Assemble the full simulator input dict from a source image (physical
        units) and a phi vector [lens_mass(5), lens_light(7)]."""
        if source_images.dim() == 4 and source_images.shape[1] == 1:
            source_images = source_images.squeeze(1)
        source_pixels = source_images.flatten(start_dim=1)
        batch_size = source_pixels.shape[0]
        device, dtype = source_pixels.device, source_pixels.dtype
        source_center = self._repeat_blind_context('source_center', batch_size, device, dtype)
        pixel_scale = self._repeat_blind_context('source_pixel_scale', batch_size, device, dtype)
        source_light = torch.cat([source_center, source_pixels, pixel_scale], dim=-1)
        out = {
            'redshifts': self._repeat_blind_context('redshifts', batch_size, device, dtype),
            'lens_mass': phi[:, :5],
            'source_light': source_light,
        }
        if self.lens_light:
            out['lens_light'] = phi[:, 5:12]
        return out

    def loss_blind(self, source_images, phi, measurement):
        return self.loss_m(self.forward(self.build_blind_data(source_images, phi)), measurement)

    def gradient_x(self, source_images, phi, measurement):
        """Gradient of the blind likelihood w.r.t. the model-space source image
        (phi held fixed). source_images is in normalized model space."""
        x_tmp = source_images.clone().detach().requires_grad_(True)
        source_phys = self.unnormalize(x_tmp)
        loss = self.loss_blind(source_phys, phi.detach(), measurement)
        return grad(loss.sum(), x_tmp)[0]

    def gradient_phi(self, source_images, phi, measurement):
        """Gradient of the blind likelihood w.r.t. phi (source image held
        fixed). source_images is in normalized model space."""
        phi_tmp = phi.clone().detach().requires_grad_(True)
        source_phys = self.unnormalize(source_images.detach())
        loss = self.loss_blind(source_phys, phi_tmp, measurement)
        return grad(loss.sum(), phi_tmp)[0]

    def jacobian_phi(self, source_images, phi, chunk=256):
        """Jacobian of the blind simulated image w.r.t. phi (source fixed), (b, pixels, len(phi)),
        by one forward-mode JVP per parameter. source_images is in normalized model space."""
        source_phys = self.unnormalize(source_images.detach())
        out = []
        for i in range(0, phi.shape[0], chunk):
            p, src = phi[i:i + chunk].detach(), source_phys[i:i + chunk]
            b, d = p.shape
            src_rep = src.repeat_interleave(d, dim=0)
            tangents = torch.eye(d, device=p.device, dtype=p.dtype).repeat(b, 1)
            f = lambda q: self.forward(self.build_blind_data(src_rep, q))
            _, jv = torch.func.jvp(f, (p.repeat_interleave(d, dim=0),), (tangents,))
            out.append(jv.reshape(b, d, -1).transpose(1, 2))
        return torch.cat(out)

    def _repeat_context(self, key, batch_size, device, dtype):
        if self._non_blind_context is None:
            raise RuntimeError('ImageSIE non-blind loss requires load_parameters(data) before sampling.')

        value = self._non_blind_context[key].to(device=device, dtype=dtype)
        if value.shape[0] == batch_size:
            return value
        if value.shape[0] != 1:
            raise ValueError(f'Cannot repeat non-blind context {key} with batch size {value.shape[0]} to {batch_size}.')
        return value.repeat(batch_size, *([1] * (value.dim() - 1)))

    def _pack_non_blind_source_light(self, source_images):
        if self._non_blind_context is None:
            raise RuntimeError('ImageSIE non-blind loss requires load_parameters(data) before sampling.')

        if source_images.dim() == 4 and source_images.shape[1] == 1:
            source_images = source_images.squeeze(1)
        source_pixels = source_images.flatten(start_dim=1)
        batch_size = source_pixels.shape[0]
        source_center = self._repeat_context('source_center', batch_size, source_pixels.device, source_pixels.dtype)
        pixel_scale = self._repeat_context('source_pixel_scale', batch_size, source_pixels.device, source_pixels.dtype)
        return torch.cat([source_center, source_pixels, pixel_scale], dim=-1)

    def _non_blind_data_from_source_images(self, source_images):
        if self._non_blind_context is None:
            raise RuntimeError('ImageSIE non-blind loss requires load_parameters(data) before sampling.')

        source_light = self._pack_non_blind_source_light(source_images)
        batch_size = source_light.shape[0]
        out = {
            'redshifts': self._repeat_context('redshifts', batch_size, source_light.device, source_light.dtype),
            'lens_mass': self._repeat_context('lens_mass', batch_size, source_light.device, source_light.dtype),
            'source_light': source_light,
        }
        if self.lens_light:
            out['lens_light'] = self._repeat_context('lens_light', batch_size, source_light.device, source_light.dtype)
        return out

    def loss(self, pred, measurement, **kwargs):
        if isinstance(pred, dict):
            return super().loss(pred, measurement, **kwargs)
        if not self.non_blind:
            return super().loss(pred, measurement, **kwargs)

        data = self._non_blind_data_from_source_images(pred)
        return self.loss_m(self.forward(data), measurement)

    # ------------------------------------------------------------------
    # Exact Gaussian proximal sampling for the image (source) block.
    #
    # The simulator is affine in the source pixels (lensing a Pixelated source is a
    # bilinear resample; the additive lens light is constant), and BaseOperator.loss is a
    # plain sum of squares, so the split-Gibbs conditional
    #     p(x | y, x_hat)  proportional to  N(y; A x + c, tau^2 I) . N(x; x_hat, rho^2 I)
    # is exactly Gaussian:
    #     Sigma^-1 = A^T A / tau^2 + I / rho^2 ,  mu = Sigma (A^T (y - c)/tau^2 + x_hat/rho^2)
    # We sample it by randomize-then-optimize: perturb the data and the prior mean, then
    # solve the normal equations. The RHS then has covariance exactly Sigma^-1, so the
    # solution is an exact draw from N(mu, Sigma) -- no discretisation bias, unlike Langevin.
    #
    # A is built explicitly with autodiff. Each image pixel is a bilinear mix of one 2x2
    # block of source pixels, so a row of A holds at most one entry per pixel-parity class
    # (row % 2, col % 2). Four forward-mode JVPs, one per class, therefore read off every
    # entry of A, and four more (the same masks weighted by the pixel index) say which
    # column each entry sits in -- a compressed Jacobian, 8 JVPs instead of one VJP per
    # image pixel. The same stencil makes A^T A block-tridiagonal over bands of image rows,
    # so the normal equations are solved directly by block Cholesky.
    # ------------------------------------------------------------------
    _NUM_PROBES = 9   # 4 parity classes x (value, index) + 1 random check probe

    def _g(self, x):
        """Non-blind forward as a function of the model-space source: affine in x."""
        return self.forward(self._non_blind_data_from_source_images(self.unnormalize(x)))

    def _g_blind(self, x, phi):
        """Blind forward with phi held fixed: still affine in the model-space source."""
        return self.forward(self.build_blind_data(self.unnormalize(x), phi))

    def _linearize(self, phi=None):
        """Sparse Jacobian of the source -> image map, g(v) = A v + c.

        Returns c (b, m), W (b, m, 4) and J (b, m, 4) with A[i, J[i, k]] = W[i, k]; b is the
        batch of phi (blind) or of the cached context (non-blind).
        """
        n, p = self.img_size, self._NUM_PROBES
        if phi is None:
            b = self._non_blind_context['redshifts'].shape[0]
            g = self._g
        else:
            b = phi.shape[0]
            phi_rep = phi.detach().repeat_interleave(p, dim=0)
            g = lambda v: self._g_blind(v, phi_rep)

        nh = (n + 1) // 2
        iy, ix = torch.meshgrid(torch.arange(n, device=self.device), torch.arange(n, device=self.device), indexing='ij')
        k = ((iy // 2) * nh + ix // 2 + 1).float()        # 1-based index within a parity class
        probes = []
        for py in (0, 1):
            for px in (0, 1):
                mask = ((iy % 2 == py) & (ix % 2 == px)).float()
                probes += [mask, mask * k]
        probes.append(torch.randn(n, n, device=self.device))
        tangents = torch.stack(probes).repeat(b, 1, 1).unsqueeze(1)          # (b * p, 1, n, n)
        c, Av = torch.func.jvp(g, (torch.zeros_like(tangents),), (tangents,))
        c, Av = c.reshape(b, p, -1)[:, 0], Av.reshape(b, p, -1)

        W = Av[:, 0:8:2]                                                       # (b, 4, m)
        nz = W != 0
        kk = (Av[:, 1:8:2] / torch.where(nz, W, 1.0)).round().long().clamp(1, nh * nh) - 1
        py = torch.tensor([0, 0, 1, 1], device=self.device).view(1, 4, 1)
        px = torch.tensor([0, 1, 0, 1], device=self.device).view(1, 4, 1)
        row, col = 2 * (kk // nh) + py, 2 * (kk % nh) + px
        J = torch.where(nz, row * n + col, 0)
        W, J = W.transpose(1, 2), J.transpose(1, 2)                            # (b, m, 4)

        # The 2x2 stencil is what makes the 8 probes exact and A^T A block-tridiagonal;
        # check it (a PSF or supersampling would break it) against the random probe.
        nz = nz.transpose(1, 2)
        span = lambda t: t.masked_fill(~nz, -1).amax(-1) - t.masked_fill(~nz, n).amin(-1)
        err = (self._A(W, J, probes[-1].flatten().expand(b, -1)) - Av[:, -1]).abs().max() / Av[:, -1].abs().max()
        if err > 1e-4 or (span(J // n) > 1).any() or (span(J % n) > 1).any():
            raise RuntimeError('Source-to-image map is not a 2x2 bilinear stencil; the exact proximal '
                               'step does not apply (use the Langevin likelihood step instead).')
        return c.detach(), W.detach(), J

    @staticmethod
    def _A(W, J, v):
        """A v for the sparse Jacobian (W, J) of _linearize; v is (b, n_src)."""
        W, J = W.to(v.dtype), J.expand(v.shape[0], -1, -1)
        return (W * torch.gather(v, 1, J.flatten(1)).view(J.shape)).sum(-1)

    @staticmethod
    def _AT(W, J, u, n_src):
        """A^T u for the sparse Jacobian (W, J) of _linearize; u is (b, m)."""
        J = J.expand(u.shape[0], -1, -1)
        out = torch.zeros(u.shape[0], n_src, device=u.device, dtype=u.dtype)
        return out.scatter_add_(1, J.flatten(1), (W.to(u.dtype) * u.unsqueeze(-1)).flatten(1))

    def _gram_blocks(self, W, J, block):
        """A^T A as a block-tridiagonal matrix: T[:, k, o] is block (k, k + o - 1).

        block is a multiple of the image width, so the 2x2 stencil only couples a pixel to
        the band above and the band below.
        """
        b, n_src = W.shape[0], self.img_size ** 2
        nb = n_src // block
        p, q = J.unsqueeze(-1), J.unsqueeze(-2)
        ww = (W.unsqueeze(-1) * W.unsqueeze(-2)).reshape(b, -1)
        idx = ((((p // block) * 3 + q // block - p // block + 1) * block + p % block) * block + q % block).reshape(b, -1)
        T = torch.zeros(b, nb * 3 * block * block, device=W.device, dtype=W.dtype)
        T.scatter_add_(1, torch.where(ww != 0, idx, 0), ww)
        return T.view(b, nb, 3, block, block)

    def _block_size(self, batch):
        """Small batches are launch-bound, so bands of rows of about 256 pixels (fewer, larger
        blocks) are fastest; large blind batches are compute-bound, so one image row per block."""
        rows = math.gcd(self.img_size, max(1, 256 // self.img_size)) if batch <= 16 else 1
        return self.img_size * rows

    @staticmethod
    def _block_cholesky(T, t2, r2):
        """Cholesky of the block-tridiagonal A^T A / t2 + I / r2: diagonal blocks L[k] and
        sub-diagonal blocks C[k] (block (k, k-1) of the factor)."""
        eye = torch.eye(T.shape[-1], device=T.device, dtype=T.dtype)
        D, E = T[:, :, 1] / t2 + eye / r2, T[:, :, 0] / t2
        L, C = [torch.linalg.cholesky_ex(D[:, 0])[0]], [None]
        for k in range(1, T.shape[1]):
            C.append(torch.linalg.solve_triangular(L[-1], E[:, k].mT, upper=False).mT)
            L.append(torch.linalg.cholesky_ex(D[:, k] - C[-1] @ C[-1].mT)[0])
        return L, C

    @staticmethod
    def _block_cholesky_solve(L, C, rhs):
        nb, block = len(L), L[0].shape[-1]
        rhs = rhs.to(L[0].dtype).view(rhs.shape[0], nb, block, 1)
        y = [torch.linalg.solve_triangular(L[0], rhs[:, 0], upper=False)]
        for k in range(1, nb):
            y.append(torch.linalg.solve_triangular(L[k], rhs[:, k] - C[k] @ y[-1], upper=False))
        z = [torch.linalg.solve_triangular(L[-1].mT, y[-1], upper=True)]
        for k in range(nb - 2, -1, -1):
            z.append(torch.linalg.solve_triangular(L[k].mT, y[k] - C[k + 1].mT @ z[-1], upper=True))
        return torch.stack(z[::-1], 1).flatten(1)

    def _proximal_exact(self, c, W, J, x, measurement, tau, rho):
        """Randomize-then-optimize draw from N(mu, Sigma) with
        Sigma^-1 = A^T A/tau^2 + I/rho^2 and mu = Sigma(A^T(y - c)/tau^2 + x/rho^2).
        The factorization runs in float32; one float64 refinement step (sparse residual)
        brings the solve to float64 accuracy.
        """
        x = x.detach()
        n_src = x[0].numel()
        t2, r2 = float(tau) ** 2, float(rho) ** 2
        u = measurement.flatten(1) - c + tau * torch.randn(x.shape[0], c.shape[1], device=x.device)
        rhs = (self._AT(W, J, u.double() / t2, n_src)
               + (x.flatten(1) + rho * torch.randn_like(x.flatten(1))).double() / r2)

        L, C = self._block_cholesky(self._gram_blocks(W, J, self._block_size(W.shape[0])), t2, r2)
        M = lambda v: self._AT(W, J, self._A(W, J, v), n_src) / t2 + v / r2
        z = self._block_cholesky_solve(L, C, rhs).double()
        z = z + self._block_cholesky_solve(L, C, rhs - M(z)).double()
        return z.to(x.dtype).view_as(x)

    def proximal_generator(self, x, measurement, tau, rho):
        """Non-blind exact Gaussian image step (drop-in for LangevinDynamics.sample).
        A is fixed by the lens, so it is linearized once per load_parameters()."""
        if self._non_blind_jacobian is None:
            self._non_blind_jacobian = self._linearize()
        return self._proximal_exact(*self._non_blind_jacobian, x, measurement, tau, rho)

    def proximal_generator_blind(self, x, phi, measurement, tau, rho, chunk=256):
        """Blind exact Gaussian image step with phi fixed (drop-in for sample_image).
        Every sample has its own A, so samples are processed `chunk` at a time to bound the
        memory of the per-sample factorizations (~8 MB each)."""
        return torch.cat([self._proximal_exact(*self._linearize(phi[i:i + chunk]), x[i:i + chunk],
                                               measurement, tau, rho)
                          for i in range(0, x.shape[0], chunk)])

    # ------------------------------------------------------------------
    # PiGDM likelihood for the blind source step (GibbsDDRM).
    #
    # PiGDM approximates p(y | x_t) by N(y; A x0hat + c, tau^2 I + r^2 A A^T). Its score
    # w.r.t. x0hat is A^T (tau^2 I + r^2 A A^T)^{-1} (y - A x0hat - c), which by Woodbury is
    #     (A^T A / tau^2 + I / r^2)^{-1} A^T (y - A x0hat - c) / (tau r)^2 ,
    # i.e. one solve with the same block-tridiagonal matrix as the proximal step above.
    # ------------------------------------------------------------------
    def linearize_blind(self, phi, chunk=256):
        """Sparse Jacobians of the blind source -> image map and their A^T A blocks, per
        chunk of phi. They depend on phi only, so a sampler can reuse them until phi moves."""
        out = []
        for i in range(0, phi.shape[0], chunk):
            c, W, J = self._linearize(phi[i:i + chunk])
            out.append((c, W, J, self._gram_blocks(W, J, self._block_size(W.shape[0]))))
        return out

    def pigdm_guidance_blind(self, x0hat, measurement, tau, r, jacobians):
        """Source-space PiGDM likelihood score with phi fixed through the cached `jacobians`
        of linearize_blind. Returns the score (shaped like x0hat) and the data-fit loss."""
        x0hat = x0hat.detach()
        n_src = x0hat[0].numel()
        t2, r2 = float(tau) ** 2, float(r) ** 2
        scores, losses, start = [], [], 0
        for c, W, J, T in jacobians:
            x = x0hat[start:start + c.shape[0]].flatten(1).double()
            start += c.shape[0]
            res = measurement.flatten(1).double() - c.double() - self._A(W, J, x)
            rhs = self._AT(W, J, res, n_src) / (t2 * r2)
            L, C = self._block_cholesky(T, t2, r2)
            M = lambda v: self._AT(W, J, self._A(W, J, v), n_src) / t2 + v / r2
            z = self._block_cholesky_solve(L, C, rhs).double()
            z = z + self._block_cholesky_solve(L, C, rhs - M(z)).double()
            scores.append(z)
            losses.append(res.square().sum(1))
        return torch.cat(scores).to(x0hat.dtype).view_as(x0hat), torch.cat(losses).to(x0hat.dtype)

    def normalize(self, inputs, scale=1.0):
        clip = torch.as_tensor(self.norm_clip, dtype=inputs.dtype, device=inputs.device)

        if self.norm == 'global_clipped_gamma':
            gamma = torch.as_tensor(self.norm_gamma, dtype=inputs.dtype, device=inputs.device)
            inputs = torch.clamp(inputs, 0.0, clip) / clip
            inputs = inputs.pow(gamma)
        elif self.norm == 'global_clipped_linear':
            inputs = torch.clamp(inputs, 0.0, clip) / clip
        elif self.norm == 'global_clipped_asinh':
            inputs = torch.clamp(inputs, 0.0, clip) / clip
            asinh_one = torch.asinh(torch.ones((), dtype=inputs.dtype, device=inputs.device))
            inputs = torch.asinh(inputs) / asinh_one
        elif self.norm == 'per_image_asinh':
            scale = torch.as_tensor(scale, dtype=inputs.dtype, device=inputs.device)
            asinh_one = torch.asinh(torch.ones((), dtype=inputs.dtype, device=inputs.device))
            inputs = torch.asinh(inputs / scale) / asinh_one
        else:
            raise ValueError(f'Unknown image-SIE normalization: {self.norm}')

        return inputs / self.unnorm_scale - self.unnorm_shift
    
    def unnormalize(self, inputs, scale=1.0):
        inputs = (inputs + self.unnorm_shift) * self.unnorm_scale
        # inputs = inputs.clamp(0.0, 1.0)
        clip = torch.as_tensor(self.norm_clip, dtype=inputs.dtype, device=inputs.device)

        if self.norm == 'global_clipped_gamma':
            gamma = torch.as_tensor(self.norm_gamma, dtype=inputs.dtype, device=inputs.device)
            return clip * inputs.pow(1.0 / gamma)

        if self.norm == 'global_clipped_linear':
            return clip * inputs

        if self.norm == 'global_clipped_asinh':
            asinh_one = torch.asinh(torch.ones((), dtype=inputs.dtype, device=inputs.device))
            return clip * torch.sinh(inputs * asinh_one)

        if self.norm == 'per_image_asinh':
            asinh_one = torch.asinh(torch.ones((), dtype=inputs.dtype, device=inputs.device))
            return torch.sinh(inputs * asinh_one) * scale

        raise ValueError(f'Unknown image-SIE normalization: {self.norm}')
    
