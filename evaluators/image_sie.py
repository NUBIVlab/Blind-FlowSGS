import logging
from typing import Dict

import numpy as np
import torch

from utils.metrics import *
from utils.strong_lensing import *

from . import BaseEvaluator


# phi sits at index 3 of both the lens_mass (5) and lens_light (7) vectors.
ANGLE_INDEX = 3


def _param_mean_std(samples: torch.Tensor):
    """Posterior mean/std over a parameter vector, treating phi circularly.

    A plain mean over a pi-periodic angle lands between two equivalent modes,
    which reads as a large error and a large spread even when every sample
    agrees on the orientation.
    """
    mean = samples.mean(0, keepdim=True)
    std = samples.std(0, keepdim=True, unbiased=False)
    mean[:, ANGLE_INDEX] = angle_mean(samples[:, ANGLE_INDEX])
    std[:, ANGLE_INDEX] = angle_std(samples[:, ANGLE_INDEX])
    return mean, std


def _param_error(mean: torch.Tensor, gt: torch.Tensor):
    """Absolute error against ground truth, with phi compared modulo pi."""
    error = torch.abs(mean - gt)
    error[:, ANGLE_INDEX] = angle_error(mean[:, ANGLE_INDEX], gt[..., ANGLE_INDEX])
    return error


def _as_numpy(img: torch.Tensor):
    """Plain array for the skimage metrics, keeping the full dynamic range.

    Source images are not clipped to [0, 1]: every test galaxy has a core brighter than
    norm_clip (median peak ~3.8, up to ~31), and reconstructions can overshoot further, so
    clipping would hide both the brightest real signal and any hot-pixel artifacts.
    """
    return img.detach().cpu().numpy().astype(np.float64)


# Order of the lens_mass vector, as in sie_caustics.
LENS_MASS_PARAMS = ('x0', 'y0', 'q', 'phi', 'Rein')

# Central-interval levels of the lens-mass calibration, as in utils.metrics.ece.
COVERAGE_LEVELS = np.round(np.arange(0, 1, 0.05), 2)


def _unwrap_angle(samples: torch.Tensor, gt: torch.Tensor):
    """Express phi relative to its circular posterior mean, within [-pi/2, pi/2), so that
    samples on either side of the wrap are close for the Euclidean lens-mass metrics."""
    samples, gt = samples.clone(), gt.clone()
    center = angle_mean(samples[:, ANGLE_INDEX])
    wrap = lambda d: torch.remainder(d + ANGLE_PERIOD / 2, ANGLE_PERIOD) - ANGLE_PERIOD / 2
    samples[:, ANGLE_INDEX] = center + wrap(samples[:, ANGLE_INDEX] - center)
    gt[:, ANGLE_INDEX] = center + wrap(gt[:, ANGLE_INDEX] - center)
    return samples, gt


def _coverage(samples: torch.Tensor, gt: torch.Tensor):
    """Indicator of the truth inside each central posterior interval, (levels, params)."""
    out = []
    for level in COVERAGE_LEVELS:
        lb = torch.quantile(samples, 0.5 - level / 2, dim=0, keepdim=True)
        ub = torch.quantile(samples, 0.5 + level / 2, dim=0, keepdim=True)
        out.append(((gt > lb) & (gt < ub))[0])
    return torch.stack(out).float()


def _coverage_ece(coverage: torch.Tensor):
    """Expected calibration error from a coverage indicator whose first dim is the level."""
    observed = coverage.reshape(len(COVERAGE_LEVELS), -1).mean(1).cpu().numpy()
    return float(np.sum(np.abs(observed - COVERAGE_LEVELS)) * (COVERAGE_LEVELS[1] - COVERAGE_LEVELS[0]))


def lens_mass_metrics(samples: torch.Tensor, gt: torch.Tensor):
    """Accuracy and calibration of a lens-mass posterior, phi taken modulo pi.

    Returns the per-parameter MSE and MAE of the posterior mean, Gaussian NLL of the truth under
    the posterior mean and std, and central-interval coverage (levels, params).
    """
    samples, gt = _unwrap_angle(samples.detach().float().cpu(), gt.detach().float().cpu().view(1, -1))
    mean, std = samples.mean(0, keepdim=True), samples.std(0, keepdim=True, unbiased=False).clamp_min(1e-8)
    mse = (mean - gt).square()[0]
    mae = (mean - gt).abs()[0]
    nll = ((mean - gt).square() / (2 * std ** 2) + 0.5 * torch.log(2 * torch.pi * std ** 2))[0]
    return mse, mae, nll, _coverage(samples, gt)


class ImageSIEEvaluator(BaseEvaluator):
    def __init__(self, forward_operator=None, pixel_scale: float=0.05, img_size: int=128, data_range: float=1.0,
                 select_frac: float=1.0, select_metric: str='ssim'):
        metric_list = {
            'psnr': lambda pred, std, samples, gt, measurement: psnr(_as_numpy(pred), _as_numpy(gt), data_range=data_range),
            'ssim': lambda pred, std, samples, gt, measurement: ssim(_as_numpy(pred), _as_numpy(gt), data_range=data_range),
            'nll': lambda pred, std, samples, gt, measurement: nll(gt, pred, std),
            'ece': lambda pred, std, samples, gt, measurement: ece(samples, gt),
            'oodr': lambda pred, std, samples, gt, measurement: oodr(gt, pred, std),
        }
        super(ImageSIEEvaluator, self).__init__(metric_list, forward_operator=forward_operator, data_fit_loss=True)
        self.pixel_scale = pixel_scale
        self.img_size = img_size
        self.data_range = data_range
        # Fraction of the samples kept on a blind run; 1.0 evaluates the posterior as drawn.
        self.select_frac = float(select_frac)
        self.select_metric = select_metric
        # Per-image lens-mass coverage of blind runs, pooled across images by aggregate().
        self.lens_coverage = []

    def _fit_scores(self, measurement_samples: torch.Tensor, measurement: torch.Tensor):
        """How well each sample's simulated observation reproduces the real one (higher is better)."""
        if self.select_metric == 'ssim':
            target = _as_numpy(measurement.squeeze())
            return torch.tensor([ssim(_as_numpy(pred.squeeze()), target, data_range=self.data_range)
                                 for pred in measurement_samples])
        if self.select_metric == 'psnr':
            target = _as_numpy(measurement.squeeze())
            return torch.tensor([psnr(_as_numpy(pred.squeeze()), target, data_range=self.data_range)
                                 for pred in measurement_samples])
        if self.select_metric == 'residual':
            diff = measurement_samples.reshape(measurement_samples.shape[0], -1) - measurement.reshape(1, -1)
            return -diff.pow(2).mean(dim=1).detach().cpu()
        raise ValueError(f'Unknown sample selection metric: {self.select_metric}.')

    def _select_indices(self, measurement_samples: torch.Tensor, measurement: torch.Tensor):
        """Indices of the best-fitting `select_frac` of the samples, or None to keep them all.

        A blind run draws its initial lens parameters from the prior, and a draw far from the
        truth can leave a sample in the wrong mode for its whole trajectory. Those samples are
        identifiable without the ground truth -- their simulated observation does not reproduce
        the one that was actually taken -- so ranking on that keeps this an inference-time
        operation rather than an oracle.
        """
        num_samples = measurement_samples.shape[0]
        keep = int(np.ceil(self.select_frac * num_samples))
        if keep >= num_samples or keep < 1:
            return None
        scores = self._fit_scores(measurement_samples, measurement)
        return torch.sort(torch.argsort(scores, descending=True)[:keep]).values

    def _source_image_from_params(self, source_light: torch.Tensor):
        source_light = source_light.squeeze()
        flat = source_light.flatten()
        num_pixels = self.img_size * self.img_size
        if flat.numel() == num_pixels + 3:
            return flat[2:-1].view(self.img_size, self.img_size)
        if flat.numel() == num_pixels:
            return flat.view(self.img_size, self.img_size)
        if source_light.shape[-2:] == (self.img_size, self.img_size):
            return source_light.squeeze()
        raise ValueError(f'Cannot reshape image-SIE source_light with shape {tuple(source_light.shape)}.')

    def __call__(self, samples_lens_mass: torch.Tensor, samples_source_light: torch.Tensor, data: Dict, time: float=None, max_vram: float=None, samples_lens_light: torch.Tensor=None,
                 lens_per_source: int=1):
        """With lens_per_source = k > 1 (samplers.lens_conditional) there are k lens samples per
        source, grouped so that lens sample j belongs to source j // k and the first of each group
        is the joint draw. Data-fit ranking runs on the joint (source, lens) pairs, a selected source
        keeps all k of its lens samples, and the lens-mass statistics use every kept lens sample."""
        device = samples_source_light.device
        if samples_lens_light is not None:
            samples_lens_light = samples_lens_light.to(device)
        num_samples, k = samples_source_light.shape[0], int(lens_per_source)
        if samples_lens_mass.shape[0] != num_samples * k:
            raise ValueError(f'{samples_lens_mass.shape[0]} lens samples for {num_samples} sources '
                             f'and lens_per_source={k}.')
        joint = (lambda t: t.reshape(num_samples, k, -1)[:, 0]) if k > 1 else (lambda t: t)

        # Simulated observation of every joint sample: the spread below is measured from it, and on
        # a blind run the samples are ranked on it before anything is averaged.
        data_samples = data.copy()
        data_samples['redshifts'] = data_samples['redshifts'].to(device).repeat(num_samples, 1)
        data_samples['lens_mass'] = joint(samples_lens_mass).to(device)
        data_samples['source_light'] = samples_source_light.to(device)
        if samples_lens_light is not None:
            data_samples['lens_light'] = joint(samples_lens_light)
        else:
            data_samples['lens_light'] = data_samples['lens_light'].to(device).repeat(num_samples, 1)
        measurement_samples = self.forward_operator.forward(data_samples)

        # Only a blind run has parameters to get wrong in the first place; a non-blind one carries
        # the true lens and every sample fits the measurement equally well by construction.
        selected_idx = None
        inferred_lens_mass = getattr(self.forward_operator, 'blind', False)
        if inferred_lens_mass:
            selected_idx = self._select_indices(measurement_samples, data['measurement'].to(device))
        if selected_idx is not None:
            _take = lambda t: t[selected_idx.to(t.device)]
            # Every lens sample of a selected source: indices i*k .. i*k + k-1.
            lens_idx = (selected_idx.view(-1, 1) * k + torch.arange(k).view(1, -1)).flatten()
            _take_lens = lambda t: t[lens_idx.to(t.device)]
            samples_lens_mass = _take_lens(samples_lens_mass)
            samples_source_light = _take(samples_source_light)
            samples_lens_light = _take_lens(samples_lens_light) if samples_lens_light is not None else None
            measurement_samples = _take(measurement_samples)

        mean_lens_mass, std_lens_mass = _param_mean_std(samples_lens_mass)
        gt_lens_mass_img = sie_caustics(self.pixel_scale, self.img_size, *data['lens_mass'][0])
        mean_lens_mass_img = sie_caustics(self.pixel_scale, self.img_size, *mean_lens_mass[0])
        samples_lens_mass_img = torch.stack([
            sie_caustics(self.pixel_scale, self.img_size, *params) for params in samples_lens_mass
        ], dim=0)
        std_lens_mass_img = samples_lens_mass_img.std(0, unbiased=False)
        
        mean_source_light = samples_source_light.mean(0, keepdim=True)
        std_source_light = samples_source_light.std(0, keepdim=True, unbiased=False)
        gt_source_light_img = self._source_image_from_params(data['source_light'][0])
        mean_source_light_img = self._source_image_from_params(mean_source_light[0])
        std_source_light_img = self._source_image_from_params(std_source_light[0])
        samples_source_light_img = torch.stack([
            self._source_image_from_params(sample) for sample in samples_source_light
        ], dim=0)
        gt_lens_light_img = sersic_caustics(self.pixel_scale, self.img_size, *data['lens_light'][0])

        if samples_lens_light is not None:
            mean_lens_light, std_lens_light = _param_mean_std(samples_lens_light)
            mean_lens_light_img = sersic_caustics(self.pixel_scale, self.img_size, *mean_lens_light[0])
            samples_lens_light_img = torch.stack([
                sersic_caustics(self.pixel_scale, self.img_size, *params) for params in samples_lens_light
            ], dim=0)
            std_lens_light_img = samples_lens_light_img.std(0, unbiased=False)
            error_lens_light_img = torch.abs(gt_lens_light_img - mean_lens_light_img)
        else:
            mean_lens_light = None
            mean_lens_light_img = gt_lens_light_img
            std_lens_light_img = torch.zeros_like(gt_lens_light_img)
            error_lens_light_img = torch.zeros_like(gt_lens_light_img)

        data_temp = data.copy()
        data_temp['redshifts'] = data_temp['redshifts'].to(device)
        data_temp['lens_mass'] = mean_lens_mass.to(device)
        data_temp['source_light'] = mean_source_light.to(device)
        data_temp['lens_light'] = mean_lens_light.to(device) if mean_lens_light is not None else data_temp['lens_light'].to(device)
        data_temp['measurement'] = data_temp['measurement'].to(device)
        measurement_pred = self.forward_operator.forward(data_temp).squeeze()

        std_measurement = measurement_samples.std(0, unbiased=False).squeeze()

        metric_dict = {'time': time, 'max_vram': max_vram}
        if selected_idx is not None:
            metric_dict['num_samples_kept'] = int(selected_idx.numel())
        self.metric_state['time'].append(time)
        self.metric_state['max_vram'].append(max_vram)
        
        if self.data_fit_loss:
            data_fit_loss = self.eval_data_fitting_loss(data_temp, data_temp['measurement']).item()
            metric_dict['data-fit'] = data_fit_loss
            self.metric_state['data-fit'].append(data_fit_loss)
            
        for metric_name, metric_func in self.metric_list.items():
            val = metric_func(
                mean_source_light_img,
                std_source_light_img,
                samples_source_light_img,
                gt_source_light_img,
                data_temp['measurement']
            )
            val = val.item() if isinstance(val, torch.Tensor) else float(val)
            metric_dict[metric_name] = val
            self.metric_state[metric_name].append(val)

        # Optional lens-mass metrics, when the lens mass is inferred (a blind run) rather than
        # the repeated truth, over the same selected samples as the source-light metrics.
        lens_results = {}
        if inferred_lens_mass:
            mse, mae, nll_lens, coverage = lens_mass_metrics(samples_lens_mass, data['lens_mass'][0])
            self.lens_coverage.append(coverage)
            lens_metrics = {'lens_mse': mse.mean().item(), 'lens_nll': nll_lens.mean().item(),
                            'lens_ece': _coverage_ece(coverage),
                            # Per-parameter MAE (phi in radians, modulo pi); units differ, so no average.
                            **{f'lens_mae_{name}': mae[i].item() for i, name in enumerate(LENS_MASS_PARAMS)},
                            # Per-parameter Gaussian NLL of the truth; lens_nll is their mean.
                            **{f'lens_nll_{name}': nll_lens[i].item() for i, name in enumerate(LENS_MASS_PARAMS)}}
            for metric_name, val in lens_metrics.items():
                metric_dict[metric_name] = val
                self.metric_state.setdefault(metric_name, []).append(val)
            lens_results = {
                **lens_metrics,
                'mse_lens_mass_params': mse,
                'mae_lens_mass_params': mae,
                'nll_lens_mass_params': nll_lens,
                'ece_lens_mass_params': torch.tensor([_coverage_ece(coverage[:, i]) for i in range(coverage.shape[1])]),
                'coverage_lens_mass_params': coverage,
                'coverage_levels': torch.from_numpy(COVERAGE_LEVELS),
            }

        results_dict = {
            'mean_source_light_params': mean_source_light,
            'std_source_light_params': std_source_light,
            'error_source_light_params': torch.abs(mean_source_light - data['source_light'][0]),
            'gt_source_light_img': gt_source_light_img,
            'mean_source_light_img': mean_source_light_img,
            'std_source_light_img': std_source_light_img,
            'error_source_light_img': torch.abs(gt_source_light_img - mean_source_light_img),
            
            'mean_lens_mass_params': mean_lens_mass,
            'std_lens_mass_params': std_lens_mass,
            'error_lens_mass_params': _param_error(mean_lens_mass, data['lens_mass'][0]),
            'gt_lens_mass_img': gt_lens_mass_img,
            'mean_lens_mass_img': mean_lens_mass_img,
            'std_lens_mass_img': std_lens_mass_img,
            'gt_lens_light_img': gt_lens_light_img,
            'mean_lens_light_img': mean_lens_light_img,
            'std_lens_light_img': std_lens_light_img,
            'error_lens_light_img': error_lens_light_img,
            'error_lens_mass_img': torch.abs(gt_lens_mass_img - mean_lens_mass_img),
            **({
                'mean_lens_light_params': mean_lens_light,
                'std_lens_light_params': std_lens_light,
                'error_lens_light_params': _param_error(mean_lens_light, data['lens_light'][0]),
            } if samples_lens_light is not None else {}),
            
            **lens_results,
            'selected_idx': selected_idx,
            'measurement_pred': measurement_pred,
            'std_measurement': std_measurement,
            'error_measurement': torch.abs(measurement_pred - data['measurement'][0]),
        }
        
        for key, value in results_dict.items():
            results_dict[key] = value.detach().cpu() if isinstance(value, torch.Tensor) else value
        
        return metric_dict, results_dict
    
    def aggregate(self):
        """Averages over test images; a blind run also gets lens_ece_pooled, the lens-mass ECE
        pooled over all images, which is far less coarse than the per-image ECE of 5 parameters."""
        metric_aggregated = super(ImageSIEEvaluator, self).aggregate()
        if self.lens_coverage:
            metric_aggregated['lens_ece_pooled'] = _coverage_ece(torch.stack(self.lens_coverage, dim=1))
        return metric_aggregated

    @staticmethod
    def print_metrics(metric_dict: Dict, title: str='', logger: logging.Logger=None):
        lines = [
            title.center(60, '-'),
            f'PSNR: {metric_dict["psnr"]:.2f} dB\t  SSIM: {metric_dict["ssim"]:.4f}',
            f'NLL: {metric_dict["nll"]:.4f}\t  ECE: {metric_dict["ece"]:.4f}\t  OODR: {metric_dict["oodr"]*100:.2f} %',
            f'Data-fitting loss: {metric_dict["data-fit"]:.4e}',
            *([f'Lens mass  MSE: {metric_dict["lens_mse"]:.4e}\t  NLL: {metric_dict["lens_nll"]:.4f}\t  '
               f'ECE: {metric_dict["lens_ece"]:.4f}'
               + (f' (pooled {metric_dict["lens_ece_pooled"]:.4f})' if 'lens_ece_pooled' in metric_dict else '')]
              if 'lens_mse' in metric_dict else []),
            *(['Lens mass  MAE: ' + '  '.join(f'{name} {metric_dict[f"lens_mae_{name}"]:.4f}' for name in LENS_MASS_PARAMS)]
              if 'lens_mae_x0' in metric_dict else []),
            *(['Lens mass  NLL: ' + '  '.join(f'{name} {metric_dict[f"lens_nll_{name}"]:.4f}' for name in LENS_MASS_PARAMS)]
              if 'lens_nll_x0' in metric_dict else []),
            f'Time: {metric_dict["time"]:.1f} s\t  Peak GPU memory: {metric_dict["max_vram"]:.2f} GB',
            ''.center(60, '-'),
        ]
        for line in lines:
            logger.info(line) if logger is not None else print(line)