from pathlib import Path
from typing import Dict

import numpy as np
from astropy.visualization import (AsinhStretch, ImageNormalize,
                                   PercentileInterval)
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm

from utils.dataio import *
from utils.strong_lensing import *

FONT_WEIGHT = 'semibold'
CMAP_STD = 'PuBu'
CMAP_ERROR = 'PuRd'
CMAP_RATIO = 'Purples'
plt.rcParams.update({'font.weight': FONT_WEIGHT, 'font.family': 'DejaVu Serif'})


def plot_loss_curve(model_save_path, train_loss, val_loss, epoch_min, yscale: str='log'):
    n_epochs = len(train_loss)
    plt.figure(figsize=(12, 8))
    plt.plot(range(1, n_epochs+1), train_loss, '-o', markersize=4, label='Train Loss')
    plt.plot(range(1, n_epochs+1), val_loss, '-o', markersize=4, label='Valid Loss')
    plt.plot([epoch_min], [val_loss[epoch_min-1]], 'ro', markersize=7, label='Best Epoch')
    plt.title('Loss Curve', fontsize=18)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    # A Gaussian NLL is not positive, so not every loss can go on a log axis.
    plt.yscale(yscale)
    plt.legend(fontsize=15)
    file_name = Path(model_save_path) / 'loss_curve.jpg'
    plt.savefig(file_name, bbox_inches='tight')
    plt.close()
    

def visualize_data_strong_lensing(source_light, lens_kappa, lens_light, measurements, idx, dataset_path, name_operator, cmap):
    fig = plt.figure(figsize=(20, 5))
    gs = plt.GridSpec(4, 20)
    norm_kappa = LogNorm(vmin=1e-1, vmax=50.0)
    norm_img = ImageNormalize(vmin=0.0, vmax=source_light.max(), stretch=AsinhStretch(a=0.03), interval=PercentileInterval(99.8))
    # print(source_light.quantile(0.99))
    norm_meas = ImageNormalize(vmin=0.0, vmax=measurements.max(), stretch=AsinhStretch(a=0.03), interval=PercentileInterval(99.8))
    
    ax = plt.subplot(gs[0:4,0:4])
    ax.imshow(source_light, norm=norm_img, origin='lower', cmap=cmap)
    ax.set_title('Source Light', fontsize=14, fontweight=FONT_WEIGHT)
    ax.axis('off')
    cax = fig.add_axes([ax.get_position().x1+6e-3, ax.get_position().y0, 1e-2, ax.get_position().height])
    cb = plt.colorbar(mappable=ax.images[0], cax=cax, norm=norm_img)
    
    ax = plt.subplot(gs[0:4,5:9])
    ax.imshow(lens_kappa, origin='lower', cmap=cmap, norm=norm_kappa)
    ax.set_title('Lens mass $\kappa$', fontsize=14, fontweight=FONT_WEIGHT)
    ax.axis('off')
    cax = fig.add_axes([ax.get_position().x1+6e-3, ax.get_position().y0, 1e-2, ax.get_position().height])
    cb = plt.colorbar(mappable=ax.images[0], cax=cax, norm=norm_kappa)
    
    ax = plt.subplot(gs[0:4,10:14])
    ax.imshow(lens_light, norm=norm_meas, origin='lower', cmap=cmap)
    ax.set_title('Lens light', fontsize=14, fontweight=FONT_WEIGHT)
    ax.axis('off')
    cax = fig.add_axes([ax.get_position().x1+6e-3, ax.get_position().y0, 1e-2, ax.get_position().height])
    cb = plt.colorbar(mappable=ax.images[0], cax=cax, norm=norm_meas)
    
    ax = plt.subplot(gs[0:4,15:19])
    ax.imshow(measurements, norm=norm_meas, origin='lower', cmap=cmap)
    ax.set_title('Measurement', fontsize=14, fontweight=FONT_WEIGHT)
    ax.axis('off')
    cax = fig.add_axes([ax.get_position().x1+6e-3, ax.get_position().y0, 1e-2, ax.get_position().height])
    cb = plt.colorbar(mappable=ax.images[0], cax=cax, norm=norm_meas)
    
    plt.savefig(Path(dataset_path) / f'vis_{name_operator}' / f'vis_{idx}.png', bbox_inches='tight', dpi=128)
    plt.close()
    
    
# The n-sigma contour of a 2D Gaussian encloses 1 - exp(-n^2/2) of the volume, not the 1D
# 68/95/99.7 per cent -- see https://corner.readthedocs.io/en/latest/pages/sigmas/. These four
# sigmas are corner.py's defaults and come out at (11.8, 39.3, 67.5, 86.4) per cent.
CONTOUR_SIGMAS = np.array([0.5, 1.0, 1.5, 2.0])
CONTOUR_FRACS = tuple(1.0 - np.exp(-0.5 * CONTOUR_SIGMAS ** 2))

IMAGE_SIE_PHI_LABELS = [
    r'$x_0^{m}$', r'$y_0^{m}$', r'$q^{m}$', r'$\phi^{m}$', r'$R_{\mathrm{Ein}}$',
    r'$x_0^{l}$', r'$y_0^{l}$', r'$q^{l}$', r'$\phi^{l}$', r'$n$', r'$R_e$', r'$I_e$',
]


def visualize_corner_image_sie(result_path: str, samples_lens_mass: np.ndarray, samples_lens_light: np.ndarray=None,
                               gt_lens_mass: np.ndarray=None, gt_lens_light: np.ndarray=None,
                               labels: list=None, color: str='C0', gt_color: str='crimson',
                               mean_color: str='navy', bins: int=25):
    """Corner plot of the PRISM lens parameters phi = [lens_mass(5), lens_light(7)].

    With `operator.lens_light=false` the sampler infers the 5 mass parameters only;
    pass `samples_lens_light=None` and the plot covers those alone.

    Diagonal panels show 1D marginals; lower-triangle panels show 2D marginals.
    Ground-truth values (if given) are marked in red; the posterior mean is marked in blue.
    """
    def _to_np(x):
        if x is None:
            return None
        if hasattr(x, 'detach'):
            x = x.detach().cpu().numpy()
        return np.asarray(x)

    samples_lens_mass = _to_np(samples_lens_mass)
    samples_lens_mass = samples_lens_mass.reshape(samples_lens_mass.shape[0], -1)
    n_mass = samples_lens_mass.shape[-1]
    samples_lens_light = _to_np(samples_lens_light)
    if samples_lens_light is None:
        samples = samples_lens_mass
    else:
        samples_lens_light = samples_lens_light.reshape(samples_lens_light.shape[0], -1)
        samples = np.concatenate([samples_lens_mass, samples_lens_light], axis=-1)
    n_dim = samples.shape[1]

    # phi sits at index 3 of both lens_mass (5) and lens_light (7).
    angle_dims = [i for i in (3, n_mass + 3) if i < n_dim]

    gt = None
    if gt_lens_mass is not None:
        gt = _to_np(gt_lens_mass).reshape(-1)
        if samples_lens_light is not None and gt_lens_light is not None:
            gt = np.concatenate([gt, _to_np(gt_lens_light).reshape(-1)])
        # A truth of a different length than the samples cannot be laid over them.
        gt = gt if gt.size == n_dim else None
    if gt is not None:
        # The generator draws phi over [0, 2*pi) while the sampler infers over one
        # period [0, pi), so an unfolded truth plots a full pi away from a posterior
        # that is actually correct. Fold it into the period the samples live in.
        gt[angle_dims] = np.remainder(gt[angle_dims], ANGLE_PERIOD)

    mean = np.nanmean(np.where(np.isfinite(samples), samples, np.nan), axis=0)
    # Same reason: a plain mean over a pi-periodic angle lands between two equivalent
    # modes when the samples straddle the 0/pi boundary.
    for i in angle_dims:
        doubled = 2.0 * samples[:, i]
        doubled = doubled[np.isfinite(doubled)]
        if doubled.size:
            mean[i] = np.remainder(0.5 * np.arctan2(np.sin(doubled).mean(), np.cos(doubled).mean()), ANGLE_PERIOD)

    def _contour_levels(h2d: np.ndarray, fractions=CONTOUR_FRACS):
        """Credible-region levels for a 2D histogram at the 2D-Gaussian sigmas."""
        flat = h2d.ravel()
        flat = flat[flat > 0]
        if flat.size < 3:
            return []
        sortflat = np.sort(flat)[::-1]
        cum = np.cumsum(sortflat) / np.cumsum(sortflat)[-1]
        levels = []
        for frac in fractions:
            idx = int(np.searchsorted(cum, frac))
            idx = min(idx, sortflat.size - 1)
            levels.append(float(sortflat[idx]))
        return sorted(set(levels))

    if labels is None:
        labels = (IMAGE_SIE_PHI_LABELS[:n_dim] if n_dim <= len(IMAGE_SIE_PHI_LABELS)
                  else [f'$\\phi_{{{i}}}$' for i in range(n_dim)])

    # Per-dim finite ranges (union of samples and GT), padded.
    ranges = []
    for i in range(n_dim):
        col = samples[:, i]
        col = col[np.isfinite(col)]
        if col.size == 0:
            lo, hi = -1.0, 1.0
        else:
            lo, hi = float(np.min(col)), float(np.max(col))
        if gt is not None and np.isfinite(gt[i]):
            lo, hi = min(lo, float(gt[i])), max(hi, float(gt[i]))
        if hi <= lo:
            hi = lo + 1e-6
        pad = 0.05 * (hi - lo)
        ranges.append((lo - pad, hi + pad))

    fig, axes = plt.subplots(n_dim, n_dim, figsize=(1.6 * n_dim, 1.6 * n_dim), squeeze=False)

    for i in range(n_dim):
        for j in range(n_dim):
            ax = axes[i, j]
            if j > i:
                ax.axis('off')
                continue

            if i == j:
                col = samples[:, i]
                col = col[np.isfinite(col)]
                if col.size > 0:
                    ax.hist(col, bins=bins, range=ranges[i], color=color, alpha=0.7, density=True)
                if gt is not None and np.isfinite(gt[i]):
                    ax.axvline(float(gt[i]), color=gt_color, lw=1.5)
                if np.isfinite(mean[i]):
                    ax.axvline(float(mean[i]), color=mean_color, lw=1.5, ls='--')
                ax.set_xlim(*ranges[i])
                ax.set_yticks([])
            else:
                xj, yi = samples[:, j], samples[:, i]
                mask = np.isfinite(xj) & np.isfinite(yi)
                if mask.sum() > 2:
                    h2d, xedges, yedges = np.histogram2d(
                        xj[mask], yi[mask], bins=bins, range=[ranges[j], ranges[i]],
                    )
                    xc = 0.5 * (xedges[:-1] + xedges[1:])
                    yc = 0.5 * (yedges[:-1] + yedges[1:])
                    xgrid, ygrid = np.meshgrid(xc, yc)
                    levels = _contour_levels(h2d)
                    if levels:
                        ax.contour(
                            xgrid, ygrid, h2d, levels=levels,
                            colors=color, linewidths=0.9, alpha=0.9,
                        )
                    ax.scatter(xj[mask], yi[mask], s=6, color=color, alpha=0.25, edgecolors='none')
                if gt is not None and np.isfinite(gt[j]) and np.isfinite(gt[i]):
                    ax.axvline(float(gt[j]), color=gt_color, lw=1.0, alpha=0.8)
                    ax.axhline(float(gt[i]), color=gt_color, lw=1.0, alpha=0.8)
                    ax.plot(float(gt[j]), float(gt[i]), 's', color=gt_color, ms=4)
                if np.isfinite(mean[j]) and np.isfinite(mean[i]):
                    ax.axvline(float(mean[j]), color=mean_color, lw=1.0, ls='--', alpha=0.8)
                    ax.axhline(float(mean[i]), color=mean_color, lw=1.0, ls='--', alpha=0.8)
                    ax.plot(float(mean[j]), float(mean[i]), 'o', color=mean_color, ms=4)
                ax.set_xlim(*ranges[j])
                ax.set_ylim(*ranges[i])

            if i == n_dim - 1:
                ax.set_xlabel(labels[j], fontsize=11, fontweight=FONT_WEIGHT)
                for lbl in ax.get_xticklabels():
                    lbl.set_rotation(45)
                    lbl.set_fontsize(7)
            else:
                ax.set_xticklabels([])
            if j == 0 and i != 0:
                ax.set_ylabel(labels[i], fontsize=11, fontweight=FONT_WEIGHT)
                for lbl in ax.get_yticklabels():
                    lbl.set_fontsize(7)
            else:
                ax.set_yticklabels([])

    plt.savefig(Path(result_path) / 'corner_phi.png', bbox_inches='tight', dpi=128)
    plt.close(fig)


def _image_sie_to_numpy(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.squeeze(np.asarray(value))


def _image_sie_source_image(value, img_size):
    value = _image_sie_to_numpy(value)
    if value is None:
        return None
    flat = value.reshape(-1)
    if flat.size == img_size * img_size + 3:
        return flat[2:-1].reshape(img_size, img_size)
    if flat.size == img_size * img_size:
        return flat.reshape(img_size, img_size)
    return np.squeeze(value)


def _image_sie_lens_mass_image(params, pixel_scale, img_size):
    if params is None or "sie_caustics" not in globals():
        return None
    params = torch.as_tensor(_image_sie_to_numpy(params).reshape(-1), dtype=torch.float32)
    try:
        return _image_sie_to_numpy(sie_caustics(pixel_scale, img_size, *params))
    except Exception:
        return None


def _image_sie_lens_light_image(params, pixel_scale, img_size):
    if params is None or "sersic_caustics" not in globals():
        return None
    params = torch.as_tensor(_image_sie_to_numpy(params).reshape(-1), dtype=torch.float32)
    try:
        return _image_sie_to_numpy(sersic_caustics(pixel_scale, img_size, *params))
    except Exception:
        return None


def _image_sie_asinh_norm(reference, percentile: float=None):
    """Asinh normalization for one panel (or a row sharing a scale).

        `percentile` sets the upper limit from the reference image itself -- e.g. 99 clips the
        brightest 1% of pixels -- instead of the fixed 2.0 of the normalized model space. Use it
        where the panel's own dynamic range is what matters, as for the measurement row, whose
        arcs sit far below the fixed limit and wash out against it.
    """
    reference = _image_sie_to_numpy(reference)
    if reference is None:
        return None
    finite = reference[np.isfinite(reference)]
    if finite.size == 0:
        return None
    vmax = 2.0 if percentile is None else float(np.percentile(finite, percentile))
    if vmax <= 0:
        vmax = 1.0
    return ImageNormalize(vmin=0.0, vmax=vmax, stretch=AsinhStretch(a=0.03), interval=PercentileInterval(99.8))


def _image_sie_stack_std(images):
    images = [_image_sie_to_numpy(image) for image in images]
    images = [image for image in images if image is not None]
    if not images:
        return None
    return np.std(np.stack(images, axis=0), axis=0)


def _image_sie_show(ax, image, title, cmap, norm=None):
    ax.set_title(title, fontsize=12, fontweight=FONT_WEIGHT)
    ax.set_xticks([])
    ax.set_yticks([])
    if image is None:
        ax.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax.transAxes)
        return None
    return ax.imshow(image, cmap=cmap, norm=norm)


def _image_sie_add_panel_colorbar(fig, ax, mappable):
    if mappable is None:
        return
    fig.colorbar(mappable, ax=ax, location="right", fraction=0.046, pad=0.02)


def _image_sie_add_row_colorbar(fig, row_axes, mappable):
    if mappable is None:
        return
    fig.colorbar(mappable, ax=list(row_axes), location="right", fraction=0.025, pad=0.02)


def visualize_samples_image_sie(result_path: str, data: Dict, results: Dict, log: Dict, cmap: str):
    measurement = _image_sie_to_numpy(data.get("measurement"))
    img_size = int(measurement.shape[-1])
    pixel_scale = log.get("config", {}).get("inverse_problem", {}).get("dataset", {}).get("pixel_scale", 0.1)

    gt_source = _image_sie_to_numpy(results.get("gt_source_light_img"))
    if gt_source is None:
        gt_source = _image_sie_source_image(data.get("source_light"), img_size)

    source_samples = [_image_sie_source_image(sample, img_size) for sample in list(results.get("samples_source_light", []))]
    source_samples = [sample for sample in source_samples if sample is not None]

    mean_source = _image_sie_to_numpy(results.get("mean_source_light_img"))
    if mean_source is None and source_samples:
        mean_source = np.mean(source_samples, axis=0)

    source_std = _image_sie_to_numpy(results.get("std_source_light_img"))
    if source_std is None:
        source_std = _image_sie_stack_std(source_samples)

    source_error = _image_sie_to_numpy(results.get("error_source_light_img"))
    if source_error is None and gt_source is not None and mean_source is not None:
        source_error = np.abs(gt_source - mean_source)

    gt_lens_mass = _image_sie_to_numpy(results.get("gt_lens_mass_img"))
    if gt_lens_mass is None:
        gt_lens_mass = _image_sie_lens_mass_image(data.get("lens_mass"), pixel_scale, img_size)

    mean_lens_mass = _image_sie_to_numpy(results.get("mean_lens_mass_img"))
    lens_mass_error = _image_sie_to_numpy(results.get("error_lens_mass_img"))
    if lens_mass_error is None and gt_lens_mass is not None and mean_lens_mass is not None:
        lens_mass_error = np.abs(gt_lens_mass - mean_lens_mass)
    lens_mass_samples = [_image_sie_lens_mass_image(sample, pixel_scale, img_size) for sample in list(results.get("samples_lens_mass", []))]
    lens_mass_std = _image_sie_to_numpy(results.get("std_lens_mass_img"))
    if lens_mass_std is None:
        lens_mass_std = _image_sie_stack_std(lens_mass_samples)

    gt_lens_light = _image_sie_to_numpy(results.get("gt_lens_light_img"))
    if gt_lens_light is None:
        gt_lens_light = _image_sie_lens_light_image(data.get("lens_light"), pixel_scale, img_size)
    lens_light_samples = [_image_sie_lens_light_image(sample, pixel_scale, img_size) for sample in list(results.get("samples_lens_light", []))]
    mean_lens_light = _image_sie_to_numpy(results.get("mean_lens_light_img"))
    if mean_lens_light is None:
        mean_lens_light = gt_lens_light
    lens_light_std = _image_sie_to_numpy(results.get("std_lens_light_img"))
    if lens_light_std is None:
        lens_light_std = np.zeros_like(gt_lens_light) if gt_lens_light is not None else None
    lens_light_error = _image_sie_to_numpy(results.get("error_lens_light_img"))
    if lens_light_error is None:
        lens_light_error = np.abs(gt_lens_light - mean_lens_light) if gt_lens_light is not None else None

    measurement_pred = _image_sie_to_numpy(results.get("measurement_pred"))
    measurement_std = _image_sie_to_numpy(results.get("std_measurement"))
    measurement_error = _image_sie_to_numpy(results.get("error_measurement"))

    n_sample_cols = max(1, min(len(source_samples), 6))
    n_cols = 5 + n_sample_cols
    fig, axes = plt.subplots(4, n_cols, figsize=(3 * n_cols, 12), squeeze=False, constrained_layout=True)
    for ax in axes.ravel():
        ax.axis("off")

    norm_source = _image_sie_asinh_norm(gt_source)
    norm_lens_mass = LogNorm(vmin=1e-1, vmax=max(50.0, np.nanmax(gt_lens_mass))) if gt_lens_mass is not None and np.nanmax(gt_lens_mass) > 0 else None
    norm_lens_light = _image_sie_asinh_norm(gt_lens_light)
    norm_measurement = _image_sie_asinh_norm(measurement, percentile=99.0)
    norm_source_std = _image_sie_asinh_norm(source_std)
    norm_source_error = _image_sie_asinh_norm(source_error)
    norm_lens_mass_std = _image_sie_asinh_norm(lens_mass_std)
    norm_lens_mass_error = _image_sie_asinh_norm(lens_mass_error)
    norm_lens_light_std = _image_sie_asinh_norm(lens_light_std)
    norm_lens_light_error = _image_sie_asinh_norm(lens_light_error)
    norm_measurement_std = _image_sie_asinh_norm(measurement_std)
    norm_measurement_error = _image_sie_asinh_norm(measurement_error)

    source_gt_mappable = _image_sie_show(axes[0, 0], gt_source, "Source GT", cmap, norm_source)
    source_mean_mappable = _image_sie_show(axes[0, 1], mean_source, "Source mean", cmap, norm_source)
    source_std_mappable = _image_sie_show(axes[0, 2], source_std, "Source std.", cmap, norm_source_std)
    source_error_mappable = _image_sie_show(axes[0, 3], source_error, "Source abs. error", cmap, norm_source_error)
    source_sample_mappable = None
    for idx, image in enumerate(source_samples[:n_sample_cols]):
        sample_mappable = _image_sie_show(axes[0, 5 + idx], image, f"Source sample {idx}", cmap, norm_source)
        source_sample_mappable = source_sample_mappable or sample_mappable

    lens_mass_sample_mappable = None
    for idx, image in enumerate(lens_mass_samples[:n_sample_cols]):
        sample_mappable = _image_sie_show(axes[1, 5 + idx], image, f"Lens mass sample {idx}", cmap, norm_lens_mass)
        lens_mass_sample_mappable = lens_mass_sample_mappable or sample_mappable

    lens_light_sample_mappable = None
    for idx, image in enumerate(lens_light_samples[:n_sample_cols]):
        sample_mappable = _image_sie_show(axes[2, 5 + idx], image, f"Lens light sample {idx}", cmap, norm_lens_light)
        lens_light_sample_mappable = lens_light_sample_mappable or sample_mappable

    lens_mass_gt_mappable = _image_sie_show(axes[1, 0], gt_lens_mass, "Lens mass GT", cmap, norm_lens_mass)
    lens_mass_mean_mappable = _image_sie_show(axes[1, 1], mean_lens_mass, "Lens mass mean", cmap, norm_lens_mass)
    lens_mass_std_mappable = _image_sie_show(axes[1, 2], lens_mass_std, "Lens mass std.", cmap, norm_lens_mass_std)
    lens_mass_error_mappable = _image_sie_show(axes[1, 3], lens_mass_error, "Lens mass abs. error", cmap, norm_lens_mass_error)
    lens_light_gt_mappable = _image_sie_show(axes[2, 0], gt_lens_light, "Lens light GT", cmap, norm_lens_light)
    lens_light_mean_mappable = _image_sie_show(axes[2, 1], mean_lens_light, "Lens light mean", cmap, norm_lens_light)
    lens_light_std_mappable = _image_sie_show(axes[2, 2], lens_light_std, "Lens light std.", cmap, norm_lens_light_std)
    lens_light_error_mappable = _image_sie_show(axes[2, 3], lens_light_error, "Lens light abs. error", cmap, norm_lens_light_error)
    measurement_gt_mappable = _image_sie_show(axes[3, 0], measurement, "Measurement GT", cmap, norm_measurement)
    measurement_mean_mappable = _image_sie_show(axes[3, 1], measurement_pred, "Measurement pred.", cmap, norm_measurement)
    measurement_std_mappable = _image_sie_show(axes[3, 2], measurement_std, "Measurement std.", cmap, norm_measurement_std)
    measurement_error_mappable = _image_sie_show(axes[3, 3], measurement_error, "Measurement abs. error", cmap, norm_measurement_error)

    for ax, mappable in [
        (axes[0, 0], source_gt_mappable),
        (axes[0, 1], source_mean_mappable),
        (axes[0, 2], source_std_mappable),
        (axes[0, 3], source_error_mappable),
        (axes[1, 0], lens_mass_gt_mappable),
        (axes[1, 1], lens_mass_mean_mappable),
        (axes[1, 2], lens_mass_std_mappable),
        (axes[1, 3], lens_mass_error_mappable),
        (axes[2, 0], lens_light_gt_mappable),
        (axes[2, 1], lens_light_mean_mappable),
        (axes[2, 2], lens_light_std_mappable),
        (axes[2, 3], lens_light_error_mappable),
        (axes[3, 0], measurement_gt_mappable),
        (axes[3, 1], measurement_mean_mappable),
        (axes[3, 2], measurement_std_mappable),
        (axes[3, 3], measurement_error_mappable),
    ]:
        _image_sie_add_panel_colorbar(fig, ax, mappable)

    _image_sie_add_row_colorbar(fig, axes[0, 5:], source_sample_mappable or source_gt_mappable)
    _image_sie_add_row_colorbar(fig, axes[1, 5:], lens_mass_sample_mappable or lens_mass_gt_mappable)
    _image_sie_add_row_colorbar(fig, axes[2, 5:], lens_light_sample_mappable or lens_light_gt_mappable)

    plt.savefig(Path(result_path) / "visualization.png", bbox_inches="tight", dpi=128)
    plt.close(fig)
