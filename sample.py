import gc
import logging
import os
import warnings
from pathlib import Path
from time import time

os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0 8.6 9.0'
    
import hydra
import torch
import wandb
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.distributed import (destroy_process_group, init_process_group,
                               is_initialized)

from utils.dataio import *
from utils.logger import setup_logger
from utils.metrics import *
from utils.name import *
from utils.prior import build_image_sie_prior_specs
from utils.torch import *

warnings.filterwarnings('ignore', category=UserWarning, module='torchvision.models._utils')


def unnormalize_source_samples(samples, operator_config):
    inputs = (samples + operator_config.unnorm_shift) * operator_config.unnorm_scale
    inputs = inputs.clamp(0.0, 1.0)
    normalization = getattr(operator_config, 'norm', getattr(operator_config, 'normalization', 'per_image_asinh'))
    clip = float(getattr(operator_config, 'norm_clip', getattr(operator_config, 'normalization_clip', 1.0)))

    if normalization == 'global_clipped_gamma':
        gamma = float(getattr(operator_config, 'norm_gamma', getattr(operator_config, 'normalization_gamma', 1.0)))
        return clip * inputs.pow(1.0 / gamma)

    if normalization == 'global_clipped_linear':
        return clip * inputs

    if normalization == 'global_clipped_asinh':
        asinh_one = torch.asinh(torch.ones((), dtype=inputs.dtype, device=inputs.device))
        return clip * torch.sinh(inputs * asinh_one)

    if normalization == 'per_image_asinh':
        asinh_one = torch.asinh(torch.ones((), dtype=inputs.dtype, device=inputs.device))
        return torch.sinh(inputs * asinh_one)

    raise ValueError(f'Unknown source normalization: {normalization}')


def image_sie_source_params_from_images(samples, data):
    samples = samples.squeeze(1) if samples.dim() == 4 and samples.shape[1] == 1 else samples
    samples = samples.flatten(start_dim=1)
    num_samples = samples.shape[0]

    source_light = data['source_light']
    source_center = source_light[0, :2].to(device=samples.device, dtype=samples.dtype)
    pixel_scale = source_light[0, -1:].to(device=samples.device, dtype=samples.dtype)

    source_center = source_center.repeat(num_samples, 1)
    pixel_scale = pixel_scale.repeat(num_samples, 1)
    return torch.cat([source_center, samples, pixel_scale], dim=-1)


@hydra.main(version_base='1.3', config_path='configs', config_name='sample')
def posterior_sampling(config):
    if config.wandb:
        wandb.init(project=config.inverse_problem.operator.name, 
                   group=config.sampler.name, 
                   config=OmegaConf.to_container(config), 
                   reinit="finish_previous")
        config = OmegaConf.create(dict(wandb.config))
    
    # Create result path.
    name_data = get_name_data(config.inverse_problem.dataset)
    name_operator = get_name_operator(config.inverse_problem.operator)
    name_sampler = get_name_sampler(config.sampler)
    result_path = Path(config.result_path) / config.inverse_problem.name / name_data / name_operator / config.sampler.name / name_sampler
    result_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize distributed training.
    init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"])) # Set the device for this process.
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    device_count, device_name = torch.cuda.device_count(), torch.cuda.get_device_name()
    
    # Set up logger.
    logger = setup_logger(config.sampler.name, level=logging.INFO if global_rank == 0 else logging.ERROR)
    logger.info('Start posterior sampling with %s for %s.', config.sampler.name, config.inverse_problem.name)
    logger.info('GPU: %s x %s.', device_count, device_name)
    
    testset = instantiate(config.inverse_problem.dataset, task=config.inverse_problem.name, name_data=name_data, name_operator=name_operator, _recursive_=False)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False)
    
    img_shape = [config.inverse_problem.dataset.num_channels, config.inverse_problem.dataset.img_size, config.inverse_problem.dataset.img_size]
    
    # Load pretrained model.
    name_model = get_name_model(config.model)
    model_save_path = Path(config.model_save_path) / config.model.type / name_data / name_model
    checkpoint = torch.load(model_save_path / f'checkpoint_{config.pretrained_epochs}epochs.pth', weights_only=True)
    model = instantiate(config.model.model_config)
    model.load_state_dict(checkpoint['ema_state_dict'])
    logger.info('Successfully loaded checkpoint from %s epochs.', config.pretrained_epochs)
    model.to(local_rank).eval()

    testset = instantiate(config.inverse_problem.dataset, task=config.inverse_problem.name, name_data=name_data, name_operator=name_operator, _recursive_=False)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False)

    forward_operator = instantiate(config.inverse_problem.operator)
    sampler_kwargs = {}
    # `sampler.accelerate` stands a flow map in for the reverse integration while rho anneals,
    # so the map is a second checkpoint alongside the prior model. It is named by `acc_model`
    # rather than derived, since any compatible map may be used.
    if config.sampler.get('accelerate'):
        acc_config = config.get('acc_model')
        if acc_config is None:
            raise ValueError('sampler.accelerate is set but acc_model is null; select the flow-map '
                             'config to use while rho anneals, e.g. model@acc_model=linear-mfm_ncsnpp_64.')
        acc_epochs = config.acc_pretrained_epochs or config.pretrained_epochs
        acc_path = (Path(config.model_save_path) / acc_config.type / name_data / get_name_model(acc_config)
                    / f'checkpoint_{acc_epochs}epochs.pth')
        acc_model = instantiate(acc_config.model_config)
        acc_model.load_state_dict(torch.load(acc_path, weights_only=True)['ema_state_dict'])
        sampler_kwargs['acc_model'] = acc_model.to(local_rank).eval()
        logger.info('accelerate=%s: map from %s', config.sampler.accelerate, acc_path)
    if config.sampler.name in ('prism', 'blind-flowsgs', 'gibbs_ddrm'):
        forward_operator.blind = True
        sampler_kwargs['prior'] = build_image_sie_prior_specs(
            config.inverse_problem.dataset, lens_light=config.inverse_problem.operator.lens_light)
    sampler = instantiate(config.sampler, img_shape=img_shape, model=model, forward_operator=forward_operator, device=torch.device(f'cuda:{local_rank}'), **sampler_kwargs)
    evaluator = instantiate(
        config.inverse_problem.evaluator,
        forward_operator=forward_operator,
        pixel_scale=config.inverse_problem.dataset.pixel_scale,
        img_size=config.inverse_problem.dataset.img_size
    )
    
    for idx, data in enumerate(test_loader):
        for key, value in data.items():
            data[key] = value.cuda() if isinstance(value, torch.Tensor) else value
                
        data_idx = testset.idx_map(idx)
        logger.info(f'Running posterior sampling on test sample {data_idx} ...')
        sample_dir = result_path / f'{data_idx}'
        sample_dir.mkdir(parents=True, exist_ok=True)

        torch.cuda.reset_peak_memory_stats()
        
        forward_operator.load_parameters(data)

        t_start = time()
        outputs = sampler(
            measurement=data['measurement'], 
            num_samples=config.num_samples//world_size,
            verbose=config.verbose and global_rank == 0,
            inspect_trajectory=config.inspect_trajectory
        )
        # samples = torch.randn(config.num_samples//world_size, *img_shape).cuda() * 0.01 + data['mean_pos']
        samples = gather_tensors(outputs['samples'])
        samples = forward_operator.unnormalize(samples)

        samples_lens_light = None
        inferred_lens_mass = isinstance(outputs, dict) and 'samples_lens_mass' in outputs
        # Lens samples per source sample (samplers.lens_conditional); 1 for a plain joint sampler.
        lens_per_source = int(outputs.get('lens_per_source', 1)) if isinstance(outputs, dict) else 1
        if config.inverse_problem.name == 'image-sie':
            samples_source_light = image_sie_source_params_from_images(samples, data)
            if inferred_lens_mass:
                samples_lens_mass = gather_tensors(outputs['samples_lens_mass'])
            else:
                samples_lens_mass = data['lens_mass'].repeat(samples_source_light.shape[0], 1)
            if isinstance(outputs, dict) and 'samples_lens_light' in outputs:
                samples_lens_light = gather_tensors(outputs['samples_lens_light'])
        else:
            samples_lens_mass = samples
            samples_source_light = None
        t_end = time()
        
        with torch.no_grad():
            vram = device_count * torch.cuda.max_memory_allocated() / 1024 ** 3
            if samples_source_light is None:
                metrics, results = evaluator(samples, data, t_end-t_start, vram)
            else:
                metrics, results = evaluator(samples_lens_mass, samples_source_light, data, t_end-t_start, vram,
                                             samples_lens_light=samples_lens_light, lens_per_source=lens_per_source)
            evaluator.print_metrics(metrics, title=f' Metric results on sample {data_idx}: ', logger=logger)
        
        # Save log.
        log = {
            'config': OmegaConf.to_container(config, resolve=True), 
            'gpu': device_name, 'device_count': device_count,
            **metrics
        }
        # Rank 0 owns every write: all ranks reach here with identical data, and concurrent
        # writes to the same path interleave (a log.json ends up holding two JSON documents).
        if global_rank == 0:
            save_log(sample_dir, log)
        if config.wandb:
            wandb.log(metrics, step=idx)
        
        # Save results.
        samples_lens_mass = samples_lens_mass.detach().cpu()
        samples_source_light = samples_source_light.detach().cpu() if samples_source_light is not None else None
        samples_lens_light = samples_lens_light.detach().cpu() if samples_lens_light is not None else None
        # mean_lens_mass, std_lens_mass = samples_lens_mass.mean(0), samples_lens_mass.std(0)
        # mean_source_light, std_source_light = samples_source_light.mean(0), samples_source_light.std(0)
        for key, value in data.items():
            data[key] = value.squeeze().cpu().numpy() if isinstance(value, torch.Tensor) else value
        # The lens samples of the first num_samples_save sources: lens_per_source each.
        results['lens_per_source'] = lens_per_source
        results['samples_lens_mass'] = samples_lens_mass[:config.num_samples_save * lens_per_source]
        if samples_source_light is not None:
            results['samples_source_light'] = samples_source_light[:config.num_samples_save]
        if samples_lens_light is not None:
            results['samples_lens_light'] = samples_lens_light[:config.num_samples_save * lens_per_source]
        if config.inspect_trajectory:
            # Image trajectories are in model space and need unnormalizing; the parameter
            # trajectories are whitened coordinates and must be left alone.
            for key in ('x_list', 'z_list'):
                if key in outputs:
                    results[key] = forward_operator.unnormalize(gather_tensors(outputs[key], dim=1))
            for key in ('phi_list', 'u_list', 'zu_list'):
                if key in outputs:
                    results[key] = gather_tensors(outputs[key], dim=1)
        if global_rank == 0:
            torch.save(results, sample_dir / f'results_{config.num_samples}samples.pth')
        
        # np.save(os.path.join(result_path, f'{data_idx}', f'mean_lens_mass_{config.num_samples}samples.npy'), mean_lens_mass)
        # np.save(os.path.join(result_path, f'{data_idx}', f'std_lens_mass_{config.num_samples}samples.npy'), std_lens_mass)
        # np.save(os.path.join(result_path, f'{data_idx}', f'mean_source_light_{config.num_samples}samples.npy'), mean_source_light)
        # np.save(os.path.join(result_path, f'{data_idx}', f'std_source_light_{config.num_samples}samples.npy'), std_source_light)
        # if config.num_samples_save > 0:
        #     np.save(os.path.join(result_path, f'{data_idx}', f'{config.num_samples_save}samples_lens_mass.npy'), samples_lens_mass[:config.num_samples_save])
        #     np.save(os.path.join(result_path, f'{data_idx}', f'{config.num_samples_save}samples_source_light.npy'), samples_source_light[:config.num_samples_save])


        # Visualization.
        from utils.visualization import (visualize_corner_image_sie,
                                         visualize_samples_image_sie)
        if global_rank == 0:                       # figures are files too -- one writer only
            if config.inverse_problem.name == 'image-sie':
                visualize_samples_image_sie(sample_dir, data, results, log, config.inverse_problem.dataset.cmap)
                # With operator.lens_light=false the sampler returns the 5 mass parameters
                # only; the corner plot then covers those alone. A non-blind run has no
                # inferred parameters to plot at all (samples_lens_mass is the repeated truth).
                if inferred_lens_mass:
                    visualize_corner_image_sie(
                        sample_dir,
                        samples_lens_mass, samples_lens_light,
                        gt_lens_mass=data.get('lens_mass'), gt_lens_light=data.get('lens_light'),
                    )
        
        logger.info('Results saved to %s.', sample_dir)

        # Free GPU memory for next iteration: run GC then release cached allocator memory.
        del samples, samples_lens_mass, samples_source_light
        for key in list(data.keys()):
            data[key] = None  # break refs to numpy arrays from this batch
        gc.collect()
        torch.cuda.empty_cache()

    # Aggregate the metrics.
    metric_aggregated = evaluator.aggregate()
    evaluator.print_metrics(metric_aggregated, title=' Aggregated metric results: ', logger=logger)
    if config.wandb:
        wandb.log(metric_aggregated)
        wandb.finish()


if __name__ == '__main__':
    try:
        posterior_sampling()
    finally:
        if is_initialized():
            destroy_process_group()
