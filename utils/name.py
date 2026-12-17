import re
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig


def get_name_data(config_data: DictConfig) -> str:
    name_list = [f'lens={config_data.lens.name}']
    if config_data.lens.name == 'euclid-q1':
        name_list.append(config_data.lens.mode)
    else:
        raise NotImplementedError(f'Unknown data name: {config_data.lens.name}.')
    
    name_list.append(f'source={config_data.source.name}')
    if config_data.source.name == 'cosmos2025':
        name_list.append(config_data.source.mode)
    elif config_data.source.name == 'tng50-1':
        name_list.append(f'snapshot={config_data.source.snapshot}')
        name_list.append(f'band={config_data.band}')
    else:
        raise NotImplementedError(f'Unknown data name: {config_data.source.name}.')
    
    name_list.append(f'ps={config_data.pixel_scale:.1e}')
    name_list.append(f'{config_data.img_size}x{config_data.img_size}')
    if config_data.normalize:
        name_list.append('normalized')
    return '_'.join(name_list)


def get_name_optim(optim: DictConfig) -> str:
    return '_'.join(filter(None, [
        f'{optim.optimizer}',
        f'bs={optim.batch_size}',
        f'lr={optim.lr:.1e}',
        f'wd={optim.weight_decay:.1e}',
        f'clip={optim.clip:.1e}'
    ]))
    
    
def get_name_model(config: DictConfig) -> str:
    """Directory name of a model, including the `init=` tag from `optim_config` -- so one
        architecture warm-started from different checkpoints never shares a path."""
    model_config, loss_config, optim_config = config.model_config, config.loss_config, config.optim_config
    init = get_init(config)
    if model_config.architecture in ['ncsnpp', 'mfm-ncsnpp', 'adm']:
        ch_mult_str = '-'.join(map(str, model_config.channel_mult))
        attn_res_str = '-'.join(map(str, model_config.attn_resolutions))
        arch = '-'.join(filter(None, [
            loss_config.schedule,
            model_config.architecture,
            f"objective={loss_config.get('objective', 'mf')}" if model_config.architecture == 'mfm-ncsnpp' else None,
            # Self- and teacher-supervised runs of one objective are different models.
            'distill=teacher' if loss_config.get('distillation') else None,
            f'init={init}' if init else None,
            f'ch={model_config.model_channels}-{ch_mult_str}', 
            f'res={model_config.num_res_blocks}', 
            f'attn={attn_res_str}' if attn_res_str else 'attn=none',
            f'dropout={model_config.dropout:.1f}', 
            # f'embedding={model_config.embedding_type}',
        ]))
    else:
        raise NotImplementedError(f'Unknown model name: {model_config.name}.')

    optim = get_name_optim(optim_config)

    return '_'.join(filter(None, [arch, optim]))


def get_name_gt(name: str, seed: int=None) -> str:
    """Directory name of a ground-truth array (`lens_mass`, `lens_light`, `source_light`).

        These are drawn from the parameter distributions by the data generator, so they depend on
        its seed exactly as the measurements do -- and, unlike the measurements, they are not keyed
        by the operator. Tagging them keeps two seeds of one dataset from overwriting each other's
        ground truth while their measurements sit in separate directories. An unseeded run
        (`seed=null`) carries no tag, so data generated before seeding keeps its paths.
    """
    return '_'.join(filter(None, [name, f'seed={seed}' if seed is not None else None]))


def get_name_operator(operator_config: DictConfig) -> str:
    name_list = []
    if operator_config.name == 'image-sie':
        name_list.append(f'sigma_noise={operator_config.sigma_noise:.1e}')
    else:
        raise NotImplementedError(f'Unknown forward model name: {operator_config.name}.')
    # Only tagged when the deflector light is switched off, so measurements generated before
    # the flag existed keep the path they were written to.
    if not OmegaConf.select(operator_config, 'lens_light', default=True):
        name_list.append('no-lens-light')
    if operator_config.get('seed') is not None:
        name_list.append(f'seed={operator_config.seed}')
    return '_'.join(filter(None, name_list))
    

def _prox_suffix(config_llh) -> str:
    """Tag for the proximal likelihood step, appended to the likelihood-step string. The step
    is now an exact solve; the earlier CG runs are tagged _cg=N (cap N; 200 for uncapped)."""
    return '_exact'


def _lens_conditional_suffix(config_sampler: DictConfig):
    """Tag of the per-source lens draws of a blind sampler (samplers.lens_conditional); None when
    off, so runs without it keep their paths."""
    lc = config_sampler.get('lens_conditional')
    if lc is None or int(lc.per_source) <= 1:
        return None
    # Clip tagged only off its default (1e2): the PRISM name is already close to the 255-byte limit.
    clip = lc.get('clip')
    return f'cond={lc.per_source}x{lc.num_steps}-lr{lc.lr:.0e}' + ('' if clip is not None and float(clip) == 1e2 else f'-clip{clip}')


def get_name_sampler(config_sampler: DictConfig) -> str:
    if config_sampler.name == 'diffusion':
        return "_".join(filter(None, [
            f'schedule={config_sampler.diffusion_scheduler_config.schedule}',
            f'timestep={config_sampler.diffusion_scheduler_config.timestep}',
            f'scaling={config_sampler.diffusion_scheduler_config.scaling}',
            f'sigma={config_sampler.diffusion_scheduler_config.sigma_max:.1e}-{config_sampler.diffusion_scheduler_config.sigma_min:.1e}',
            f'steps={config_sampler.diffusion_scheduler_config.num_steps}',
        ]))
    elif config_sampler.name == 'dps':
        return "_".join(filter(None, [
            f'schedule={config_sampler.diffusion_scheduler_config.schedule}',
            f'timestep={config_sampler.diffusion_scheduler_config.timestep}',
            f'scaling={config_sampler.diffusion_scheduler_config.scaling}',
            f'sigma={config_sampler.diffusion_scheduler_config.sigma_max:.1e}-{config_sampler.diffusion_scheduler_config.sigma_min:.1e}',
            f'steps={config_sampler.diffusion_scheduler_config.num_steps}',
            f'zeta={config_sampler.zeta:.1e}',
        ]))
    elif config_sampler.name == 'pnp-dm':
        annealing, diffusion, lgvd = config_sampler.annealing_scheduler_config, config_sampler.diffusion_scheduler_config, config_sampler.lgvd_config
        name_annealing = '_'.join(filter(None, [
            'annealing',
            f'rho={annealing.rho_max:.1e}-{annealing.rho_min:.1e}-{annealing.alpha:.1e}',
            f'steps={annealing.num_steps}',
        ]))
        name_diffusion = '_'.join(filter(None, [
            'diffusion',
            f'schedule={diffusion.schedule}',
            f'timestep={diffusion.timestep}',
            f'sigma={diffusion.sigma_min:.1e}-{diffusion.sigma_final:.1e}',
            f'steps={diffusion.num_steps}',
        ]))
        name_lgvd = '_'.join(filter(None, [
            'lgvd',
            f'lr={lgvd.lr:.1e}',
            f'lr_min_ratio={lgvd.lr_min_ratio:.1e}',
            f'tau={lgvd.tau:.1e}',
            f'steps={lgvd.num_steps}',
        ]))
        if lgvd.lgvd:
            name_llh = name_lgvd
        else:
            name_llh = f'proximal_tau={lgvd.tau:.1e}' + _prox_suffix(lgvd)
        return '_'.join(filter(None, [name_annealing, name_diffusion, name_llh]))
    elif config_sampler.name == 'prism':
        annealing, diffusion = config_sampler.annealing_scheduler_config, config_sampler.diffusion_scheduler_config
        lgvd = config_sampler.lgvd_config
        # The direct lens step has no rho_param; runs without `param_step` predate it and are split.
        direct = config_sampler.get('param_step', 'split') == 'direct'
        window = config_sampler.get('param_rho_window')
        name_annealing = '_'.join(filter(None, [
            'anneal',
            f'steps={annealing.num_steps}',
            'img',
            f'rho={annealing.img.rho_max:.1e}-{annealing.img.rho_min:.1e}-{annealing.img.alpha:.1e}',
            'phi=direct' if direct else f'param_rho={annealing.param.rho:.1e}',
            f'phi-win={window[0]:.1e}-{window[1]:.1e}' if window is not None else None,
        ]))
        name_diffusion = '_'.join(filter(None, [
            'diffusion',
            f'schedule={diffusion.schedule}',
            f'timestep={diffusion.timestep}',
            f'sigma={diffusion.sigma_min:.1e}-{diffusion.sigma_final:.1e}',
            f'steps={diffusion.num_steps}',
        ]))
        name_lgvd = '_'.join(filter(None, [
            'lgvd',
            f'tau={lgvd.tau:.1e}',
            'img',
            (f'lr={lgvd.img.lr:.1e}-{lgvd.img.lr_min_ratio:.1e}_steps={lgvd.img.num_steps}'
             if lgvd.img.get('lgvd', False) else 'prox' + _prox_suffix(lgvd.img)),
            'param',
            f'lr={lgvd.param.lr:.1e}-{lgvd.param.lr_min_ratio:.1e}',
            f'steps={lgvd.param.num_steps}',
            f'clip={lgvd.param.clip:.1e}',
        ]))
        return '_'.join(filter(None, [name_annealing, name_diffusion, name_lgvd, _lens_conditional_suffix(config_sampler)]))
    elif config_sampler.name == 'gibbs_ddrm':
        diffusion, guidance, lgvd = config_sampler.diffusion_scheduler_config, config_sampler.guidance_config, config_sampler.lgvd_config
        name_diffusion = '_'.join(filter(None, [
            'diffusion',
            f'schedule={diffusion.schedule}',
            f'timestep={diffusion.timestep}',
            f'sigma={diffusion.sigma_min:.1e}-{diffusion.get("sigma_final") or diffusion.sigma_min:.1e}',
            f'steps={diffusion.num_steps}',
            f'solver={config_sampler.solver}',
        ]))
        name_guidance = '_'.join(filter(None, [
            'pigdm',
            f'tau={guidance.tau:.1e}',
            f'zeta={guidance.zeta:.1e}',
            f'rt-C={guidance.rt_C:.1e}',
        ]))
        name_lgvd = '_'.join(filter(None, [
            'ula',
            f'window={lgvd.sigma_window[0]:.1e}-{lgvd.sigma_window[1]:.1e}',
            f'lr={lgvd.lr:.1e}-{lgvd.lr_min_ratio:.1e}',
            f'steps={lgvd.num_steps}',
            f'clip={lgvd.clip:.1e}',
        ]))
        return '_'.join(filter(None, [name_diffusion, name_guidance, name_lgvd, _lens_conditional_suffix(config_sampler)]))
    elif config_sampler.name == 'daps':
        annealing, diffusion, lgvd = config_sampler.annealing_scheduler_config, config_sampler.diffusion_scheduler_config, config_sampler.lgvd_config
        if lgvd.get('lgvd', True):
            name_llh = ['lgvd', f'lr={lgvd.lr:.1e}', f'lr_min_ratio={lgvd.lr_min_ratio:.1e}',
                        f'tau={lgvd.tau:.1e}', f'steps={lgvd.num_steps}']
        else:
            name_llh = [f'proximal_tau={lgvd.tau:.1e}' + _prox_suffix(lgvd)]
        return '_'.join(filter(None, [
            'annealing',
            f'schedule={annealing.schedule}',
            f'timestep={annealing.timestep}',
            f'sigma={annealing.sigma_max:.1e}-{annealing.sigma_min:.1e}-{annealing.sigma_final:.1e}',
            f'steps={annealing.num_steps}',
            'diffusion',
            f'schedule={diffusion.schedule}',
            f'timestep={diffusion.timestep}',
            f'sigma={diffusion.sigma_min:.1e}-{diffusion.sigma_final:.1e}',
            f'steps={diffusion.num_steps}',
        ] + name_llh))
    elif config_sampler.name == 'flow':
        return '_'.join(filter(None, [
            f'schedule={config_sampler.interpolant_config.schedule}',
            f'coeff={config_sampler.interpolant_config.diffusion_coeff}',
            f'steps={config_sampler.interpolant_config.num_steps}',
            f'sde={config_sampler.sde}',
        ]))
    elif 'pnp-flow' in config_sampler.name:
        name_list = [
            f'schedule={config_sampler.interpolant_config.schedule}',
            f'steps={config_sampler.interpolant_config.num_steps}',
            f'alpha={config_sampler.alpha:.1e}'
        ]
        return '_'.join(filter(None, name_list))
    elif 'flowchef' in config_sampler.name:
        name_list = [
            f'schedule={config_sampler.interpolant_config.schedule}',
            f'steps={config_sampler.interpolant_config.num_steps}',
            f'step_size={config_sampler.step_size:.1e}',
        ]
        return '_'.join(filter(None, name_list))
    elif 'flowdps' in config_sampler.name:
        name_list = [
            f'schedule={config_sampler.interpolant_config.schedule}',
            f'steps={config_sampler.interpolant_config.num_steps}',
            f'step_size={config_sampler.step_size:.1e}',
            f'num_iters={config_sampler.num_iters}',
        ]
        return '_'.join(filter(None, name_list))
    elif config_sampler.name == 'blind-flowsgs':
        annealing, interpolant = config_sampler.annealing_scheduler_config, config_sampler.interpolant_config
        lgvd = config_sampler.lgvd_config
        # Deliberately terser than the prism / flowsgs branches: this sampler carries both
        # the nested img/param blocks and the interpolant + SDE flags, which overflows the
        # 255-byte limit on a single path component if spelled out the way they do.
        # The direct lens step has no rho_param; runs without `param_step` predate it and are split.
        direct = config_sampler.get('param_step', 'split') == 'direct'
        window = config_sampler.get('param_rho_window')
        name_annealing = '_'.join(filter(None, [
            f'anneal={annealing.num_steps}',
            f'rho-img={annealing.img.rho_max:.1e}-{annealing.img.rho_min:.1e}-{annealing.img.alpha:.1e}',
            'phi=direct' if direct else
            (f'rho-param={annealing.param.rho_max:.1e}-{annealing.param.rho_min:.1e}-{annealing.param.alpha:.1e}'
             if 'rho_max' in annealing.param else f'rho-param={annealing.param.rho:.1e}'),
            f'phi-win={window[0]:.1e}-{window[1]:.1e}' if window is not None else None,
        ]))
        # A one-step MFM prior integrates nothing, so the diffusion coefficient, step count,
        # shift and SDE flags no longer describe the run; tag the map in their place. With
        # `accelerate` the flow prior still runs at rho_min, so they stay and the map is added.
        map_prior = config_sampler.get('prior_step', 'flow') == 'mfm'
        accelerate = config_sampler.get('accelerate')
        name_interpolant = '_'.join(filter(None, [
            f'flow={interpolant.schedule}-{config_sampler.prior_step if map_prior else interpolant.diffusion_coeff}',
            None if map_prior else f's={interpolant.num_steps}',
            'shift' if interpolant.adaptive_shift and not map_prior else None,
            f"acc={accelerate}-{config_sampler.get('acc_steps', 1)}" if accelerate else None,
        ]))
        img_block = (f'img=lr{lgvd.img.lr:.1e}-{lgvd.img.lr_min_ratio:.1e}-s{lgvd.img.num_steps}'
                     if lgvd.img.get('lgvd', False) else 'img=prox' + _prox_suffix(lgvd.img))
        name_lgvd = '_'.join(filter(None, [
            f'lgvd-tau={lgvd.tau:.1e}',
            img_block,
            f'param=lr{lgvd.param.lr:.1e}-{lgvd.param.lr_min_ratio:.1e}-s{lgvd.param.num_steps}',
            # Preconditioned lens steps do not clip; tagged only off the default.
            ('fisher' + (f"-max{lgvd.param.max_step:.0e}" if lgvd.param.get('max_step') is not None else '')
             + (f"-every{lgvd.param.precond_every}" if lgvd.param.get('precond_every') else '')
             if lgvd.param.get('precond') == 'fisher' else f'clip={lgvd.param.clip:.1e}'),
        ]))
        name_list = [name_annealing, name_interpolant, name_lgvd]
        # Tagged only off the default, so existing result paths are unchanged.
        if config_sampler.get('lens_source', 'sample') != 'sample':
            name_list.append(f"lens={config_sampler.lens_source}")
        if not map_prior:
            name_list.append(f'sde={config_sampler.sde}')
            if config_sampler.correct_timestep:
                name_list.append('ct')
        return '_'.join(filter(None, name_list + [_lens_conditional_suffix(config_sampler)]))
    elif 'flowsgs' in config_sampler.name:
        annealing, interpolant, lgvd = config_sampler.annealing_scheduler_config, config_sampler.interpolant_config, config_sampler.lgvd_config
        name_annealing = '_'.join(filter(None, [
            'annealing',
            f'rho={annealing.rho_max:.1e}-{annealing.rho_min:.1e}-{annealing.alpha:.1e}',
            f'steps={annealing.num_steps}',
        ]))
        # A one-step MFM prior integrates nothing, so the diffusion coefficient and the
        # step count no longer describe the run; tag it 'mfm' in their place. With
        # `accelerate` the prior is a flow prior that a map only accelerates while rho anneals,
        # so every interpolant parameter still applies and the map is tagged alongside.
        map_prior = config_sampler.get('prior_step', 'flow') == 'mfm'
        accelerate = config_sampler.get('accelerate')
        name_interpolant = '_'.join(filter(None, [
            'interpolant',
            f'schedule={interpolant.schedule}',
            f'coeff={interpolant.diffusion_coeff}' if not map_prior else config_sampler.prior_step,
            (f'eta={interpolant.eta:.1e}' if not map_prior and interpolant.get('eta', 0) else None),
            None if map_prior else f'steps={interpolant.num_steps}',
            'adaptive-shift' if interpolant.adaptive_shift and not map_prior else None,
            f'accelerate={accelerate}' if accelerate else None,
            f"acc-steps={config_sampler.get('acc_steps', 1)}" if accelerate else None,
        ]))
        name_lgvd = '_'.join(filter(None, [
            'lgvd',
            f'lr={lgvd.lr:.1e}',
            f'lr_min_ratio={lgvd.lr_min_ratio:.1e}',
            f'tau={lgvd.tau:.1e}',
            f'steps={lgvd.num_steps}',
        ]))
        if lgvd.lgvd:
            name_llh = name_lgvd
        else:
            name_llh = f'proximal_tau={lgvd.tau:.1e}' + _prox_suffix(lgvd)
        name_list = [name_annealing, name_interpolant, name_llh]
        if not map_prior:
            name_list.append(f'sde={config_sampler.sde}')
            if config_sampler.correct_timestep:
                name_list.append('correct-timestep')
        return '_'.join(name_list)
    else:
        raise NotImplementedError(f'Unknown sampler name: {config_sampler.name}.')


def get_init(config_model: DictConfig) -> str:
    """Validated `optim_config.init` -- which pretrained model this flow map warm-starts from.

        `null` trains from scratch and `'flow'` starts from the plain velocity counterpart.
        The value lives with the model rather than with the run because it
        is part of the model's identity -- it appears in the directory name (`init=...`), so one
        architecture warm-started from different checkpoints never shares a save path.
    """
    init = config_model.optim_config.get('init')
    if init is None:
        return None
    architecture = config_model.model_config.architecture
    if architecture != 'mfm-ncsnpp':
        raise ValueError(
            f"init={init!r} is only for flow maps; '{architecture}' has no counterpart to start from."
        )
    if init != 'flow':
        raise ValueError(f"init must be null or 'flow', got {init!r}.")
    return init


def get_source_model_config(config_model: DictConfig, init: str, config_dir: str='configs/model') -> DictConfig:
    """Model config of the pretrained counterpart a flow map warm-starts from.

        A flow map shares its schedule and base architecture with its source and only adds
        modules on top, so the counterpart is the same config with one tag rewritten:
        `init='flow'` drops the `-mfm` (Meta Flow Map) tag, so `linear-mfm_ncsnpp_64` maps to
        `linear_ncsnpp_64`.

        Every parameter -- channels, resolution, optimizer -- is taken from that file, so the
        derived checkpoint path matches however the source was actually trained.
    """
    name = config_model.name
    if init == 'flow':
        if '-mfm' not in name:
            raise ValueError(
                f"Model '{name}' is not a flow-map config (expected a '-mfm' tag), "
                'so it has no velocity counterpart.'
            )
        source_name = name.replace('-mfm', '')
    else:
        raise ValueError(f"No warm-start source for init={init!r}.")
    path = Path(config_dir) / f'{source_name}.yaml'
    if not path.is_file():
        raise FileNotFoundError(f"Counterpart config '{path}' not found (derived from '{name}').")
    return OmegaConf.load(path)


def get_init_checkpoint(config: DictConfig, name_data: str, init: str, config_dir: str='configs/model') -> Path:
    """Path of the checkpoint of the model a flow map warm-starts from.

        `config.init_epochs` selects the epoch; null takes the newest checkpoint.

        The path is derived, not searched: the source's own `init` comes from its config file,
        so a velocity model, which has no `init` key, is found untagged.
    """
    source_config = get_source_model_config(config.model, init, config_dir)
    model_path = Path(config.model_save_path) / source_config.type / name_data / get_name_model(source_config)
    epochs = config.get('init_epochs')
    if epochs is not None:
        path = model_path / f'checkpoint_{epochs}epochs.pth'
        if not path.is_file():
            raise FileNotFoundError(
                f"No {epochs}-epoch checkpoint in '{model_path}'. Train '{source_config.name}' that "
                'far, or set init_epochs (null takes the newest checkpoint).'
            )
        return path
    checkpoints = list(model_path.glob('checkpoint_*epochs.pth'))
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoint in '{model_path}'. Train '{source_config.name}' first, "
            'or set model.optim_config.init=null.'
        )
    return max(checkpoints, key=lambda f: int(re.search(r'checkpoint_(\d+)epochs', f.name).group(1)))
