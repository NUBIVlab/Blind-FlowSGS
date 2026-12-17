from collections import OrderedDict

import torch
import torch.distributed as dist


def get_total_params(model: torch.nn.Module) -> int:
    """Calculate the total number of parameters in a model.
	
	Args:
		model (Module): PyTorch module.

	Returns:
		int: Total number of parameters in the model.
	"""
    return sum([param.nelement() if param.requires_grad else 0 for param in model.parameters()])


def get_global_average(local_value: torch.Tensor, world_size: int) -> torch.Tensor:
    """Computes the average value across all processes (GPUs).

    Args:
        local_value (`torch.Tensor`): Local value to be averaged.
        world_size (`int`): Number of processes (GPUs).

    Returns:
        `float`: Global average value.
    """
    # 1. Clone the loss and detach it from the graph so we don't affect gradients
    #    It must be a Tensor on the correct device.
    reduced_value = local_value.detach().clone()
    
    # 2. Sum the losses across all processes
    dist.all_reduce(reduced_value, op=dist.ReduceOp.SUM)
    
    # 3. Average the sum by dividing by the number of GPUs
    global_average_value = reduced_value / world_size
    
    return global_average_value.item()


def gather_tensors(local_tensor: torch.Tensor, dim: int=0) -> list[torch.Tensor]:
    """Collects a tensor from every GPU and stacks them.
    
    Args:
        local_tensor (`torch.Tensor`): Tensor on current GPU.
        dim (int, optional): Dimension to concatenate the tensors along. Defaults to `0`.
        
    Returns:
        `list[torch.Tensor]`: List of tensors from all GPUs.
    """
    # 1. Prepare a list to hold the results
    # We must allocate tensors of the same size on the destination device
    world_size = dist.get_world_size()
    gathered_list = [torch.zeros_like(local_tensor) for _ in range(world_size)]
    
    # 2. Collect (This blocks until all processes arrive)
    dist.all_gather(gathered_list, local_tensor)
    
    # 3. (Optional) Stack them into one big tensor
    # If local_tensor was (32, 10), output is now (World_Size * 32, 10)
    return torch.cat(gathered_list, dim=dim)


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        if param.requires_grad:
            ema_name = name.replace('module.', '')
            ema_params[ema_name].mul_(decay).add_(param.data, alpha=1 - decay)


def unwrap_model(model):
    """
    Unwrap a model from any distributed or compiled wrappers. 
    """
    if isinstance(model, torch._dynamo.eval_frame.OptimizedModule):
        model = model._orig_mod
    if isinstance(model, (torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel)):
        model = model.module
    return model


def warm_start_from_flow(model, state_dict):
    """Initialize a flow map from a pretrained counterpart checkpoint.

        The source is a velocity model (`init='flow'`).

        This is the only place a non-strict load is allowed. A flow map adds modules its source
        checkpoint cannot contain, so those keys -- and only those -- may be missing. Every
        other mismatch is raised: a bare `strict=False` would just as happily accept a wrong
        or renamed checkpoint, load nothing, and leave the network randomly initialized with
        no error to notice. Ordinary resumes stay strict.

        Args:
            - model (torch.nn.Module): must declare `FLOW_INIT_MODULES`, i.e. be an MFM.
            - state_dict (dict): weights of the pretrained source model.
        Returns:
            - missing (list[str]): the MFM-only keys left at their initial values.
    """
    allowed = getattr(type(model), 'FLOW_INIT_MODULES', None)
    if allowed is None:
        raise TypeError(
            f'{type(model).__name__} does not declare FLOW_INIT_MODULES. Warm-starting with a '
            'relaxed load is only supported when training an MFM from an existing flow model; '
            'every other checkpoint must load strictly.'
        )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f'Source checkpoint has keys the flow map does not: {sorted(unexpected)[:8]}')
    unaccounted = [k for k in missing if k.split('.')[0] not in allowed]
    if unaccounted:
        raise RuntimeError(
            f'Source checkpoint is missing keys that are not flow-map additions: {sorted(unaccounted)[:8]}. '
            'This is not a valid warm-start source for this architecture.'
        )
    return sorted(missing)
