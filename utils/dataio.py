import json
import logging
from pathlib import Path

import torch

from utils.name import *


def save_log(results_path:str, log:dict) -> None:
    """Save log dictionary to `.json` file.

    Args:
        results_path (str): Path to results directory.
        log (dict): Log dictionary.
    """
    logger = logging.getLogger('DataIO')
    log_file = Path(results_path) / 'log.json'
    with open(log_file, 'w') as f:
        json.dump(log, f)
    logger.debug(' Successfully saved log to "%s".', log_file)
    
    
def load_log(log_file:str) -> dict:
    """Load log dictionary from `.json` file.

    Args:
        log_file (str): Path to log file.

    Returns:
        dict: Log dictionary.
    """
    logger = logging.getLogger('DataIO')
    with open(log_file, 'r') as f:
        log = json.load(f)
    logger.debug(' Successfully loaded log file from "%s".', log_file)
    return log

    
def load_results_ps(config: DictConfig, data_idx: int) -> tuple:
    name_data, name_operator, name_sampler = get_name_data(config.inverse_problem.dataset), get_name_operator(config.inverse_problem.operator), get_name_sampler(config.sampler)
    result_path = Path(config.result_path) / config.inverse_problem.name / name_data / name_operator / config.sampler.name / name_sampler
    result_path = result_path / f'{data_idx}'
    results = torch.load(result_path / f'results_{config.num_samples}samples.pth', weights_only=False)
    log = load_log(result_path / 'log.json')
    return results, log
