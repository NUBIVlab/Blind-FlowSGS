import re
from collections.abc import Sequence
from typing import List

from torch.utils.data import Dataset


class BaseDataset(Dataset):
    def __init__(self, name_data: str, name_operator: str, id_list: List[int]=None, **kwargs):
        self.name_data = name_data
        self.name_operator = name_operator
        
        if id_list is None:
            self.idx_map = lambda x: x
            self.id_list = list[int](range(100))
        else:
            id_list = self.parse_int_list(id_list)
            self.idx_map = lambda x: id_list[x]
            self.id_list = id_list

    def __len__(self):
        return len(self.id_list)

    def __getitem__(self, idx):
        pass
    
    @staticmethod
    def parse_int_list(s):
        if isinstance(s, int): return [s]
        # Hydra passes an OmegaConf ListConfig rather than a list, and that is not caught by an
        # isinstance(s, list) check -- it then reaches s.split below and raises there instead.
        if isinstance(s, Sequence) and not isinstance(s, str): return [int(i) for i in s]
        ranges = []
        range_re = re.compile(r'^(\d+)-(\d+)$')
        for p in s.split(','):
            m = range_re.match(p)
            if m:
                ranges.extend(range(int(m.group(1)), int(m.group(2))+1))
            else:
                ranges.append(int(p))
        return ranges
