from .base import BaseInterpolant
from .gvp import GVPInterpolant
from .linear import LinearInterpolant
from .sbdm_vp import SBDMVPInterpolant

INTERPOLANTS = {
    'linear':   LinearInterpolant,
    'gvp':      GVPInterpolant,
    'sbdm-vp':  SBDMVPInterpolant,
}

def get_interpolant(schedule: str, **kwargs) -> BaseInterpolant:
    if schedule not in INTERPOLANTS:
        raise ValueError(f"Unknown interpolant '{schedule}'. Choose from {list(INTERPOLANTS)}")
    return INTERPOLANTS[schedule](schedule=schedule, **kwargs)
