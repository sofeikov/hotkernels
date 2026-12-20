"""Compatibility shim forwarding to `hotkernels.lazy.loop_transforms`."""
import sys
from hotkernels.lazy import loop_transforms as _target
sys.modules[__name__] = _target
