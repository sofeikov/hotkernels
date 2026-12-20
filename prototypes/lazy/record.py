"""Compatibility shim forwarding to `hotkernels.lazy.record`."""
import sys
from hotkernels.lazy import record as _target
sys.modules[__name__] = _target
