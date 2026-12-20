"""Compatibility shim forwarding to `hotkernels.lazy.sizes`."""
import sys
from hotkernels.lazy import sizes as _target
sys.modules[__name__] = _target
