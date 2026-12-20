"""Compatibility shim forwarding to `hotkernels.lazy.array`."""
import sys
from hotkernels.lazy import array as _target
sys.modules[__name__] = _target
