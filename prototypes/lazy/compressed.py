"""Compatibility shim forwarding to `hotkernels.lazy.compressed`."""
import sys
from hotkernels.lazy import compressed as _target
sys.modules[__name__] = _target
