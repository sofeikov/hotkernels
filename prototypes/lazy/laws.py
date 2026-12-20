"""Compatibility shim forwarding to `hotkernels.lazy.laws`."""
import sys
from hotkernels.lazy import laws as _target
sys.modules[__name__] = _target
