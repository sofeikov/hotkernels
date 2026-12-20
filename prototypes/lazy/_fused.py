"""Compatibility shim forwarding to `hotkernels._fused`."""
import sys
from hotkernels import _fused as _target

sys.modules[__name__] = _target
