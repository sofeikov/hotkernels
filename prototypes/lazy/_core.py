"""Compatibility shim forwarding to `hotkernels._core`."""
import sys
from hotkernels import _core as _target

sys.modules[__name__] = _target
