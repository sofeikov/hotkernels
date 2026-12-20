"""Compatibility shim forwarding to `hotkernels._replay`."""
import sys
from hotkernels import _replay as _target

sys.modules[__name__] = _target
