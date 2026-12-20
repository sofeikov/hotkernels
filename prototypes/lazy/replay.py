"""Compatibility shim forwarding to `hotkernels.replay`."""
import sys
from hotkernels import replay as _target
sys.modules[__name__] = _target
