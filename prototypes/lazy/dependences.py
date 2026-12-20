"""Compatibility shim forwarding to `hotkernels.lazy.dependences`."""
import sys
from hotkernels.lazy import dependences as _target
sys.modules[__name__] = _target
