"""Compatibility shim forwarding to `hotkernels.lazy.fuse`."""
import sys
from hotkernels.lazy import fuse as _target
sys.modules[__name__] = _target
