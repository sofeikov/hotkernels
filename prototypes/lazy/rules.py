"""Compatibility shim forwarding to `hotkernels.lazy.rules`."""
import sys
from hotkernels.lazy import rules as _target
sys.modules[__name__] = _target
