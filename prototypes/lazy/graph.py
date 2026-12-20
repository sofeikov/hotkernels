"""Compatibility shim forwarding to `hotkernels.lazy.graph`."""
import sys
from hotkernels.lazy import graph as _target
sys.modules[__name__] = _target
