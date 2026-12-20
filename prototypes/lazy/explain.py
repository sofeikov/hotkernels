"""Compatibility shim forwarding to `hotkernels.lazy.explain`."""
import sys
from hotkernels.lazy import explain as _target
sys.modules[__name__] = _target
