"""Compatibility shim forwarding to `hotkernels.lazy.view`."""
import sys
from hotkernels.lazy import view as _target
sys.modules[__name__] = _target
