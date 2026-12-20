"""Compatibility shim forwarding to `hotkernels.lazy.report`."""
import sys
from hotkernels.lazy import report as _target
sys.modules[__name__] = _target
