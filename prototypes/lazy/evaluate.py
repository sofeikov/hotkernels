"""Compatibility shim forwarding to `hotkernels.lazy.evaluate`."""
import sys
from hotkernels.lazy import evaluate as _target
sys.modules[__name__] = _target
