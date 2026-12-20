"""Compatibility shim forwarding to `hotkernels.lazy.namespace`."""
import sys
from hotkernels.lazy import namespace as _target
sys.modules[__name__] = _target
