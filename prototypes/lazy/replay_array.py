"""Compatibility shim forwarding to `hotkernels.lazy.replay_array`."""
import sys
from hotkernels.lazy import replay_array as _target
sys.modules[__name__] = _target
