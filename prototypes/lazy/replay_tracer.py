"""Compatibility shim forwarding to `hotkernels.lazy.replay_tracer`."""
import sys
from hotkernels.lazy import replay_tracer as _target
sys.modules[__name__] = _target
