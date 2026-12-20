"""Compatibility shim forwarding to `hotkernels.lazy.replay_opt`."""
import sys
from hotkernels.lazy import replay_opt as _target
sys.modules[__name__] = _target
