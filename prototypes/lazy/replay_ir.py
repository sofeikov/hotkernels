"""Compatibility shim forwarding to `hotkernels.lazy.replay_ir`."""
import sys
from hotkernels.lazy import replay_ir as _target
sys.modules[__name__] = _target
