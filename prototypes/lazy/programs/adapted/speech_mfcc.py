"""`speech_mfcc`, adapted: the sound cut into frames by a view of it, not by a table of positions.

Copied from `_run_speech` in prototypes/lazy/programs/codebases.py, and `framesig` from
python_speech_features/sigproc.py (python_speech_features 0.6), which the run puts in the library's place.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from prototypes.lazy.programs.codebases import SPEECH_RATE, _named

PROGRAM = "speech_mfcc"

CHANGES = (
    "`framesig` takes the frames as a view of the padded sound, "
    "`sliding_window_view(padsignal, frame_len)[::frame_step]`, where the original builds a table of the positions "
    "of every sample of every frame (two int64 tiles of 4.8 million elements, added through a transposed view and "
    "converted to int32) and gathers the samples through it: the multiplication by the window that follows makes "
    "the same frames, as a new array, from the view, and the table, its four passes and the gather are not made.",
)


def framesig(sig: Any, frame_len: float, frame_step: float,
             winfunc: Callable[[int], Any] = lambda x: _numpy().ones((x,))) -> Any:
    """Frame a signal into overlapping frames: `sigproc.framesig`, with the frames taken as a view.

    Args:
        sig: The audio signal to frame.
        frame_len: Length of each frame, in samples.
        frame_step: Samples after the start of the previous frame that the next frame begins.
        winfunc: The analysis window to apply to each frame, given its length.

    Returns:
        An array of frames, the number of frames by `frame_len`.
    """
    from python_speech_features.sigproc import round_half_up
    numpy = _numpy()
    slen = len(sig)
    frame_len = int(round_half_up(frame_len))
    frame_step = int(round_half_up(frame_step))
    if slen <= frame_len:
        numframes = 1
    else:
        numframes = 1 + int(math.ceil((1.0*slen - frame_len)/frame_step))

    padlen = int((numframes-1)*frame_step + frame_len)

    zeros = numpy.zeros((padlen - slen,))
    padsignal = numpy.concatenate((sig,zeros))

    # adapted: a view of every frame_step-th window, in place of a table of positions and a gather through it
    frames = numpy.lib.stride_tricks.sliding_window_view(padsignal, frame_len)[::frame_step]
    win = numpy.tile(winfunc(frame_len),(numframes,1))
    return frames*win


def _numpy() -> Any:
    """Return what `sigproc` holds as `numpy` now: the `numpy` module or the lazy stand-in."""
    from python_speech_features import sigproc
    return sigproc.numpy


@contextmanager
def _framesig_adapted() -> Iterator[None]:
    """Put `framesig` above in `sigproc`'s place, where `fbank` calls it, for the length of a block."""
    from python_speech_features import sigproc
    before, sigproc.framesig = sigproc.framesig, framesig
    try:
        yield
    finally:
        sigproc.framesig = before


def run(np: Any, inputs: tuple) -> Any:
    """Compute mel-frequency cepstral coefficients with python_speech_features, which calls NumPy `numpy`.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What `codebases._speech_data` returned: (the samples as int16,).

    Returns:
        The coefficients, as the original's run returns them.
    """
    from python_speech_features import base, sigproc
    (sound,) = inputs
    with _named(np, "numpy", base, sigproc), _framesig_adapted():  # adapted: the copy of `framesig` above
        return base.mfcc(np.asarray(sound), SPEECH_RATE)
