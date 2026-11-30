"""`dlfs_convnet`, adapted: the ReLU's mask and the gradient it masks laid out in C order, as hotkernels takes them.

Copied from `Relu` of prototypes/lazy/programs/vendor/dlfs/common/layers.py (*Deep Learning from Scratch*), with
`_run_convnet` of prototypes/lazy/programs/codebases.py. The network is the book's `SimpleConvNet` under its
`Trainer`, as in the original; its two ReLU layers are this module's copy, put in the network's table of layers
where the book's stood, which is the change a reader of the book would make in `layers.py`.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy
import numpy as np

from prototypes.lazy.programs.codebases import (CONVNET_CLASSES, CONVNET_IMAGE, CONVNET_RATE, SEED, _dlfs)
from prototypes.lazy.programs.corpus import numpy_of

PROGRAM = "dlfs_convnet"

CHANGES = (
    "`Relu.forward` takes its mask from its copy of the input, `out <= 0`, where the original takes it from the "
    "input, `x <= 0`: the same values. The convolution hands the ReLU an array left transposed by "
    "`transpose(0, 3, 1, 2)`, so the original's mask is laid out as that array and `out[self.mask] = 0` is NumPy's "
    "call on a mask of another order than `out`; taken from the copy, which `x.copy()` makes in C order, the mask "
    "lies as `out` does, and hotkernels' kernel for `x[mask] = 0` serves the write.",
    "`Relu.backward` makes the gradient it is handed contiguous, `np.ascontiguousarray(dout)`, before "
    "`dout[self.mask] = 0`: the same values. The gradient of the convolution's ReLU comes from `col2im` as a slice "
    "of a larger array, which hotkernels' kernel does not take, so the original's write is NumPy's; a copy and the "
    "kernel cost less than NumPy's write through the mask.",
)

# The layers of `SimpleConvNet` that are ReLUs, by their names in its table of layers.
RELU_LAYERS = ("Relu1", "Relu2")


class Relu:
    """The book's ReLU layer: zero where the input is not positive, and no gradient there."""

    def __init__(self):
        """Start with no mask; `forward` sets it."""
        self.mask = None

    def forward(self, x):
        """Apply the ReLU.

        Args:
            x: The layer's input.

        Returns:
            A copy of the input with every element that is not positive set to zero.
        """
        out = x.copy()
        self.mask = (out <= 0)  # adapted: of the copy, which lies in C order, and after it; was `x <= 0` before it
        out[self.mask] = 0

        return out

    def backward(self, dout):
        """Pass the gradient back where the input was positive.

        Args:
            dout: The gradient of the layer's output; written into, as the book's is.

        Returns:
            The gradient of the layer's input.
        """
        dout = np.ascontiguousarray(dout)  # adapted: in C order, as the mask lies, for hotkernels' `x[mask] = 0`
        dout[self.mask] = 0
        dx = dout

        return dx


def run(np: Any, inputs: tuple) -> Any:
    """Train the book's convolutional network for one epoch with its trainer and Adam, as `_run_convnet` does.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What `codebases._convnet_data` returned: (training images, their labels, held-out images, their
            labels, images in a batch).

    Returns:
        The network's parameters in the order of their names, and the loss after each step.
    """
    images, labels, held_images, held_labels, batch = inputs
    modules = _dlfs()
    numpy.random.seed(SEED)
    with numpy_of(np, *modules, sys.modules[__name__]):
        network = modules[-1].SimpleConvNet(input_dim=CONVNET_IMAGE, output_size=CONVNET_CLASSES)
        for name in RELU_LAYERS:
            network.layers[name] = Relu()  # adapted: this module's ReLU in place of the book's
        trainer = sys.modules["common.trainer"].Trainer(
            network, np.asarray(images), np.asarray(labels), np.asarray(held_images), np.asarray(held_labels),
            epochs=1, mini_batch_size=batch, optimizer="Adam", optimizer_param={"lr": CONVNET_RATE},
            evaluate_sample_num_per_epoch=batch, verbose=False)
        trainer.train()
    return [network.params[name] for name in sorted(network.params)], trainer.train_loss_list
