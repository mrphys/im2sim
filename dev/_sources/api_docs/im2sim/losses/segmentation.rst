Segmentation
============

.. currentmodule:: im2sim.losses

.. autosummary::
    :toctree: .
    :template: losses/class.rst
    :nosignatures:

    ConfusionLoss
    DiceLoss
    FocalTverskyLoss
    IoULoss
    TverskyLoss

.. autosummary::
    :toctree: .
    :template: losses/function.rst
    :nosignatures:

    dice_score

Guide
=====

Every loss is called as ``loss(target, prediction)``.

The confusion losses build a soft confusion matrix from probabilities, per batch element and
channel, and turn it into an overlap score. They optimise overlap rather than per-voxel accuracy,
so a small foreground counts as much as a large background.

.. code-block:: python

    from im2sim.losses import DiceLoss, TverskyLoss

    loss_fn = DiceLoss(average="macro")
    loss = loss_fn(target, prediction)  # both [B, C, *spatial], prediction as probabilities

* Inputs are channel-first, ``[B, C, *spatial]``, with one channel per class, and the target and
  prediction must have the same shape. Predictions must be probabilities, for example after
  ``sigmoid`` or ``softmax``, not class labels.
* ``average`` sets how classes are combined. ``"macro"`` gives each class equal weight.
  ``"micro"`` pools all voxels, so large classes dominate. ``"weighted"`` uses ``class_weights``
  if they are given, and otherwise weights each class by its share of the target voxels.
* ``DiceLoss`` and ``IoULoss`` weight false positives and false negatives equally. The Tversky
  losses let you weight them differently, and ``FocalTverskyLoss`` also emphasises hard examples.

To **measure** a segmentation, use ``dice_score``. It first turns the probabilities into a mask, so it describes the
segmentation that you would use. It returns a number, and cannot be used for training:

.. code-block:: python

    from im2sim.losses import dice_score

    score = dice_score(target, prediction)  # 1 is perfect, 0 is no overlap

