Image reconstruction
====================

.. currentmodule:: im2sim.losses

.. autosummary::
    :toctree: .
    :template: losses/class.rst
    :nosignatures:

    SSIMLoss

Guide
=====

``SSIMLoss`` returns ``1 - SSIM``. SSIM compares local means, variances and covariances under a
Gaussian window, so it rewards preserved structure rather than exact intensities.

.. code-block:: python

    from im2sim.losses import SSIMLoss

    loss_fn = SSIMLoss(max_val=1.0, rank=3)
    loss = loss_fn(target, prediction)  # [B, C, D, H, W]

* ``max_val`` must match the range of the data: ``1.0`` for images in ``[0, 1]``.
* ``filter_size`` and ``filter_sigma`` set the spatial scale of the comparison.
* ``rank=2`` on a 3D tensor computes 2D SSIM slice by slice.
* SSIM tolerates small intensity offsets. Add an L1 term when absolute intensities matter.

