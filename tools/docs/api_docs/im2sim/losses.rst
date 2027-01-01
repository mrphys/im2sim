im2sim.losses
=============

.. automodule:: im2sim.losses

Every loss is called as ``loss(target, prediction)``. In a batch, each graph counts the same.

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Your model predicts
      - Loss
      - Page
    * - A mask or segmentation
      - ``DiceLoss``, ``IoULoss``, ``TverskyLoss``, ``FocalTverskyLoss``
      - :doc:`losses/segmentation`
    * - An image
      - ``SSIMLoss``, or any PyTorch loss
      - :doc:`losses/reconstruction`
    * - A field on a graph, same nodes as the target
      - any PyTorch loss, on the attribute
      -
    * - A field on a graph, other nodes than the target
      - ``KnnFeatureLoss``
      - :doc:`losses/points_and_fields`
    * - Node positions
      - ``ChamferLoss``
      - :doc:`losses/points_and_fields`
    * - A deformed mesh
      - ``ChamferLoss`` and mesh quality losses
      - :doc:`losses/mesh_quality`

All of them are imported from the same place:

.. code-block:: python

    from im2sim.losses import ChamferLoss, DiceLoss


.. toctree::
    :hidden:

    losses/segmentation
    losses/reconstruction
    losses/points_and_fields
    losses/mesh_quality
