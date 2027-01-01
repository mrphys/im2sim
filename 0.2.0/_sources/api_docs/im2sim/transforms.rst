im2sim.transforms
=================

.. automodule:: im2sim.transforms

Each function here builds a :class:`~im2sim.data.Transform` for the pipelines described in :doc:`data`. There are two kinds:

.. list-table::
    :header-rows: 1
    :widths: 20 40 40

    * -
      - Transforms
      - Augmentations
    * - What they do
      - prepare the data, for example scale it
      - change each sample at random, for example rotate it
    * - Use them for
      - training, validation and testing
      - training only
    * - Names
      - ``ZScore``, ``Norm``, ``FitZScore``, ``PowerScaling``, ...
      - ``RandomAffine``, ``RandomFlip``, ``RandomNoise``, ...
    * - Page
      - :doc:`transforms/general`
      - :doc:`transforms/augmentations`

All of them are imported from the same place:

.. code-block:: python

    from im2sim.transforms import RandomAffine, ZScore


.. toctree::
    :hidden:

    transforms/general
    transforms/augmentations
