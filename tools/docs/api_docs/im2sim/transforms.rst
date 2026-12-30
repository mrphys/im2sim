im2sim.transforms
=================

.. automodule:: im2sim.transforms

Classes
-------

.. autosummary::
    :toctree: transforms
    :template: transforms/class.rst
    :nosignatures:

    FitNormOp
    FitPCAOp
    FitRangeNormOp
    FitZScoreOp
    NormOp
    PowerScaleOp
    RandomAffineOp
    RandomBiasFieldOp
    RandomBlurOp
    RandomContrastOp
    RandomCoordNoiseOp
    RandomCropOp
    RandomElasticOp
    RandomFlipOp
    RandomGammaOp
    RandomLowResolutionOp
    RandomNoiseOp
    RangeNormOp
    ZScoreOp

Functions
---------

.. autosummary::
    :toctree: transforms
    :template: transforms/function.rst
    :nosignatures:

    FitNorm
    FitPCA
    FitRangeNorm
    FitZScore
    Norm
    PowerScaling
    RandomAffine
    RandomBiasField
    RandomBlur
    RandomContrast
    RandomCoordNoise
    RandomCrop
    RandomElastic
    RandomFlip
    RandomGamma
    RandomLowResolution
    RandomNoise
    RangeNorm
    ZScore
    explained_variance
    transform_from_fn

Guide
=====

``transforms`` provides ready-made normalisation and scaling transforms for the pipelines described
in :doc:`data`. Each function in this module builds a :class:`~im2sim.data.Transform` around an
operation from :mod:`im2sim.transforms`, so they all share the same arguments for choosing what
to change.

Choosing what a transform changes
---------------------------------

.. figure:: transforms/diagrams/transform_targeting.svg
   :alt: keys selects the "graph" entry of the sample, attr selects graph.x, and channels selects
         columns 0 to 2. With per_channel=False one operation covers all three columns; with
         per_channel=True each column gets its own operation and statistics.

.. code-block:: python

    from im2sim.transforms import FitZScore

    transform = FitZScore(
        keys=["graph"],      # entry of the sample dict
        attr="x",            # attribute of the graph
        channels=[0, 1, 2],  # columns of graph.x; channel 3 is left alone
        per_channel=True,    # separate mean and std for each of the three
    )

``channel_dim`` (default ``-1``) says which axis holds the channels. That suits graph features
``[N, C]``. For channel-first images, count from the end: ``-4`` for ``[C, D, H, W]`` or ``-3``
for ``[C, H, W]``. A positive index such as ``0`` fails when the transform is fitted, because
fitting sees the batched ``[1, C, D, H, W]`` tensor.

Use ``per_channel=True`` when channels hold different quantities, such as pressure and velocity,
so that each gets its own statistics. With ``per_channel=False``, the selected channels are
treated as one pool of values.

Available transforms
--------------------

.. list-table::
    :header-rows: 1
    :widths: 22 38 20 20

    * - Transform
      - Result
      - Statistics from
      - Invertible
    * - ``Norm``
      - values in ``[0, 1]``
      - each sample
      - no
    * - ``RangeNorm(low, high)``
      - values in ``[low, high]``
      - each sample
      - no
    * - ``ZScore``
      - mean 0, std 1
      - each sample
      - no
    * - ``FitNorm``
      - ``[0, 1]`` over the training set
      - training set
      - yes
    * - ``FitRangeNorm(low, high)``
      - ``[low, high]`` over the training set
      - training set
      - yes
    * - ``FitZScore``
      - mean 0, std 1 over the training set
      - training set
      - yes
    * - ``PowerScaling(exp)``
      - ``sign(x) · |x|^exp``, which compresses a wide range
      - none
      - yes
    * - ``Random...``
      - a random change of the sample, see :ref:`random-changes`
      - none
      - no

Per-sample or fitted?
~~~~~~~~~~~~~~~~~~~~~

The main decision is where the statistics come from. Per-sample transforms (``Norm``,
``RangeNorm``, ``ZScore``) rescale every sample on its own, so differences in magnitude
**between** samples disappear. Fitted transforms (``Fit*``) learn one set of statistics from the
training set and apply it to every sample, so those differences survive.

.. figure:: transforms/diagrams/sample_vs_dataset.svg
   :alt: Two samples with maxima 20 and 100. After Norm both span 0 to 1. After FitNorm fitted
         with maximum 100 they span 0 to 0.2 and 0 to 1.

For physical fields such as CFD pressure, where the absolute level matters, use a fitted
transform. Per-sample transforms suit inputs whose absolute scale is arbitrary, such as MR image
intensities. Per-sample transforms are also not invertible, because the statistics they used are
not kept.

Fitted transforms must be fitted before use, through ``Pipeline.fit`` on the training set (see
:doc:`data`). Using one before fitting raises a ``RuntimeError``.

Ordering
~~~~~~~~

Transforms run in the order they are listed, and ``Pipeline.inverse`` undoes them in reverse. To
reduce skew before standardising, put ``PowerScaling`` first. ``FitZScore`` is then fitted on the
already-scaled values:

.. code-block:: python

    from im2sim.data import Pipeline
    from im2sim.transforms import FitZScore, PowerScaling

    pipeline = Pipeline([
        PowerScaling(exp=0.5, keys=["graph"], attr="pressure"),
        FitZScore(keys=["graph"], attr="pressure"),
    ])
    pipeline.fit(train_dataset)

    sample = pipeline(sample)                # sqrt-scale, then z-score
    original = pipeline.inverse(sample)      # undo z-score, then undo sqrt-scale

``PowerScaling`` adds a small ``eps`` to ``|x|``, so the round trip is close to, but not exactly,
the original values.

.. _random-changes:

Random changes for training
---------------------------

These transforms show the network a different version of each sample every time (augmentation). Use them for the training
set only:

.. code-block:: python

    from im2sim.data import Dataset, Pipeline
    from im2sim.transforms import RandomAffine, RandomGamma, RandomNoise

    augment = Pipeline([
        RandomAffine(["image", "mask"], mask_keys=["mask"], rotation=15, p=0.7),
        RandomGamma(keys=["image"]),
        RandomNoise(keys=["image"], std=0.2),
    ])

    train_dataset = Dataset(load, train_cases, transforms=[augment, pipeline])
    val_dataset = Dataset(load, val_cases, transforms=pipeline)  # no random changes

.. figure:: transforms/diagrams/augmentations.png
   :alt: One slice of a synthetic vessel after each of the random transforms. The outline of the mesh follows the vessel in
         the images that are rotated, deformed, flipped and cropped.

   One slice of a synthetic vessel after each transform. The red line is the surface of its mesh.

.. list-table::
    :header-rows: 1

    * - Transform
      - Changes
      - Images
      - Masks
      - Graphs
    * - ``RandomAffine``
      - rotation, translation and scale
      - yes
      - yes
      - yes
    * - ``RandomElastic``
      - smooth deformation
      - yes
      - yes
      - yes
    * - ``RandomFlip``
      - mirror image
      - yes
      - yes
      - yes
    * - ``RandomCrop``
      - a part of the image
      - yes
      - yes
      - yes
    * - ``RandomNoise``
      - Gaussian noise
      - yes
      -
      -
    * - ``RandomContrast``
      - contrast and brightness
      - yes
      -
      -
    * - ``RandomGamma``
      - brightness of the middle values
      - yes
      -
      -
    * - ``RandomBiasField``
      - brightness that varies slowly over the image
      - yes
      -
      -
    * - ``RandomBlur``
      - sharpness
      - yes
      -
      -
    * - ``RandomLowResolution``
      - resolution, with the same number of voxels
      - yes
      -
      -
    * - ``RandomCoordNoise``
      - position of each node
      -
      -
      - yes

The settings are the **largest** change. Each sample gets a random strength up to that, and ``p`` is the probability that it
is changed at all. For ``RandomFlip``, ``p`` is the probability for each axis.

Strong random changes make training slower. Leave some samples unchanged, for example with ``p=0.7`` in ``RandomAffine``, so that
the network stays good at them.

``RandomAffine`` and ``RandomElastic`` take up to a second for a 3D image with 128 voxels per axis. If your GPU has to wait, set
``num_workers`` in the ``DataLoader``.

Images, masks and meshes together
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first four transforms change all their ``keys`` in the same way, so give everything that belongs together to the **same**
transform. List masks in ``mask_keys`` as well, so that their labels are not mixed. Images have the shape
``(channel, *spatial)``. Node positions are in ``coords`` or ``pos``, in the units of ``voxel_size``, and voxel ``i`` is
centred at ``i * voxel_size``, as in the hybrid models.

.. code-block:: python

    RandomAffine(
        keys=["image", "mask", "graph"],
        mask_keys=["mask"],
        vectors={"y": [0, 1, 2]},  # columns of y with a velocity, which turns too
        rotation=15,
        voxel_size=1.25,
    )

Some things to know when you change a mesh:

- **Simulation results.** They stay true after a rotation, translation or flip, if ``vectors`` names those with a direction and
  no direction is special, such as that of gravity. They do **not** stay true after a change of scale or an elastic deformation.
  ``RandomElastic`` therefore has no ``vectors``.
- **One scale for all components of a vector.** Rotate vectors before you normalise them, or use one scale for the three
  components. ``FitZScore(..., per_channel=True)`` gives each its own.
- **Features made from the positions**, such as scaled coordinates in ``graph.x``, do not change. Compute them in a transform
  after the random ones.
- **Template meshes** that a network deforms stay where they are. Leave them out of ``keys``, and move only the image and the
  target.
- **Flipped meshes** no longer correspond to a template node by node.

Brightness and sharpness
~~~~~~~~~~~~~~~~~~~~~~~~

``ZScore`` and ``Norm`` undo a change of contrast or brightness, so put ``RandomContrast`` **after** them. The other
transforms still have an effect if they come before.

One-off transforms
------------------

``transform_from_fn`` wraps any function as a transform with the same ``keys`` / ``attr`` /
``channels`` arguments:

.. code-block:: python

    from im2sim.transforms import transform_from_fn

    to_mm = transform_from_fn(fn=lambda x: x * 1000, keys=["graph"], attr="coords")

Such transforms cannot be inverted or fitted, and a pipeline that contains one cannot be reloaded
with ``load_pipeline``. For anything reusable, write an ``Operation`` subclass and register it with
``@register_op``, as shown in :doc:`data`.

