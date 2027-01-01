Transforms
==========

.. currentmodule:: im2sim.transforms

.. autosummary::
    :toctree: .
    :template: transforms/function.rst
    :nosignatures:

    FitNorm
    FitPCA
    FitRangeNorm
    FitZScore
    Norm
    PowerScaling
    RangeNorm
    ZScore
    explained_variance
    transform_from_fn

Guide
=====

These transforms prepare the data for a network, mostly by scaling it. Use the same ones for training, validation and testing. For
random changes in training, see :doc:`augmentations`.

Choosing what a transform changes
---------------------------------

Three arguments say where a transform is applied:

.. figure:: diagrams/transform_targeting.svg
   :alt: A sample with an image and a graph, where the graph is red. Then the attributes of the graph, where x is red. Then the
         table of x, where the first three of four columns are red.

   The transform changes what is red. Everything else stays as it is.

* ``keys``: which entries of the sample. Here the graph, and not the image.
* ``attr``: which attribute of the graph. Leave it out for images.
* ``channels``: which columns of the attribute. Leave it out for all of them.

.. code-block:: python

    from im2sim.transforms import FitZScore

    transform = FitZScore(
        keys=["graph"],      # entry of the sample dict
        attr="x",            # attribute of the graph
        channels=[0, 1, 2],  # columns of graph.x; channel 3 is left alone
        per_channel=True,    # separate mean and std for each of the three
    )

**One scale or several?** With ``per_channel=True``, each channel gets its own mean and standard deviation. Use this if the
channels are different quantities, such as pressure and velocity. With ``per_channel=False``, the chosen channels share one.

**Channels of an image.** In a graph, the channels are the last dimension, which is the default. In an image they come
first, so set ``channel_dim=-4`` for 3D images ``[C, D, H, W]``, or ``-3`` for 2D images ``[C, H, W]``. Always count from the
end: ``0`` fails when the transform is fitted.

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
    * - ``FitPCA(n_components)``
      - the channels, reduced to their principal components
      - training set
      - yes

Per-sample or fitted?
~~~~~~~~~~~~~~~~~~~~~

Both kinds scale the values. They differ in what they do to the difference **between** samples:

.. figure:: diagrams/sample_vs_dataset.svg
   :alt: Two bars, a low and a high one. After Norm both have the same height. After FitNorm one is still lower than the other.

   The highest value in two samples (blue and orange), before and after scaling.

* ``Norm``, ``RangeNorm`` and ``ZScore`` scale every sample **on its own**, so the difference is lost. Use them if the scale has no
  meaning, as in MR images. They cannot be undone.
* ``FitNorm``, ``FitRangeNorm`` and ``FitZScore`` scale **all samples in the same way**, with numbers from the training set, so the
  difference stays. Use them for physical values such as pressure. They can be undone.

Fitted transforms must be fitted before use, through ``Pipeline.fit`` on the training set (see
:doc:`/api_docs/im2sim/data`). Using one before fitting raises a ``RuntimeError``.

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

One-off transforms
------------------

``transform_from_fn`` wraps any function as a transform with the same ``keys`` / ``attr`` /
``channels`` arguments:

.. code-block:: python

    from im2sim.transforms import transform_from_fn

    to_mm = transform_from_fn(fn=lambda x: x * 1000, keys=["graph"], attr="coords")

Such transforms cannot be inverted or fitted, and a pipeline that contains one cannot be reloaded
with ``load_pipeline``. For anything reusable, write an ``Operation`` subclass and register it with
``@register_op``, as shown in :doc:`/api_docs/im2sim/data`.


Operations
==========

The operations behind these functions. You only need them to build a :class:`~im2sim.data.Transform` yourself.

.. autosummary::
    :toctree: .
    :template: transforms/class.rst
    :nosignatures:

    FitNormOp
    FitPCAOp
    FitRangeNormOp
    FitZScoreOp
    NormOp
    PowerScaleOp
    RangeNormOp
    ZScoreOp
