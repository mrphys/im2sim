im2sim.data
===========

.. automodule:: im2sim.data

Classes
-------

.. autosummary::
    :toctree: data
    :template: data/class.rst
    :nosignatures:

    Dataset
    FittableOperation
    InvertibleOperation
    Operation
    Pipeline
    Transform

Functions
---------

.. autosummary::
    :toctree: data
    :template: data/function.rst
    :nosignatures:

    DataLoader
    collate
    load_pipeline
    register_op
    save_pipeline

Guide
=====

``data`` loads cases, preprocesses them and batches them for training. A sample is a plain
``dict`` whose values are tensors or ``torch_geometric.data.Data`` graphs, so one sample can hold
an image, a mask, a template mesh and a target graph side by side.

The pieces are:

* :class:`Dataset`: turns a case identifier into a sample with your ``load_fn``;
* ``Operation`` and its subclasses: the numerical step, such as "z-score this tensor";
* :class:`Transform`: applies an operation to chosen keys, attributes and channels of a sample;
* :class:`Pipeline`: an ordered list of transforms that can be fitted, inverted and saved;
* :func:`DataLoader`: PyTorch's ``DataLoader`` with a collate function that understands graphs.

The ready-made transforms (normalisation, scaling) are in :doc:`transforms`.

From case to batch
------------------

.. figure:: data/diagrams/data_pipeline.svg
   :alt: Files become a sample with an image and a mesh. The sample is scaled, and several samples become a batch.

   From files to a batch. Here, a sample has an image and a mesh.

#. ``load_fn`` is your own function. It reads the files of one case and returns a **sample**: a dictionary with a name for each
   image and graph.
#. ``transforms`` change the sample, for example by scaling the image.
#. ``DataLoader`` joins several samples into a batch.

.. code-block:: python

    from im2sim.data import DataLoader, Dataset

    def load(case):
        return {
            "image": torch.load(f"images/{case}.pt"),  # Tensor [C, D, H, W]
            "graph": torch.load(f"templates/{case}.pt", weights_only=False),  # torch_geometric Data
        }

    dataset = Dataset(load_fn=load, cases=["case1", "case2", "case3"], transforms=pipeline)
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4)

    for batch in loader:
        batch["image"]  # Tensor [4, C, D, H, W]
        batch["graph"]  # torch_geometric Batch, with batch["graph"].batch

``torch.load`` needs ``weights_only=False`` to read a graph. Use it only for files you trust, because such a file can run code.

.. note::

    In a notebook, ``num_workers`` above 0 can fail with "DataLoader worker exited unexpectedly" on Python 3.14, and on Windows and
    Mac. The worker processes cannot see functions written in the notebook. Put ``load_fn`` in a ``.py`` file and import it, or use
    ``num_workers=0``.

Keep the dataset responsible for finding and reading files, and put all preprocessing in
transforms. The same ``load_fn`` can then serve training, validation and inference with different
pipelines.

``load_fn`` must return only tensors and ``Data`` objects. The collate function stacks tensors
along a new first dimension, so they must have the same shape across a batch. It joins graphs
into a single PyG ``Batch``. Any other value type raises a ``TypeError``.

Operations
----------

An operation is the numerical step, independent of where it is applied. There are three levels:

.. list-table::
    :header-rows: 1

    * - Base class
      - Implement
      - Adds
    * - ``Operation``
      - ``forward(x)``
      - —
    * - ``InvertibleOperation``
      - ``forward(x)``, ``inverse(x)``
      - can be undone with ``Pipeline.inverse()``
    * - ``FittableOperation``
      - ``forward``, ``inverse``, ``fit_step(x)``, ``complete_fit()``
      - learns parameters from a dataset

.. code-block:: python

    import torch
    from im2sim.data import InvertibleOperation, Transform, register_op

    @register_op
    class LogOp(InvertibleOperation):
        def __init__(self, eps=1e-6):
            self.eps = eps

        def forward(self, x):
            return torch.log(x + self.eps)

        def inverse(self, x):
            return torch.exp(x) - self.eps

    log_pressure = Transform(op=LogOp(), keys="graph", attr="pressure")

``@register_op`` makes the class known to ``load_pipeline``.
Without it, a saved pipeline that contains the operation cannot be loaded again. Simple
attributes (numbers, strings, booleans, tensors) are saved as the operation's state
automatically.

Transforms
----------

A :class:`Transform` decides **where** an operation is applied:

``keys``
    Which entries of the sample to change. With several keys, the same operation (and the same
    fitted statistics) is applied to each key in turn. Set ``multikey=True`` to pass all of them
    to the operation in a single call instead, for example for a spatial operation that must
    change an image and its mask together.
``attr``
    For a graph, which attribute to change, such as ``"x"`` or ``"coords"``. Leave it as ``None``
    to pass the whole value.
``channels``, ``per_channel``, ``channel_dim``
    Which channels to change, and whether each channel gets its own copy of the operation. See
    :doc:`transforms` for diagrams. ``channel_dim`` defaults to ``-1``, which suits graph features
    ``[N, C]``. For channel-first images, count from the end, for example ``-4`` for
    ``[C, D, H, W]``. The same index then also works on the ``[1, C, D, H, W]`` batches used
    while fitting.

A transform never changes its input: it works on a deep copy of the sample.

Pipelines
---------

A :class:`Pipeline` is a list of transforms that run in order. It can also run backwards, to undo them:

.. figure:: data/diagrams/pipeline_inverse.svg
   :alt: Three numbered steps. One arrow goes from the original values to the scaled ones, and one goes back.

   Forwards, the original values (grey) are scaled for the network (blue). Backwards, a prediction gets its original units back.

If a sample does not have all the keys of a
transform, the pipeline raises a ``KeyError``, so a mistyped key does not go unnoticed. To use one
pipeline for samples with different contents, for example training samples with targets and inference
samples without, allow missing keys. Those transforms are then skipped:

.. code-block:: python

    inputs = pipeline(inputs, allow_missing=True)      # for one sample
    pipeline = Pipeline(transforms, allow_missing=True)  # for every sample

Fitting
~~~~~~~

Some transforms first need to learn numbers from the training data, such as the mean and standard deviation for ``FitZScore``.
``pipeline.fit(dataset)`` does this for all of them. It goes through the list in order, and each transform learns from data that
the earlier ones have already changed. Below, ``FitZScore`` learns the mean of the values *after* ``PowerScaling``:

.. code-block:: python

    from im2sim.data import Dataset, Pipeline
    from im2sim.transforms import FitZScore, PowerScaling

    pipeline = Pipeline([
        PowerScaling(exp=0.5, keys=["graph"], attr="x"),
        FitZScore(keys=["graph"], attr="x", channels=[0, 1, 2], per_channel=True),
    ])

    train_dataset = Dataset(load_fn=load, cases=train_cases, transforms=pipeline)
    val_dataset = Dataset(load_fn=load, cases=val_cases, transforms=pipeline)

    pipeline.fit(train_dataset)  # replaces the dataset's own transforms while fitting

Fit on the training cases only, then reuse the same fitted pipeline for validation, testing and
inference. Fitting on validation or test cases leaks their statistics into preprocessing. A
fittable transform raises a ``RuntimeError`` if it is used before it has been fitted.

Fitting reads every case once with ``batch_size=1``, for each fittable transform. Stochastic
augmentation is better kept in a separate, training-only pipeline that is not fitted.

Inverting
~~~~~~~~~

``pipeline.inverse(sample)`` undoes the transforms, starting with the last one. Use it to bring the output of a model back to
physical units. Transforms that cannot be undone are skipped, and so are those for keys that the sample does not have:

.. code-block:: python

    prediction = {"graph": model_output_graph}
    prediction = pipeline.inverse(prediction)  # graph.x back in the original units

A prediction is often a tensor and not part of a sample. ``inverse_values`` undoes the transforms for such values. ``key``
and ``attr`` say what they are a prediction of:

.. code-block:: python

    values = model(graph).x
    values = pipeline.inverse_values(values, key="graph", attr="x")  # undoes what was done to graph.x

Saving and loading
~~~~~~~~~~~~~~~~~~

A pipeline is saved as its configuration (each transform's operation class, arguments, keys and
channels) together with its fitted state:

.. code-block:: python

    from im2sim.data import load_pipeline, save_pipeline

    save_pipeline(pipeline, "pipeline.pt")
    pipeline = load_pipeline("pipeline.pt")

Store the fitted pipeline with the model checkpoint, because a model trained on normalised data
is only usable with the statistics it was trained with. Operations must be registered with
``@register_op``, which rules out transforms made with ``transform_from_fn``.

