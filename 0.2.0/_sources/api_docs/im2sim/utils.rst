im2sim.utils
============

.. automodule:: im2sim.utils

Classes
-------

.. autosummary::
    :toctree: utils
    :template: utils/class.rst
    :nosignatures:

    

Functions
---------

.. autosummary::
    :toctree: utils
    :template: utils/function.rst
    :nosignatures:

    

Guide
=====

``utils`` holds the internals that other modules are built on. It exports nothing at package
level, so import from its submodules. Most users only need it to register custom layers.

Layer registries (``im2sim.utils.layer_util``)
----------------------------------------------

When you write ``LayerConfig("Conv")``, im2sim looks up the name in a registry: a list of names and the layers they stand for.
To use your own layer in a config, add it to the registry. There are four:

.. list-table::
    :header-rows: 1
    :widths: 22 42 36

    * - Registry
      - Filled with
      - Look up / extend with
    * - ``IMAGE_LAYERS``
      - ``torch.nn`` layers whose names contain ``Conv``, ``Pool``, ``Norm``, ``Upsample``,
        ``PixelShuffle`` or ``Dropout``, plus the im2sim image layers
      - ``get_image_layer(name, rank)``, ``register_image_layer``
    * - ``GRAPH_LAYERS``
      - im2sim layers that take and return a graph (``GraphDropout``, ``EdgeDropout``, ...)
      - ``get_graph_layer(name, args, kwargs)``, ``register_graph_layer``
    * - ``PYG_LAYERS``
      - ``torch_geometric.nn`` layers whose names contain ``Conv``, ``Pool``, ``Norm`` or
        ``Dropout``, plus a few im2sim layers written in the PyG style
      - looked up by ``get_graph_layer``, ``register_pyg_layer``
    * - ``ACTIVATIONS``
      - ``torch.nn`` activations (``ReLU``, ``GELU``, ``Softmax``, ...)
      - ``get_activation(name)``, ``register_activation``

* **Image layers** are looked up with the dimension first: ``"Conv"`` with ``rank=3`` finds ``Conv3d``. ``get_image_layer`` returns
  the class, which you then build yourself.
* **Graph layers** are looked up in ``GRAPH_LAYERS`` first, and then in ``PYG_LAYERS``. ``get_graph_layer`` returns a finished layer
  that takes and returns a graph, also for layers from PyTorch Geometric.
* Capital letters, spaces and underscores in names make no difference.

The ``register_*`` functions are decorators. They take an optional ``name`` and default to the
class name:

.. code-block:: python

    import torch
    from im2sim.utils.layer_util import register_activation

    @register_activation(name="Swish")
    class Swish(torch.nn.Module):
        def forward(self, x):
            return x * torch.sigmoid(x)

To register an image layer under ``"<Name>1d"``, ``"<Name>2d"`` and ``"<Name>3d"`` at once, give
its ``__init__`` a ``rank`` argument and decorate the class with ``register_with_ranks("<Name>")``.
The im2sim depthwise, ghost and attention layers are registered this way.

PyG operations without compiled extras (``im2sim.utils.pyg_ops``)
-----------------------------------------------------------------

``knn``, ``knn_interpolate`` and ``graclus`` are drop-in replacements for the PyTorch Geometric
functions of the same names. PyG runs these through optional compiled packages (``pyg-lib`` or
``torch_cluster``) that are not available for every PyTorch version. The wrappers use the
compiled backend when PyG can find one and otherwise fall back to a pure-PyTorch version with a
one-time warning. The losses, ``FeatureRasterizer`` and ``mesh_ops`` use these wrappers, so ``im2sim`` runs either way.
The compiled backends are faster; install them with the ``im2sim-install-pyg-addons`` command.
They only support CPUs and NVIDIA GPUs. On an Apple GPU (``mps``), ``knn`` uses the PyTorch version and ``graclus`` runs on the CPU.

