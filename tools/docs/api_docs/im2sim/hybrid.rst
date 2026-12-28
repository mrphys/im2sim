im2sim.hybrid
=============

.. automodule:: im2sim.hybrid

Classes
-------

.. autosummary::
    :toctree: hybrid
    :template: hybrid/class.rst
    :nosignatures:

    FeatureRasterizer
    HybridModel
    MaskRasterizer
    TrilinearProjection

Functions
---------

.. autosummary::
    :toctree: hybrid
    :template: hybrid/function.rst
    :nosignatures:

    sample_image

Guide
=====

Models that predict on a graph from an image. :class:`HybridModel` joins any image model with any graph model, for
example to fit a template mesh to a scan, or to predict the pressure on a mesh from an image:

.. code-block:: python

    from im2sim.graph import SimpleGNN
    from im2sim.hybrid import HybridModel
    from im2sim.image import UNet

    model = HybridModel(
        image_encoder=UNet.Config(filters=[16, 32, 64]),
        graph_model=SimpleGNN.Config(n_blocks=2),
        image_shape=(64, 64, 64),
        input_image_channels=1,
        input_graph_channels=32,
        out_channels=3,
        predict="coords",
        mode="add",
    )

    out_graph = model(image, graph)  # image: [B, 1, 64, 64, 64]

``input_image_channels`` and ``input_graph_channels`` describe your data: the channels of the image and of ``graph.x``.
The channels between the two models are worked out for you.

.. figure:: hybrid/diagrams/hybrid_forward.svg
   :alt: The image is encoded, the features are read at graph.coords, joined to graph.x, and the graph
         model updates the graph. The updated graph feeds the next step. If a rasterizer is given, the
         drawn graph is added to the image, which is encoded again.

What the graph needs
--------------------

* ``graph.coords``: the position of every node, in voxels of the image. Voxel ``i`` is centred at ``i``. For other
  units, such as millimetres, give the ``voxel_size``.
* ``graph.x``: the node features. Use ``input_graph_channels=0`` if there are none.
* One image per graph in a batch. The ``DataLoader`` in :doc:`data` takes care of this.

Choosing the parts
------------------

Each part is a config, or a PyTorch module:

.. list-table::
    :header-rows: 1
    :widths: 20 36 44

    * - Argument
      - Config
      - Or any module that
    * - ``image_encoder``
      - ``UNet.Config``, ``HalfUNet.Config``, ``ReverseHalfUNet.Config``
      - takes an image, and returns features ``[B, C, D, H, W]`` of any resolution, or a list of them
    * - ``graph_model``
      - ``SimpleGNN.Config``, ``StructVN.Config``
      - takes ``(graph)`` or ``(x, edge_index, ...)``, and returns a graph or a tensor ``[N, C]``

To change a part, change that line. This uses a small network of your own and one from PyTorch Geometric:

.. code-block:: python

    import torch
    import torch_geometric.nn as gnn

    model = HybridModel(
        image_encoder=torch.nn.Sequential(
            torch.nn.Conv3d(1, 16, kernel_size=3, padding=1), torch.nn.ReLU()
        ),
        graph_model=gnn.GAT(-1, 64, num_layers=3, out_channels=1),
        image_shape=(64, 64, 64),
        input_image_channels=1,
        input_graph_channels=32,
        out_channels=1,
        predict="pressure",
    )

``-1`` lets PyTorch Geometric networks work out their input channels. If you give a number that does not fit, the
error tells you the right one. Arguments of a graph model other than ``x`` are filled with the graph attributes of the
same name. ``pos`` is filled with ``coords``.

Choosing what is predicted
--------------------------

``predict`` names the graph attribute to predict. ``mode`` is ``"replace"`` to write the prediction, or ``"add"`` to add it
to the current values, which suits the deformation of a template mesh.

.. list-table::
    :header-rows: 1

    * - Task
      - Settings
    * - Fit a template mesh to an image
      - ``predict="coords", mode="add", out_channels=3``
    * - Predict a field on a fixed mesh
      - ``predict="pressure", out_channels=1``
    * - Only some nodes or channels
      - ``include_ids``, ``exclude_ids``, ``predict_channels`` (see :doc:`graph`)

``graph.x`` is returned as it was, unless you predict it. If ``graph.pressure`` already holds the target, as in a
training set, the model does not see it with ``mode="replace"``. ``zero_init=True`` makes a new model with ``mode="add"``
return its input graph, so that training begins at the template.

Using several image levels
--------------------------

By default the nodes read the output of the image model. ``image_levels`` gives them the levels of a U-Net instead. ``0`` is
the finest:

.. code-block:: python

    settings = dict(
        image_encoder=UNet.Config(filters=[16, 32, 64]),
        graph_model=SimpleGNN.Config(),
        image_shape=(64, 64, 64),
        input_image_channels=1,
        input_graph_channels=32,
        out_channels=3,
        predict="coords",
        mode="add",
    )

    # Every node reads all levels
    model = HybridModel(**settings, image_levels="all")

    # Three graph models, from coarse to fine. Each improves the prediction of the one before.
    model = HybridModel(**settings, image_levels=[[2], [1, 2], [0, 1]])

Levels are not resized. Every node reads each level at its own resolution.

Repeating the prediction
------------------------

``n_iters=3`` applies the graph model three times with the same weights. When the nodes move, each step reads the image at
their new positions. A small network carries the node features from one step to the next.
``return_intermediate_graphs=True`` returns the graph after every step, for example to put a loss on each.

Drawing the graph in the image
------------------------------

With a rasterizer, the image model also sees where the graph is. The graph is drawn as extra image channels before
every step, and the image is encoded again. Do not count these channels in ``input_image_channels``:

.. code-block:: python

    from im2sim.hybrid import MaskRasterizer

    model = HybridModel(**settings, rasterizer=MaskRasterizer(), n_iters=2)

* :class:`MaskRasterizer` draws one channel: the voxels nearest to the nodes, dilated to close gaps.
* :class:`FeatureRasterizer` draws one channel per node feature.
* The model accepts ``None`` as the image, and then only sees the drawn graph.
* If your coordinates are not in voxels, give the ``voxel_size`` to the rasterizer too.
* No gradient reaches ``coords`` through a rasterizer.

Your own rasterizer takes ``(graph, image)``, returns ``[B, C, D, H, W]``, and has the number of channels in ``out_channels``.

Writing your own hybrid model
-----------------------------

When ``HybridModel`` does not fit, write a PyTorch module. :func:`sample_image` reads image features at the nodes. It takes
one feature map or a list, of any resolution:

.. figure:: hybrid/diagrams/image_graph_bridge.svg
   :alt: Left: three nodes on an image feature grid, each interpolated from its surrounding
         voxels into an N by C feature matrix. Right: nodes on a voxel grid, the voxels that
         contain them, and a dilated mask.

.. code-block:: python

    from im2sim.hybrid import sample_image

    class PressureModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.image_model = UNet(1, 16, rank=3)
            self.graph_model = SimpleGNN(16 + 32, 1)

        def forward(self, image, graph):
            features = sample_image(self.image_model(image), graph, image_shape=image.shape[2:])
            out_graph = graph.clone()
            out_graph.x = torch.cat([graph.x, features], dim=1)
            return self.graph_model(out_graph)

``image_shape`` is always the size of the full image, also for smaller feature maps. If a network pads the image and you use
its levels, pass ``unet.padded_shape(image.shape[2:])``.

Saving and loading
------------------

Save the weights with ``state_dict``, each config with its ``save()``, and keep the other arguments of ``HybridModel``
with them.

