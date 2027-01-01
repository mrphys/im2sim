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
    HybridGNet
    HybridGNetConfig
    HybridModel
    Image2Flow
    Image2FlowConfig
    MaskRasterizer
    MeshDeformNet
    MeshDeformNetConfig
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

    from im2sim.gnn import SimpleGNN
    from im2sim.hybrid import HybridModel
    from im2sim.cnn import UNet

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

.. figure:: hybrid/diagrams/hybrid_model.svg
   :alt: An image becomes a feature map. A tube-shaped mesh is placed on it, and its nodes then move to fit the vessel.

   A template mesh is fitted to the vessel in an image.

The model works in three steps:

#. The **image encoder** turns the image into features.
#. Every node of the graph **reads the features** at its own position.
#. The **graph model** uses them, together with ``graph.x``, to predict a value for every node. Here this is how far to move.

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
      - takes an image, and returns features ``[B, C, ...]`` of any resolution, or a list of them
    * - ``graph_model``
      - ``SimpleGNN.Config``, ``VirtualNodeGNN.Config``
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
    * - Fit a template and predict fields on it
      - ``predict={"coords": 3, "pressure": 1}, mode={"coords": "add", "pressure": "replace"}``
    * - Only some nodes or channels
      - ``include_ids``, ``exclude_ids``, ``predict_channels`` (see :doc:`gnn`)

``graph.x`` is returned as it was, unless you predict it. If ``graph.pressure`` already holds the target, as in a
training set, the model does not see it with ``mode="replace"``. With ``mode="add"`` it is the start of the prediction, so
do not leave the target there.

With several attributes, a single ``mode`` applies to all of them. Give a dictionary to choose for each. In the third row, the
nodes start at the template and are moved, while the pressure has no useful start and is predicted directly. The graph then does
not need a ``pressure`` before.

A new model with ``mode="add"`` returns its input graph, so that training begins at the template. ``zero_init=False``
switches this off.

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

A graph model also gets the hidden node features of the one before, as they are. ``hidden_node_channels=[384, 144, 64]`` adds a
layer before each graph model that converts them to these sizes.

These are the levels of the U-Net decoder. For those of the encoder, build the network yourself:

.. code-block:: python

    encoder = UNet(1, None, rank=3, cfg=UNet.Config(filters=[16, 32, 64]), return_levels="encoder")
    model = HybridModel(**{**settings, "image_encoder": encoder}, image_levels=[[2], [1, 2], [0, 1]])

Predicting a segmentation too
-----------------------------

``image_out_channels`` adds an image output, which can help to train the image model:

.. code-block:: python

    model = HybridModel(**settings, image_levels=[[2], [0, 1]], image_out_channels=4)
    out_graph, segmentation = model(image, graph)  # segmentation: [B, 4, 64, 64, 64], before softmax

An image encoder of your own must then return ``(image_output, list_of_features)``.

2D images
---------

Give an ``image_shape`` with two values. ``graph.coords`` has one column per image axis:

.. code-block:: python

    model = HybridModel(
        image_encoder=UNet.Config(filters=[16, 32, 64]),
        graph_model=SimpleGNN.Config(),
        image_shape=(256, 256),
        input_image_channels=1,
        input_graph_channels=32,
        predict={"coords": 2},
        mode="add",
    )

Repeating the prediction
------------------------

``n_iters=3`` applies the graph model three times with the same weights. When the nodes move, each step reads the image at
their new positions. The hidden node features are carried from one step to the next.
``return_intermediate_graphs=True`` returns the graph after every step, for example to put a loss on each.

Drawing the graph in the image
------------------------------

Normally, only the graph model knows where the nodes are. A rasterizer shows them to the image model too, by drawing the graph
as an extra channel of the image:

.. figure:: hybrid/diagrams/rasterizer.svg
   :alt: A mesh, and a black image in which the voxels around its nodes are white.

   ``MaskRasterizer`` marks the voxels around every node.

This is most useful with ``n_iters``. The graph is drawn again before every step, and the image is encoded again. Do not
count the extra channels in ``input_image_channels``:

.. code-block:: python

    from im2sim.hybrid import MaskRasterizer

    model = HybridModel(**settings, rasterizer=MaskRasterizer(), n_iters=2)

* :class:`MaskRasterizer` draws one channel: the voxels nearest to the nodes, dilated to close gaps.
* :class:`FeatureRasterizer` draws one channel per node feature.
* The model accepts ``None`` as the image, and then only sees the drawn graph.
* If your coordinates are not in voxels, give the ``voxel_size`` to the rasterizer too.
* No gradient reaches ``coords`` through a rasterizer.

Your own rasterizer takes ``(graph, image)``, returns ``[B, C, D, H, W]``, and has the number of channels in ``out_channels``.

Published models
----------------

.. list-table::
    :header-rows: 1

    * - Model
      - From
      - To
    * - :class:`Image2Flow`
      - 3D image, template mesh
      - mesh with pressure and velocity
    * - :class:`MeshDeformNet`
      - 3D image, one template per organ
      - surface meshes, segmentation
    * - :class:`HybridGNet`
      - 2D image
      - landmarks on contours

The default settings are those of the papers. Change them with the config:

.. code-block:: python

    from im2sim.hybrid import Image2Flow

    cfg = Image2Flow.Config(predict={"coords": 3, "pressure": 1}, zero_init=True)
    model = Image2Flow(image_shape=(64, 64, 64), input_graph_channels=32, cfg=cfg)
    out_graph = model(image, graph)

* They have no trained weights, and the losses of the papers are not included. We checked that each learns on small
  synthetic data, not that it reaches the published results.
* ``return_intermediate_graphs=True`` returns the graph of every stage. The papers use all of them in the loss.
* ``zero_init=True`` starts training at the template. It is off, as in the papers, but can make training much easier.

Writing your own hybrid model
-----------------------------

When ``HybridModel`` does not fit, write a PyTorch module. :doc:`/tutorials/custom_hybrid_model` builds a simple version of HybridGNet step by step.
:func:`sample_image` reads image features at the nodes. It takes
one feature map or a list, of any resolution:

.. figure:: hybrid/diagrams/sample_image.svg
   :alt: A mesh on top of a coloured feature map. Next to it, the same mesh, with every node in the colour of the map below it.

   Each node takes the value of the feature map at its position. Between voxels, the value is interpolated.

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

