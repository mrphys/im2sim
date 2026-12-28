im2sim.layers
=============

.. automodule:: im2sim.layers

Classes
-------

.. autosummary::
    :toctree: layers
    :template: layers/class.rst
    :nosignatures:

    ChannelDropout
    ConditionedSqueezeExcite
    DefaultGraphNorm
    DepthwiseConv
    DepthwiseSeparableConv
    DirectionalBlock
    DirectionalConv
    EdgeDropout
    EfficientChannelAttn
    FeatureRasterizer
    GhostConv
    GraphActivation
    GraphContext
    GraphConvBlock
    GraphDropout
    GraphECA
    GraphSE
    ImageConvBlock
    LocalBlock
    MaskRasterizer
    NodeDropout
    SparseOps
    SqueezeExcite
    StructVirtualNode
    TrilinearProjection

Functions
---------

.. autosummary::
    :toctree: layers
    :template: layers/function.rst
    :nosignatures:

    

Guide
=====

``layers`` provides the building blocks that ``im2sim`` models are made from:

* configurable **blocks**: :class:`ImageConvBlock` for images and :class:`GraphConvBlock` for
  graphs;
* **custom layers** such as depthwise and ghost convolutions, channel attention and graph dropout;
* **bridges** between the two domains: :class:`TrilinearProjection` (image to graph),
  :class:`MaskRasterizer` and :class:`FeatureRasterizer` (graph to image).

Blocks
------

A block is a stack of ``depth`` layers. Each layer runs these steps in order:

#. a convolution;
#. normalisation;
#. dropout, if the layer number is in ``dropout_position``;
#. attention: on the last layer, or before a residual connection;
#. the activation.

The activation follows every layer, including the last. For a block that must give unrestricted values,
such as an output block, use ``activation=None``, and ``out_activation`` for a final sigmoid or softmax.

Residual connections are applied between layers. The block's config (see :doc:`configs`) chooses
every one of these parts. The block itself takes only the channel counts and, for images, the
spatial rank:

.. code-block:: python

    from im2sim.configs import ImageConvBlockConfig, LayerConfig
    from im2sim.layers import ImageConvBlock

    cfg = ImageConvBlockConfig(
        depth=3,
        activation="ReLU",
        conv_cfg=LayerConfig(name="Conv", kwargs={"kernel_size": 5, "padding": "same"}),
        norm_cfg=LayerConfig(name="BatchNorm", kwargs={"affine": True}),
    ).add_se()

    block = ImageConvBlock(in_channels=16, out_channels=32, rank=3, cfg=cfg)
    y = block(x)  # x: [B, 16, D, H, W] -> y: [B, 32, D, H, W]

Graph blocks work the same way, but take and return a ``torch_geometric.data.Data`` object. They
replace ``graph.x`` and keep ``edge_index`` and every other attribute:

.. code-block:: python

    from im2sim.configs import GraphConvBlockConfig, LayerConfig
    from im2sim.layers import GraphConvBlock

    cfg = GraphConvBlockConfig(
        depth=2,
        hidden_channels=64,
        conv_cfg=LayerConfig(name="GATConv", kwargs={"heads": 1}),
    )

    block = GraphConvBlock(in_channels=16, out_channels=32, cfg=cfg)
    graph = block(graph)  # graph.x: [N, 16] -> [N, 32]

The two blocks differ in a few ways:

.. list-table::
    :header-rows: 1

    * -
      - ``ImageConvBlock``
      - ``GraphConvBlock``
    * - Channels between layers
      - always ``out_channels``
      - ``hidden_channels`` (defaults to ``in_channels``)
    * - Default convolution
      - ``"Conv"``, kernel 3, ``padding="same"``
      - ``"GCNConv"``

For image blocks, ``norm_cfg.name`` must be ``"BatchNorm"``, ``"InstanceNorm"`` or ``None``, and
``attn_cfg.name`` must be ``"SqueezeExcite"``, ``"EfficientChannelAttn"`` or ``None``.

How layer names are resolved
----------------------------

The ``name`` in a ``LayerConfig`` is looked up in a registry when the block is built. Image and
graph layers use different registries, which live in ``im2sim.utils.layer_util`` (see
:doc:`utils`).

.. figure:: layers/diagrams/layer_registry.svg
   :alt: get_image_layer looks up the name with a rank suffix, then without, and returns a class.
         get_graph_layer looks in the im2sim graph layers first, then in PyTorch Geometric,
         wrapping PyG layers so that they take and return a graph.

The rules that follow from this:

* Image layer names never include the rank. ``"Conv"`` becomes ``Conv2d`` or ``Conv3d``, and
  ``"BatchNorm"`` becomes ``BatchNorm2d`` or ``BatchNorm3d``.
* Any ``torch_geometric.nn`` layer whose name contains ``Conv``, ``Pool``, ``Norm`` or ``Dropout``
  can be used in a graph block by name, for example ``"GATConv"``, ``"SAGEConv"`` or
  ``"GraphNorm"``. A wrapper passes it the graph attributes it asks for (``x``, ``edge_index``,
  ``edge_attr``, ...) and stores the result in ``graph.x``. PyG layers that return more than one
  tensor are not supported.
* Lookups ignore case, spaces and underscores, so ``"batch_norm"`` finds ``"BatchNorm"``.

Adding your own layer
~~~~~~~~~~~~~~~~~~~~~

Register a module under a name and it can be used in any config. A graph layer must take and
return a graph:

.. code-block:: python

    import torch
    from im2sim.configs import GraphConvBlockConfig, LayerConfig
    from im2sim.utils.layer_util import register_graph_layer

    @register_graph_layer(name="LinearGraphLayer")
    class LinearGraphLayer(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.linear = torch.nn.Linear(in_channels, out_channels)

        def forward(self, graph):
            graph.x = self.linear(graph.x)
            return graph

    cfg = GraphConvBlockConfig(conv_cfg=LayerConfig(name="LinearGraphLayer", kwargs={}))

Image layers are registered with ``register_image_layer``. Blocks construct the convolution
layer as ``layer(in_channels=..., out_channels=..., **kwargs)``, so a custom convolution must
accept those two keyword arguments.

Moving between images and graphs
--------------------------------

Image-to-graph models need to move information both ways. :class:`TrilinearProjection` samples
an image feature map at each node, and :class:`MaskRasterizer` draws the nodes back into an
image.

.. figure:: layers/diagrams/image_graph_bridge.svg
   :alt: Left: three nodes on an image feature grid, each interpolated from its surrounding
         voxels into an N by C feature matrix. Right: nodes on a voxel grid, the voxels that
         contain them, and a dilated mask.

.. code-block:: python

    from im2sim.layers import MaskRasterizer, TrilinearProjection

    projection = TrilinearProjection(image_shape=(128, 128, 128))
    node_features = projection(image_features, graph)  # [N, C]

    rasterizer = MaskRasterizer(voxel_size=1.0)
    mask = rasterizer(graph, image)  # [B, 1, X, Y, Z], the image only sets the shape

Both read ``graph.coords`` and ``graph.batch``:

* ``coords`` are in voxel units of the full-resolution input image. ``image_shape`` is
  that image's shape, so a projection works with feature maps at any resolution. Each axis is
  scaled separately. If the coordinates are not in voxels, give the ``voxel_size`` too,
  as one number or one per axis.
* ``MaskRasterizer`` marks the voxel nearest to each node, dilates the mask with a 3×3×3 kernel to
  close gaps, and returns it as one channel. Voxel ``i`` is centred at ``i * voxel_size``, as in
  ``TrilinearProjection``, and nodes outside the image are drawn on its border. No gradient reaches
  ``coords``. ``FeatureRasterizer`` returns one channel per node feature instead.

