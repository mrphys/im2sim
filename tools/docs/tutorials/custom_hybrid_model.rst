Build your own hybrid model
===========================

:class:`~im2sim.hybrid.HybridModel` joins an image model and a graph model that improves a graph you give it. Some models work
differently. This page builds one of them step by step from im2sim parts: a small version of HybridGNet
(`Gaggion et al., 2022 <https://doi.org/10.1109/TMI.2022.3224660>`_), which finds landmarks on organ contours in an X-ray.
The complete model is :class:`~im2sim.hybrid.HybridGNet`.

HybridGNet has no template. It works in four steps:

#. An image encoder turns the X-ray into a short latent vector.
#. The latent vector gives the node features of a **coarse** graph, with half of the landmarks.
#. The coarse graph predicts where its nodes are, and reads image features there.
#. The graph gets twice as many nodes, and the **fine** graph predicts the landmarks.

Do you need your own model?
---------------------------

Often a setting is enough:

.. list-table::
    :header-rows: 1

    * - You want
      - Use
    * - Another image or graph network
      - ``HybridModel(image_encoder=..., graph_model=...)`` with any PyTorch module
    * - Several stages, from coarse to fine
      - ``image_levels=[[2], [1], [0]]``
    * - Several predictions
      - ``predict={"coords": 3, "pressure": 1}``
    * - A segmentation as well
      - ``image_out_channels``
    * - A graph that is made by the model, or that changes its number of nodes
      - Your own model, as on this page

The parts
---------

A hybrid model is a normal PyTorch module. These parts do the work that is specific to images and graphs:

.. list-table::
    :header-rows: 1

    * - Part
      - What it does
    * - ``UNet(..., return_levels="encoder")``
      - Gives image features at several resolutions
    * - :func:`~im2sim.hybrid.sample_image`
      - Reads image features at the nodes
    * - :class:`~im2sim.graph.GraphConvBlock`, :class:`~im2sim.graph.SimpleGNN`
      - Graph layers
    * - :func:`~im2sim.graph.repeat_graph`
      - Makes a batch with one graph per image
    * - :class:`~im2sim.graph.GraphUnpool`
      - Adds nodes to a graph

.. code-block:: python

    import torch
    from torch_geometric.data import Data

    from im2sim.graph import GraphConvBlock, GraphUnpool, contour_edges, repeat_graph
    from im2sim.hybrid import sample_image
    from im2sim.image import UNet

    image = torch.rand(2, 1, 128, 128)  # two X-rays

Step 1: from the image to a latent vector
-----------------------------------------

With ``return_levels="encoder"`` and ``out_channels=None``, a U-Net is only an encoder. It returns the features of every
level, from fine to coarse:

.. code-block:: python

    encoder = UNet(1, None, rank=2, cfg=UNet.Config(filters=[8, 16, 32, 64]), return_levels="encoder")
    levels = encoder(image)
    print([tuple(level.shape) for level in levels])
    # [(2, 8, 128, 128), (2, 16, 64, 64), (2, 32, 32, 32), (2, 64, 16, 16)]

A linear layer turns the coarsest level into the latent vector:

.. code-block:: python

    to_latent = torch.nn.Linear(64 * 16 * 16, 32)
    latent = to_latent(levels[-1].flatten(1))  # (2, 32)

Step 2: from the latent vector to a graph
-----------------------------------------

The landmarks are on two contours, with 20 and 12 nodes. The coarse graph has half as many. Its edges never change, so one
graph is made and repeated for every image. The latent vector gives the features of all nodes:

.. code-block:: python

    contours = [20, 12]
    coarse_contours = GraphUnpool.coarse_sizes(contours)  # [10, 6]
    n_coarse = sum(coarse_contours)
    template = Data(edge_index=contour_edges(coarse_contours), num_nodes=n_coarse)

    to_nodes = torch.nn.Linear(32, n_coarse * 16)

    graph = repeat_graph(template, batch_size=len(image))
    graph.x = to_nodes(latent).view(-1, 16)  # (2 * 16 nodes, 16 channels)

In a batch, the nodes of all graphs are in one tensor. ``graph.batch`` holds the image that each node belongs to, and
:func:`~im2sim.hybrid.sample_image` uses it to read from the right one.

Step 3: read the image at the nodes
-----------------------------------

The nodes need a position before they can read the image. A block of graph layers and a linear layer predict it. The position is
in pixels, in the order of the image axes:

.. code-block:: python

    layer = GraphConvBlock.Config(
        conv_cfg=GraphConvBlock.LayerConfig("ChebConv", {"K": 3}),
        norm_cfg=GraphConvBlock.LayerConfig("LayerNorm", {"mode": "node"}),
    )
    coarse_block = GraphConvBlock(16, 16, layer)
    to_coords = torch.nn.Linear(16, 2)

    graph = coarse_block(graph)
    graph.coords = to_coords(graph.x) * 128  # (32, 2)

    features = sample_image(levels[3], graph, image_shape=(128, 128))  # (32, 64)
    graph.x = torch.cat([graph.x, features, graph.coords / 128], dim=1)

``image_shape`` is always the size of the full image, also for the smaller levels.

.. note::

    ``K`` counts differently in papers and in PyTorch Geometric. A first-order Chebyshev convolution, which reads the direct
    neighbours, is ``K=2``. With ``K=1`` the edges are not used at all.

Step 4: add nodes
-----------------

:class:`~im2sim.graph.GraphUnpool` puts a new node between every two neighbours on a contour. For other graphs, give it your own
matrix of weights and edges.

.. code-block:: python

    unpool = GraphUnpool.from_contours(contours)
    refine = GraphConvBlock(16 + 64 + 2, 16, layer)

    graph = unpool(refine(graph))
    print(graph.num_nodes)  # 2 * 32

The complete model
------------------

Put the layers in ``__init__`` and the steps in ``forward``. A config holds the settings, so that they can be changed, saved and
loaded like those of any im2sim model:

.. code-block:: python

    from dataclasses import dataclass, field

    from im2sim.configs.core import Config, LayerConfig, register_config

    @register_config
    @dataclass
    class LandmarkNetConfig(Config):
        contours: list[int] = field(default_factory=lambda: [20, 12])
        filters: list[int] = field(default_factory=lambda: [8, 16, 32, 64])
        latent_channels: int = 32
        node_channels: int = 16
        conv_cfg: LayerConfig = field(default_factory=lambda: LayerConfig("ChebConv", {"K": 3}))

    class LandmarkNet(torch.nn.Module):
        Config = LandmarkNetConfig

        def __init__(self, image_shape, cfg=None):
            super().__init__()
            cfg = cfg or self.Config()
            self.image_shape = tuple(image_shape)
            self.register_buffer("image_size", torch.tensor(image_shape).float())
            self.node_channels = c = cfg.node_channels

            # Step 1
            unet_cfg = UNet.Config(filters=cfg.filters)
            self.encoder = UNet(1, None, rank=2, cfg=unet_cfg, return_levels="encoder")
            factor = 2 ** (len(cfg.filters) - 1)
            flat = cfg.filters[-1] * (image_shape[0] // factor) * (image_shape[1] // factor)
            self.to_latent = torch.nn.Linear(flat, cfg.latent_channels)

            # Step 2
            coarse_contours = GraphUnpool.coarse_sizes(cfg.contours)
            self.n_coarse = sum(coarse_contours)
            self.register_buffer("coarse_edges", contour_edges(coarse_contours))
            self.to_nodes = torch.nn.Linear(cfg.latent_channels, self.n_coarse * c)

            # Steps 3 and 4
            norm_cfg = LayerConfig("LayerNorm", {"mode": "node"})
            layer = GraphConvBlock.Config(conv_cfg=cfg.conv_cfg, norm_cfg=norm_cfg)
            self.coarse_block = GraphConvBlock(c, c, layer)
            self.coarse_coords = torch.nn.Linear(c, 2)
            self.coarse_refine = GraphConvBlock(c + cfg.filters[-1] + 2, c, layer)
            self.unpool = GraphUnpool.from_contours(cfg.contours)
            self.fine_block = GraphConvBlock(c, c, layer)
            self.fine_coords = torch.nn.Linear(c, 2)
            self.fine_refine = GraphConvBlock(c + cfg.filters[-2] + 2, c, layer)
            self.output_layer = torch.nn.Linear(c, 2)

        def read_image(self, graph, to_coords, features):
            graph.coords = to_coords(graph.x) * self.image_size
            sampled = sample_image(features, graph, self.image_shape)
            graph.x = torch.cat([graph.x, sampled, graph.coords / self.image_size], dim=1)
            return graph

        def forward(self, image):
            levels = self.encoder(image)
            latent = self.to_latent(levels[-1].flatten(1))

            template = Data(edge_index=self.coarse_edges, num_nodes=self.n_coarse)
            graph = repeat_graph(template, len(image))
            graph.x = self.to_nodes(latent).view(-1, self.node_channels)

            graph = self.read_image(self.coarse_block(graph), self.coarse_coords, levels[-1])
            graph = self.unpool(self.coarse_refine(graph))
            graph = self.read_image(self.fine_block(graph), self.fine_coords, levels[-2])
            graph = self.fine_refine(graph)
            graph.coords = self.output_layer(graph.x) * self.image_size
            return graph

Check the model before you train it
-----------------------------------

.. code-block:: python

    model = LandmarkNet(image_shape=(128, 128))
    graph = model(image)
    assert graph.coords.shape == (2 * 32, 2)

    # Every layer should get a gradient
    target = torch.rand(2 * 32, 2) * 128
    torch.nn.functional.mse_loss(graph.coords, target).backward()
    unused = [name for name, p in model.named_parameters() if p.grad is None]
    assert not unused, unused

If a layer is listed, its output is not used in the prediction.

Change it
---------

The config changes sizes and layers. For example, to use graph attention instead of Chebyshev convolutions:

.. code-block:: python

    cfg = LandmarkNet.Config(node_channels=32, conv_cfg=LayerConfig("GATConv", {"heads": 1}))
    model = LandmarkNet((128, 128), cfg)
    cfg.save("landmark_net.json")
    cfg = LandmarkNet.Config.load("landmark_net.json")

What the complete HybridGNet adds
---------------------------------

* The latent vector is random during training, as in a variational autoencoder. The graph holds ``latent_mean`` and
  ``latent_log_var`` for its loss.
* ``return_intermediate_graphs=True`` returns the coarse and fine graphs as well, to put a loss on each.
* Image features are averaged in a window around every node.
* The encoder and the graph have more layers.

.. code-block:: python

    from im2sim.hybrid import HybridGNet

    model = HybridGNet(image_shape=(128, 128), cfg=HybridGNet.Config(contours=[20, 12]))
    graph = model(image)
