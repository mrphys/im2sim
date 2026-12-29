Build your own hybrid model
===========================

:class:`~im2sim.hybrid.HybridModel` joins an image model and a graph model that improves a graph you give it. Some models work
differently. This page builds one of them step by step from im2sim parts: a simple version of HybridGNet
(`Gaggion et al., 2022 <https://doi.org/10.1109/TMI.2022.3224660>`_), which finds landmarks on the contours of organs in an X-ray.
The complete model is :class:`~im2sim.hybrid.HybridGNet`.

The model has no template. It works in four steps:

#. An image encoder turns the X-ray into a short latent vector.
#. The latent vector gives the features of the nodes of a graph. Every node is a landmark.
#. The graph predicts where its nodes are, and reads image features there.
#. With these features, the graph predicts the landmarks again, more precisely.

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
    * - A graph that is made by the model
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
    * - ``Data`` and ``Batch`` from PyTorch Geometric
      - Hold one graph, and one graph per image

.. code-block:: python

    import torch
    from torch_geometric.data import Batch, Data

    from im2sim.graph import GraphConvBlock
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

The model finds 32 landmarks on one closed contour, so every node is connected to the next one, and the last to the first. The
edges never change, so one graph is made and repeated for every image. The latent vector gives the features of all nodes:

.. code-block:: python

    def contour_edges(n_nodes):
        node = torch.arange(n_nodes)
        following = (node + 1) % n_nodes
        return torch.stack([torch.cat([node, following]), torch.cat([following, node])])  # both directions

    template = Data(edge_index=contour_edges(32), num_nodes=32)
    to_nodes = torch.nn.Linear(32, 32 * 16)  # from the latent vector to 32 nodes with 16 channels

    graph = Batch.from_data_list([template] * len(image))
    graph.x = to_nodes(latent).view(-1, 16)  # (2 * 32 nodes, 16 channels)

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
    first_block = GraphConvBlock(16, 16, layer)
    first_coords = torch.nn.Linear(16, 2)

    graph = first_block(graph)
    graph.coords = first_coords(graph.x) * 128  # (64, 2)

    features = sample_image(levels[3], graph, image_shape=(128, 128))  # (64, 64)
    graph.x = torch.cat([graph.x, features, graph.coords / 128], dim=1)

``image_shape`` is always the size of the full image, also for the smaller levels.

.. note::

    ``K`` counts differently in papers and in PyTorch Geometric. A first-order Chebyshev convolution, which reads the direct
    neighbours, is ``K=2``. With ``K=1`` the edges are not used at all.

Step 4: improve the landmarks
-----------------------------

The nodes now also have the image features and their position, so the next block has more input channels. Its output gives the final
landmarks:

.. code-block:: python

    second_block = GraphConvBlock(16 + 64 + 2, 16, layer)
    output_layer = torch.nn.Linear(16, 2)

    graph = second_block(graph)
    graph.coords = output_layer(graph.x) * 128  # (64, 2)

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
        n_nodes: int = 32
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
            self.n_nodes = cfg.n_nodes
            self.register_buffer("edge_index", contour_edges(cfg.n_nodes))
            self.to_nodes = torch.nn.Linear(cfg.latent_channels, cfg.n_nodes * c)

            # Step 3
            norm_cfg = LayerConfig("LayerNorm", {"mode": "node"})
            layer = GraphConvBlock.Config(conv_cfg=cfg.conv_cfg, norm_cfg=norm_cfg)
            self.first_block = GraphConvBlock(c, c, layer)
            self.first_coords = torch.nn.Linear(c, 2)

            # Step 4
            self.second_block = GraphConvBlock(c + cfg.filters[-1] + 2, c, layer)
            self.output_layer = torch.nn.Linear(c, 2)

        def forward(self, image):
            # Step 1
            levels = self.encoder(image)
            latent = self.to_latent(levels[-1].flatten(1))

            # Step 2
            template = Data(edge_index=self.edge_index, num_nodes=self.n_nodes)
            graph = Batch.from_data_list([template] * len(image))
            graph.x = self.to_nodes(latent).view(-1, self.node_channels)

            # Step 3
            graph = self.first_block(graph)
            graph.coords = self.first_coords(graph.x) * self.image_size
            features = sample_image(levels[-1], graph, self.image_shape)
            graph.x = torch.cat([graph.x, features, graph.coords / self.image_size], dim=1)

            # Step 4
            graph = self.second_block(graph)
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

* It finds landmarks on several contours, such as two lungs and the heart.
* The first graph has half of the landmarks. The other nodes are added between them, and the model then reads the image again at a finer
  level.
* The latent vector is random during training, as in a variational autoencoder. The graph holds ``latent_mean`` and
  ``latent_log_var`` for its loss.
* ``return_intermediate_graphs=True`` returns the earlier graphs as well, to put a loss on each.
* Image features are averaged in a window around every node.
* The encoder and the graph have more layers.

.. code-block:: python

    from im2sim.hybrid import HybridGNet

    model = HybridGNet(image_shape=(128, 128), cfg=HybridGNet.Config(contours=[20, 12]))
    graph = model(image)
