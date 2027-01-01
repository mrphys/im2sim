im2sim.gnn
==========

.. automodule:: im2sim.gnn

Classes
-------

.. autosummary::
    :toctree: gnn
    :template: gnn/class.rst
    :nosignatures:

    ChannelDropout
    DefaultGraphNorm
    DirectionalBlock
    DirectionalConv
    EdgeDropout
    GraphActivation
    GraphContext
    GraphConvBlock
    GraphConvBlockConfig
    GraphDropout
    GraphECA
    GraphPredictor
    GraphSE
    LayerConfig
    LocalBlock
    NodeDropout
    SimpleGNN
    SimpleGNNConfig
    SparseOps
    StructureVirtualNode
    VirtualNodeGNN
    VirtualNodeGNNConfig

Functions
---------

.. autosummary::
    :toctree: gnn
    :template: gnn/function.rst
    :nosignatures:

    

Guide
=====

Networks that work on graphs and meshes, for tasks such as predicting simulation results. Graphs are
``torch_geometric.data.Data`` objects with node features in ``graph.x`` and edges in ``graph.edge_index``. Mesh losses
and :class:`VirtualNodeGNN` also need the position of every node, in ``graph.coords``.

.. code-block:: python

    from im2sim.gnn import SimpleGNN

    cfg = SimpleGNN.Config(n_blocks=2, block_cfg=SimpleGNN.BlockConfig(depth=2, hidden_channels=64))
    model = SimpleGNN(in_channels=32, out_channels=4, cfg=cfg)

    out_graph = model(graph)  # a new graph, with out_graph.x: [N, 4]

The configs come with the models: ``SimpleGNN.Config`` is ``SimpleGNNConfig``, ``SimpleGNN.BlockConfig`` is
``GraphConvBlockConfig``, and ``LayerConfig`` names one layer and its arguments.

Choosing a network
------------------

* :class:`SimpleGNN` is a stack of graph convolutions. Information moves one edge per layer.
* :class:`VirtualNodeGNN` also has one virtual node for each structure of a mesh, such as the wall or the inlet, so
  that information crosses the whole mesh in a few layers. Name the graph attributes that hold the nodes of each
  structure:

.. code-block:: python

    from im2sim.gnn import VirtualNodeGNN

    cfg = VirtualNodeGNN.Config(structure_attrs=["wall_index", "inlet_index"], hidden_channels=32)
    model = VirtualNodeGNN(in_channels=32, out_channels=4, cfg=cfg)

Attributes with node indices need ``index`` in their name, so that they stay correct when graphs are batched.
:doc:`mesh_ops` creates them for you.

.. warning::

    :class:`VirtualNodeGNN` can stop learning if the learning rate is too high. The loss then stays at the same value from an early
    epoch on, because the output layer gets only zeros. Start with a learning rate of ``1e-3``, also as the peak of a
    schedule. In our tests, some runs with ``2e-3`` got stuck. If yours does, lower the learning rate and start again:
    training further does not help.

Choosing what is predicted
--------------------------

The networks above replace ``graph.x``. :class:`GraphPredictor` runs a network and writes its prediction somewhere
else. It works with im2sim networks, PyTorch Geometric networks and your own:

.. code-block:: python

    import torch_geometric.nn as gnn
    from im2sim.gnn import GraphPredictor

    model = GraphPredictor(
        graph_model=gnn.GraphSAGE(32, 64, num_layers=3, out_channels=1),
        in_channels=32,
        out_channels=1,
        predict="pressure",
    )
    out_graph = model(graph)  # out_graph.pressure: [N, 1], out_graph.x is unchanged

What is predicted? (``predict``)
    The name of the graph attribute. It is created if it does not exist.

How is it written? (``mode``)
    ``"replace"``, the default, writes the prediction. ``"add"`` adds it to the current values, so the network
    learns a correction or a displacement. The current values are then also an input, which needs
    ``out_channels`` more input channels in the network. Build it with ``in_channels=-1`` to have the size worked
    out, if it is a PyTorch Geometric network.

Where is it written? (``include_ids``, ``exclude_ids``, ``predict_channels``)
    To every node and channel, unless you choose some of them.

For example, this model only changes the x and z velocity, and only at the inlet and outlet:

.. figure:: gnn/diagrams/node_channel_selection.svg
   :alt: A mesh with the nodes at both ends in red, and a table of velocities with the x and z columns in red for these nodes.

   Left: the chosen nodes. Right: the velocity, with one row per node. Only the red values change.

.. code-block:: python

    model = GraphPredictor(
        graph_model=SimpleGNN(in_channels=32 + 2, out_channels=2),
        in_channels=32,
        out_channels=2,
        predict="velocity",
        mode="add",
        include_ids=["inlet_index", "outlet_index"],
        predict_channels=[0, 2],
    )

The network has 2 more input channels because ``mode="add"`` also reads the current values.

``include_ids`` names the graph attributes that list the nodes to change. ``exclude_ids`` does the opposite: it lists the nodes
to leave alone. The network still runs on the whole graph, so the chosen nodes also get information from the others.

**Moving the nodes.** With ``predict="coords"``, the coordinates are an input of the network. They can be much larger
than the other features, so by default they are divided by the largest absolute coordinate of each graph, and the
prediction is scaled back. ``coord_scale`` changes this. With ``mode="add"`` the output layer of :class:`SimpleGNN` and
:class:`VirtualNodeGNN` starts at zero, so that training begins exactly at the input mesh. ``zero_init=False`` switches this off.

**Several attributes.** Use a dictionary with their channels instead of ``out_channels``:

.. code-block:: python

    model = GraphPredictor(
        graph_model=SimpleGNN(in_channels=32, out_channels=4),
        in_channels=32,
        predict={"pressure": 1, "velocity": 3},
    )

``mode`` can then also be a dictionary, such as ``{"pressure": "replace", "velocity": "add"}``.

Blocks and layers
-----------------

:class:`GraphConvBlock` is a stack of ``depth`` layers, each a convolution, normalisation, dropout, attention and an
activation. It takes and returns a graph, replaces ``graph.x``, and keeps every other attribute:

.. code-block:: python

    from im2sim.gnn import GraphConvBlock

    cfg = GraphConvBlock.Config(
        depth=2,
        hidden_channels=64,
        conv_cfg=GraphConvBlock.LayerConfig(name="GATConv", kwargs={"heads": 1}),
    )

    block = GraphConvBlock(in_channels=16, out_channels=32, cfg=cfg)
    out_graph = block(graph)  # out_graph.x: [N, 32]

* Any ``torch_geometric.nn`` layer whose name contains ``Conv``, ``Pool``, ``Norm`` or ``Dropout`` can be used by name.
  It gets the graph attributes that it asks for. Layers that return more than one tensor are not supported.
* The activation follows every layer, including the last. For an output block, use ``activation=None``.
* ``hidden_channels`` is the width between the layers. It defaults to ``in_channels``.
* Presets such as ``add_se()`` and ``add_input_residual()`` change the config in place. Use ``inplace=False`` for a copy,
  or ``mod(depth=4)`` for a copy with other settings.
* ``residual_connections={3: [0, 1]}`` adds the input (``0``) and the output of layer 1 to the output of layer 3.
  ``residual_type`` can be ``"add"``, ``"concat"``, ``"multiply"`` or ``"average"``.

Your own layer
~~~~~~~~~~~~~~

Register a module under a name and it can be used in any config. A graph layer must take and
return a graph:

.. code-block:: python

    import torch
    from im2sim.gnn import GraphConvBlockConfig, LayerConfig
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

Losses
------

The losses are in :doc:`losses`. For graphs, see :doc:`losses/points_and_fields` and :doc:`losses/mesh_quality`.

Saving and loading
------------------

Save the weights with ``state_dict`` and the architecture with the config:

.. code-block:: python

    torch.save(model.state_dict(), "gnn.pt")
    cfg.save("gnn.json")

    cfg = VirtualNodeGNN.Config.load("gnn.json")
    model = VirtualNodeGNN(in_channels=32, out_channels=4, cfg=cfg)
    model.load_state_dict(torch.load("gnn.pt"))

