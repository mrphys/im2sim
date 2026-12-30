im2sim.graph
============

.. automodule:: im2sim.graph

Classes
-------

.. autosummary::
    :toctree: graph
    :template: graph/class.rst
    :nosignatures:

    AspectRatioLoss
    CapAlignmentLoss
    ChamferLoss
    ChannelDropout
    DefaultGraphNorm
    DirectionalBlock
    DirectionalConv
    EdgeDropout
    EdgeLengthDeviationLoss
    GraphActivation
    GraphContext
    GraphConvBlock
    GraphConvBlockConfig
    GraphDropout
    GraphECA
    GraphPredictor
    GraphSE
    InversionLoss
    KnnFeatureLoss
    LayerConfig
    LocalBlock
    NodeDropout
    PerpendicularCapLoss
    SimpleGNN
    SimpleGNNConfig
    SmoothDisplacementLoss
    SparseOps
    StructVN
    StructVNConfig
    StructVirtualNode

Functions
---------

.. autosummary::
    :toctree: graph
    :template: graph/function.rst
    :nosignatures:

    

Guide
=====

Everything for models that work on graphs and meshes: networks, their configs, layers and losses. Graphs are
``torch_geometric.data.Data`` objects with node features in ``graph.x`` and edges in ``graph.edge_index``. Mesh losses
and :class:`StructVN` also need the position of every node, in ``graph.coords``.

.. code-block:: python

    from im2sim.graph import SimpleGNN

    cfg = SimpleGNN.Config(n_blocks=2, block_cfg=SimpleGNN.BlockConfig(depth=2, hidden_channels=64))
    model = SimpleGNN(in_channels=32, out_channels=4, cfg=cfg)

    out_graph = model(graph)  # a new graph, with out_graph.x: [N, 4]

The configs come with the models: ``SimpleGNN.Config`` is ``SimpleGNNConfig``, ``SimpleGNN.BlockConfig`` is
``GraphConvBlockConfig``, and ``LayerConfig`` names one layer and its arguments.

Choosing a network
------------------

* :class:`SimpleGNN` is a stack of graph convolutions. Information moves one edge per layer.
* :class:`StructVN` also has one virtual node for each structure of a mesh, such as the wall or the inlet, so
  that information crosses the whole mesh in a few layers. Name the graph attributes that hold the nodes of each
  structure:

.. code-block:: python

    from im2sim.graph import StructVN

    cfg = StructVN.Config(structure_attrs=["wall_index", "inlet_index"], hidden_channels=32)
    model = StructVN(in_channels=32, out_channels=4, cfg=cfg)

Attributes with node indices need ``index`` in their name, so that they stay correct when graphs are batched.
:doc:`mesh_ops` creates them for you.

.. warning::

    :class:`StructVN` can stop learning if the learning rate is too high. The loss then stays at the same value from an early
    epoch on, because the output layer gets only zeros. Start with a learning rate of ``1e-3``, also as the peak of a
    schedule. In our tests, some runs with ``2e-3`` got stuck. If yours does, lower the learning rate and start again:
    training further does not help.

Choosing what is predicted
--------------------------

The networks above replace ``graph.x``. :class:`GraphPredictor` runs a network and writes its prediction somewhere
else. It works with im2sim networks, PyTorch Geometric networks and your own:

.. code-block:: python

    import torch_geometric.nn as gnn
    from im2sim.graph import GraphPredictor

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

Where is it written? (``predict_channels``, ``include_ids``, ``exclude_ids``)
    Only some channels, or only some nodes. ``include_ids`` and ``exclude_ids`` name graph attributes that hold node
    indices.

.. figure:: graph/diagrams/node_channel_selection.svg
   :alt: An 8-node by 3-channel velocity feature in which only rows for inlet and outlet nodes
         and columns 0 and 2 are written from a 2-channel output of the network.

.. code-block:: python

    # Correct only the x and z velocity of the inlet and outlet nodes.
    model = GraphPredictor(
        graph_model=SimpleGNN(in_channels=32 + 2, out_channels=2),
        in_channels=32,
        out_channels=2,
        predict="velocity",
        mode="add",
        predict_channels=[0, 2],
        include_ids=["inlet_index", "outlet_index"],
    )

The selection limits only what is written. The network still runs on every node.

**Moving the nodes.** With ``predict="coords"``, the coordinates are an input of the network. They can be much larger
than the other features, so by default they are divided by the largest absolute coordinate of each graph, and the
prediction is scaled back. ``coord_scale`` changes this. With ``mode="add"`` the output layer of :class:`SimpleGNN` and
:class:`StructVN` starts at zero, so that training begins exactly at the input mesh. ``zero_init=False`` switches this off.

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

    from im2sim.graph import GraphConvBlock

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
    from im2sim.graph import GraphConvBlockConfig, LayerConfig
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

Every loss is called as ``loss(target_graph, predicted_graph)``. In a batch, each graph counts the same.

.. list-table::
    :header-rows: 1
    :widths: 26 34 40

    * - Prediction
      - Loss
      - Main consideration
    * - Field, same nodes
      - any PyTorch loss, on the attribute
      - nodes must correspond
    * - Field, different nodes
      - ``KnnFeatureLoss``
      - both graphs in the same coordinate system
    * - Node positions
      - ``ChamferLoss``
      - measures position only, not mesh quality
    * - Mesh deformation
      - ``ChamferLoss`` + mesh quality losses
      - balance accuracy against element quality

Fields on graphs
~~~~~~~~~~~~~~~~

``KnnFeatureLoss`` compares node features on two graphs whose nodes do not correspond, for
example a predicted pressure field on a deformed mesh against a simulation on the true mesh.

.. figure:: graph/diagrams/knn_feature_loss.svg
   :alt: Target and predicted nodes at different positions. For one predicted node, the three
         nearest target nodes are interpolated with inverse squared distance weights and
         compared with the predicted value.

.. code-block:: python

    from im2sim.graph import KnnFeatureLoss

    loss_fn = KnnFeatureLoss(mode="l1", k=3, attr="pressure")
    loss = loss_fn(target_graph, prediction_graph)

Both graphs need ``coords`` and the ``attr`` attribute, in the same coordinate system.
``channels`` restricts the comparison to some channels. Small ``k`` keeps the
interpolation local, and larger ``k`` smooths it. With batched graphs, neighbours are searched
only within the same sample. The loss is the mean over the graphs, so every graph counts the same.

Point positions
~~~~~~~~~~~~~~~

``ChamferLoss`` measures how close two point sets are without matching points one-to-one. The
two sets may have different sizes.

.. figure:: graph/diagrams/chamfer.svg
   :alt: Left: each target point with an arrow to its nearest predicted point. Right: each
         predicted point with an arrow to its nearest target point. The loss is the sum of the two
         mean arrow lengths.

.. code-block:: python

    from im2sim.graph import ChamferLoss

    loss_fn = ChamferLoss()                       # all nodes
    wall_fn = ChamferLoss(id_attr="wall_index")    # only the wall nodes on both sides
    loss = loss_fn(target_graph, prediction_graph)

Both directions are needed. The target-to-prediction term alone is low when every target point
has a nearby prediction, even if extra predicted points are scattered elsewhere. The other term
alone is low when predictions sit on the target but leave parts of it uncovered. In a batch, the loss is
computed for each graph and averaged, so every graph counts the same.

Chamfer says nothing about the elements between the nodes. A mesh can match the target surface
closely and still contain slivers or inverted tetrahedra. For mesh models, pair it with quality
losses.

Mesh quality
~~~~~~~~~~~~

.. figure:: graph/diagrams/mesh_quality.svg
   :alt: Four panels with a lower-loss and a higher-loss example each: an even versus uneven
         triangle strip, an equilateral versus sliver triangle, a flat cap with parallel normals
         versus a warped cap, and a correctly oriented versus inverted element.

.. list-table::
    :header-rows: 1
    :widths: 26 30 44

    * - Loss
      - Needs on the graph
      - Measures
    * - ``EdgeLengthDeviationLoss``
      - ``coords``, ``edge_index``
      - std / mean of all edge lengths
    * - ``AspectRatioLoss(cell_attr)``
      - ``coords``, tetrahedra ``[4, M]``
      - mean over tetrahedra of longest edge / mean edge (1 for a regular tetrahedron)
    * - ``CapAlignmentLoss(face_attr)``
      - ``coords``, triangles ``[3, M]``
      - spread of the unit face normals, and their difference from the target
    * - ``PerpendicularCapLoss(cap_attr, wall_attr, template)``
      - ``coords``
      - mean of ``1 - cos²`` of the angle between a cap and the direction of the vessel
    * - ``InversionLoss(cell_attr, template)``
      - ``coords``
      - mean of ``max(0, min_fraction - V / V_template)`` over signed tetrahedron volumes ``V``
    * - ``SmoothDisplacementLoss(template)``
      - ``coords``
      - squared difference between the displacement of a node and the mean of its neighbours

``cell_attr``, ``face_attr``, ``cap_attr`` and ``wall_attr`` name the graph attribute that holds the connectivity, such as the
``*_cell_index`` attributes created by :doc:`mesh_ops`.

The last three take a **template**, and compare the prediction with it node by node. The predicted meshes must have the nodes of
the template, in the same order. The cells and edges come from the template, so the predicted graphs only need ``coords``.
A batch can hold any number of them.

Keeping an inlet or outlet flat
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A simulation applies its boundary conditions at the caps, so they should be flat and face the right way. Two losses do
this. They differ in what they compare the cap with:

.. list-table::
    :header-rows: 1
    :widths: 40 30 30

    * -
      - ``CapAlignmentLoss``
      - ``PerpendicularCapLoss``
    * - Compares the cap with
      - the cap of the **target mesh**
      - the **wall next to it**, in the same predicted mesh
    * - Needs a target mesh
      - yes
      - no, so it also works if you only have masks
    * - The cap bulges
      - penalised
      - penalised
    * - The cap is flat, but cut at an angle
      - penalised. **Not** with ``supervised=False``, which only checks that it is flat
      - penalised
    * - The whole vessel points another way than the target
      - penalised
      - not penalised
    * - The true cap is not perpendicular to the vessel
      - follows the target
      - pulls it away from the truth, so do not use it

Neither is for a curved wall: both pull the faces towards a flat surface. ``PerpendicularCapLoss`` needs a wall that
surrounds the cap like a tube, and one loss for each cap.

Supervised and unsupervised
~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``supervised=False``, ``EdgeLengthDeviationLoss``, ``AspectRatioLoss`` and ``CapAlignmentLoss`` ignore the target and return the measure for
the prediction alone. Pass ``None`` as the target. With ``supervised=True``, the default:

* ``EdgeLengthDeviationLoss`` and ``AspectRatioLoss`` return
  ``relu(measure(pred) - measure(target))²``. The prediction is penalised only for being **worse**
  than the target, never for being better.
* ``CapAlignmentLoss`` adds the distance between the mean face normals of the two meshes to the
  prediction's own spread.

They are computed for each graph and averaged over the batch, so every graph counts equally, whatever its size.

``InversionLoss`` compares each tetrahedron with the same one in the template, so both must use the same units. A
tetrahedron is penalised once it has less than ``min_fraction`` (default ``0.1``) of its template volume.

``SmoothDisplacementLoss`` smooths the **displacement**, not the mesh, so it does not flatten the shape that the template has.
It moves the nodes inside a mesh along with the surface, about which ``ChamferLoss`` on the surface says nothing.

The three losses with a template are always unsupervised, and ``ChamferLoss`` is always supervised.

Combining losses
~~~~~~~~~~~~~~~~

For a model that deforms a template mesh, a typical objective has a term for where the mesh is
and terms for what it looks like:

.. code-block:: python

    from im2sim.graph import ChamferLoss, InversionLoss, PerpendicularCapLoss, SmoothDisplacementLoss

    chamfer = ChamferLoss(id_attr="surface_index")
    smooth = SmoothDisplacementLoss(template_graph)
    inversion = InversionLoss("volume_cell_index", template_graph)
    inlet = PerpendicularCapLoss("inlet_cell_index", "wall_cell_index", template_graph)

    loss = (
        chamfer(target_graph, prediction_graph)
        + smooth(None, prediction_graph)
        + 200 * inversion(None, prediction_graph)
        + 10 * inlet(None, prediction_graph)
    )

The weights trade accuracy against element quality and are part of the training configuration.
Too little regularisation leaves inverted or degenerate elements that break later simulation.
Too much stops the mesh from reaching the target.

Saving and loading
------------------

Save the weights with ``state_dict`` and the architecture with the config:

.. code-block:: python

    torch.save(model.state_dict(), "gnn.pt")
    cfg.save("gnn.json")

    cfg = StructVN.Config.load("gnn.json")
    model = StructVN(in_channels=32, out_channels=4, cfg=cfg)
    model.load_state_dict(torch.load("gnn.pt"))

