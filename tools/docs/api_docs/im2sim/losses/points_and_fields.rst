Points and fields on graphs
===========================

.. currentmodule:: im2sim.losses

.. autosummary::
    :toctree: .
    :template: losses/class.rst
    :nosignatures:

    ChamferLoss
    KnnFeatureLoss

Guide
=====

Every loss is called as ``loss(target_graph, predicted_graph)``. If the nodes of the two graphs correspond, you do not need
these losses: use any PyTorch loss on the attribute.

Fields
------

``KnnFeatureLoss`` compares node features on two graphs whose nodes do not correspond, for
example a predicted pressure field on a deformed mesh against a simulation on the true mesh.

.. figure:: diagrams/knn_feature_loss.svg
   :alt: Target and predicted nodes at different positions. For one predicted node, the three
         nearest target nodes are interpolated with inverse squared distance weights and
         compared with the predicted value.

.. code-block:: python

    from im2sim.losses import KnnFeatureLoss

    loss_fn = KnnFeatureLoss(mode="l1", k=3, attr="pressure")
    loss = loss_fn(target_graph, prediction_graph)

Both graphs need ``coords`` and the ``attr`` attribute, in the same coordinate system.
``channels`` restricts the comparison to some channels. Small ``k`` keeps the
interpolation local, and larger ``k`` smooths it. With batched graphs, neighbours are searched
only within the same sample. The loss is the mean over the graphs, so every graph counts the same.

Point positions
---------------

``ChamferLoss`` measures how close two point sets are without matching points one-to-one. The
two sets may have different sizes.

.. figure:: diagrams/chamfer.svg
   :alt: Left: each target point with an arrow to its nearest predicted point. Right: each
         predicted point with an arrow to its nearest target point. The loss is the sum of the two
         mean arrow lengths.

.. code-block:: python

    from im2sim.losses import ChamferLoss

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

