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

``KnnFeatureLoss`` compares values on two meshes with different nodes, for example a predicted pressure on a deformed mesh with
a simulation on the true mesh.

.. figure:: diagrams/knn_feature_loss.svg
   :alt: Many round nodes in different colours, and a square node that is linked to the three nearest ones.

   One predicted node (the square) and the nodes of the target (circles). The colours show the target values.

For every predicted node, the loss

#. finds the ``k`` nearest nodes of the target (here 3);
#. averages their values, where closer nodes count more;
#. compares this average with the predicted value.

.. code-block:: python

    from im2sim.losses import KnnFeatureLoss

    loss_fn = KnnFeatureLoss(mode="l1", k=3, attr="pressure")
    loss = loss_fn(target_graph, prediction_graph)

* Both graphs need ``coords`` and the attribute to compare, in the same units.
* ``mode`` is ``"l1"`` for the absolute difference, or ``"l2"`` for the squared one.
* ``channels`` compares only some channels.
* A larger ``k`` gives a smoother target.

Point positions
---------------

``ChamferLoss`` measures how close two sets of points are. You don't need to know which point belongs to which, and the sets can
have different sizes.

.. figure:: diagrams/chamfer.svg
   :alt: Two sets of points on curves. On the left, every target point has an arrow to the nearest predicted point. On the
         right, every predicted point has an arrow to the nearest target point.

   Target points in green, predicted points in red. The loss is the average length of the green arrows plus that of the red arrows.

* The **green** arrows are long if the prediction misses a part of the target.
* The **red** arrows are long if predicted points lie away from the target.

.. code-block:: python

    from im2sim.losses import ChamferLoss

    loss_fn = ChamferLoss()                       # all nodes
    wall_fn = ChamferLoss(id_attr="wall_index")    # only the wall nodes on both sides
    loss = loss_fn(target_graph, prediction_graph)

In a batch, points are only compared within the same graph, and every graph counts the same.

``ChamferLoss`` does not look at the elements between the nodes. A mesh can fit the target well and still have flat or inverted
elements, so combine it with the :doc:`losses for mesh quality <mesh_quality>`.

