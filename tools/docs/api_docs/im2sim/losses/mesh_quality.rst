Mesh quality
============

.. currentmodule:: im2sim.losses

.. autosummary::
    :toctree: .
    :template: losses/class.rst
    :nosignatures:

    AspectRatioLoss
    CapAlignmentLoss
    EdgeLengthDeviationLoss
    InversionLoss
    PerpendicularCapLoss
    SmoothDisplacementLoss

Guide
=====

These losses look at the elements of a mesh, not at where it is. Use them together with a loss for the position, such as
:doc:`ChamferLoss <points_and_fields>`.

.. figure:: diagrams/mesh_quality.svg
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
``*_cell_index`` attributes created by :doc:`../mesh_ops`.

The last three take a **template**, and compare the prediction with it node by node. The predicted meshes must have the nodes of
the template, in the same order. The cells and edges come from the template, so the predicted graphs only need ``coords``.
A batch can hold any number of them.

Keeping an inlet or outlet flat
-------------------------------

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
---------------------------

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
----------------

For a model that deforms a template mesh, a typical objective has a term for where the mesh is
and terms for what it looks like:

.. code-block:: python

    from im2sim.losses import (
        ChamferLoss,
        InversionLoss,
        PerpendicularCapLoss,
        SmoothDisplacementLoss,
    )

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

