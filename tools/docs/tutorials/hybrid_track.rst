Hybrid models
=============

Predicting a mesh, or simulation results, from an image with the models in :mod:`im2sim.hybrid`, which join an image network and a
graph network. The two kinds of network are introduced in :doc:`synthetic_1_im2mask` and :doc:`first_graph_network`.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - What it covers
      - im2sim parts
    * - :doc:`Image to mesh <synthetic_2_im2mesh>`
      - Deforming a template mesh to fit an image, with masks as training data
      - :class:`~im2sim.hybrid.HybridModel`, :class:`~im2sim.losses.ChamferLoss`
    * - :doc:`Better meshes <better_meshes>`
      - Mesh losses for the elements and the ends, tested in a FEM simulation
      - :class:`~im2sim.losses.InversionLoss`, :class:`~im2sim.losses.SmoothDisplacementLoss`, :class:`~im2sim.losses.PerpendicularCapLoss`
    * - :doc:`Image to flow <image_to_flow>`
      - Shape and flow from one two-stage model, and from a chain of two models
      - :class:`~im2sim.hybrid.HybridModel`, :class:`~im2sim.gnn.VirtualNodeGNN`

:doc:`The overview <index>` has the time, resources and files you need.

.. toctree::
   :hidden:

   Image to mesh <synthetic_2_im2mesh>
   Better meshes <better_meshes>
   Image to flow <image_to_flow>
