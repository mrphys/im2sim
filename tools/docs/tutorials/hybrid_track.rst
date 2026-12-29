Hybrid models
=============

These tutorials join an image model and a graph model. Do :doc:`synthetic_1_im2mask` and :doc:`first_graph_network` first, if you
have not worked with image or graph networks before.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - You learn
      - im2sim parts
    * - :doc:`Image to mesh <synthetic_2_im2mesh>`
      - To predict the mesh of a vessel from its image, by deforming a cylinder
      - :class:`~im2sim.hybrid.HybridModel`, :class:`~im2sim.graph.ChamferLoss`
    * - :doc:`Better meshes <better_meshes>`
      - To use extra losses, so that the mesh works in a simulation
      - :class:`~im2sim.graph.InversionLoss`
    * - :doc:`Image to flow <image_to_flow>`
      - To predict the shape of a vessel and its blood flow, with one model and with a chain of two
      - :class:`~im2sim.hybrid.HybridModel`, :class:`~im2sim.graph.StructVN`


:doc:`The overview <index>` has the time, resources and files you need.

.. toctree::
   :hidden:

   Image to mesh <synthetic_2_im2mesh>
   Better meshes <better_meshes>
   Image to flow <image_to_flow>
