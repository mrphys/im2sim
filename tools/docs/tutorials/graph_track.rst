Graph models
============

Predicting simulation results on a mesh with the networks in :mod:`im2sim.gnn`. No images are involved. Each tutorial builds on the one before.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - What it covers
      - im2sim parts
    * - :doc:`Mesh to graph <mesh_to_graph>`
      - Converting a labelled mesh to a graph with structures and node features, and batching
      - :func:`~im2sim.mesh_ops.get_edges`, :func:`~im2sim.mesh_ops.get_structure_ids`
    * - :doc:`Train a graph network <first_graph_network>`
      - Training on simulation results with scaled targets, and the limits of a network without virtual nodes
      - :class:`~im2sim.gnn.SimpleGNN`, :class:`~im2sim.data.Pipeline`
    * - :doc:`Mesh to FEM <synthetic_3_mesh2fem>`
      - Displacement and stress, with one virtual node per structure
      - :class:`~im2sim.gnn.VirtualNodeGNN`
    * - :doc:`Mesh to CFD <synthetic_4_mesh2cfd>`
      - Velocity and pressure, with the inlet velocity as an input
      - :class:`~im2sim.gnn.VirtualNodeGNN`

:doc:`The overview <index>` has the time, resources and files you need.

.. toctree::
   :hidden:

   Mesh to graph <mesh_to_graph>
   Train a graph network <first_graph_network>
   Mesh to FEM <synthetic_3_mesh2fem>
   Mesh to CFD <synthetic_4_mesh2cfd>
