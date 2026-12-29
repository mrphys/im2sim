Graph models
============

These tutorials only use meshes. Start here if you want to predict values on a mesh, such as the result of a simulation.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - You learn
      - im2sim parts
    * - :doc:`Mesh to graph <mesh_to_graph>`
      - To turn a mesh into nodes, edges and features, and to put several meshes in one batch
      - :func:`~im2sim.mesh_ops.get_edges`, :func:`~im2sim.mesh_ops.get_structure_ids`
    * - :doc:`Your first graph network <first_graph_network>`
      - To train on simulations with data loaders and transforms, and what a network of neighbours cannot do
      - :class:`~im2sim.graph.SimpleGNN`, :class:`~im2sim.data.Pipeline`
    * - :doc:`Mesh to FEM <synthetic_3_mesh2fem>`
      - To predict displacement and stress, and to pass information across the whole mesh
      - :class:`~im2sim.graph.StructVN`
    * - :doc:`Mesh to CFD <synthetic_4_mesh2cfd>`
      - To predict velocity and pressure, and to give the network a boundary condition
      - :class:`~im2sim.graph.StructVN`

Do them in this order.

:doc:`The overview <index>` has the time, resources and files you need.

.. toctree::
   :hidden:

   Mesh to graph <mesh_to_graph>
   Your first graph network <first_graph_network>
   Mesh to FEM <synthetic_3_mesh2fem>
   Mesh to CFD <synthetic_4_mesh2cfd>
