Graph models
============

Predicting simulation results on a mesh with the networks in :mod:`im2sim.gnn`. No images are involved. Each tutorial builds on the one before.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - What it covers
      - im2sim parts
    * - :doc:`Preparing mesh data for DL models <mesh_to_graph>`
      - Converting a labelled mesh to a graph with structures and node features, and batching
      - :func:`~im2sim.mesh_ops.get_edges`, :func:`~im2sim.mesh_ops.get_structure_ids`
    * - :doc:`Train a simple graph network <first_graph_network>`
      - Training on simulation results with scaled targets, and the limits of a network without virtual nodes
      - :class:`~im2sim.gnn.SimpleGNN`, :class:`~im2sim.data.Pipeline`
    * - :doc:`Mesh to FEM <synthetic_3_mesh2fem>`
      - Displacement and stress, with one virtual node per structure
      - :class:`~im2sim.gnn.VirtualNodeGNN`
    * - :doc:`Mesh to CFD <synthetic_4_mesh2cfd>`
      - Velocity and pressure, with the inlet velocity as an input
      - :class:`~im2sim.gnn.VirtualNodeGNN`

Time and resources
------------------

The notebooks run on a CPU, and use a GPU if PyTorch finds one.

.. list-table::
    :header-rows: 1
    :widths: 28 18 18 18 18

    * - Tutorial
      - Simulations
      - Training
      - Total
      - Memory
    * - :doc:`Preparing mesh data for DL models <mesh_to_graph>`
      - none
      - none
      - **a few seconds**
      - 0.6 GB
    * - :doc:`Train a simple graph network <first_graph_network>`
      - 3 min
      - 5 min
      - **8 min**
      - 0.7 GB
    * - :doc:`Mesh to FEM <synthetic_3_mesh2fem>`
      - 3 min
      - 8 min
      - **12 min**
      - 0.9 GB
    * - :doc:`Mesh to CFD <synthetic_4_mesh2cfd>`
      - 7 min
      - 11 min
      - **18 min**
      - 1.2 GB

The times are for running all cells on four CPU cores (AMD Threadripper 3960X). Those with "about" are estimates.
The tutorials share their simulations, so each one after the first is about 3 minutes shorter.

:doc:`The overview <index>` explains how to run the notebooks, and has the files you need.

.. toctree::
   :hidden:

   Preparing mesh data for DL models <mesh_to_graph>
   Train a simple graph network <first_graph_network>
   Mesh to FEM <synthetic_3_mesh2fem>
   Mesh to CFD <synthetic_4_mesh2cfd>
