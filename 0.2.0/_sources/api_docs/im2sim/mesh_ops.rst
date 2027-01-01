im2sim.mesh_ops
===============

.. automodule:: im2sim.mesh_ops

Classes
-------

.. autosummary::
    :toctree: mesh_ops
    :template: mesh_ops/class.rst
    :nosignatures:

    

Functions
---------

.. autosummary::
    :toctree: mesh_ops
    :template: mesh_ops/function.rst
    :nosignatures:

    cluster_pool
    compute_edge_lengths
    count_inverted
    get_edges
    get_edges_surf
    get_edges_tet
    get_node_features
    get_structure_cells
    get_structure_edges
    get_structure_ids
    hard_threshold
    make_padded_batch
    mask_to_points
    rasterize
    set_attrs
    soft_threshold
    structure_flags
    surface_distance

Guide
=====

``mesh_ops`` converts PyVista meshes into PyTorch Geometric graphs and provides small mesh
utilities used by the losses and models.

.. note::

    ``mesh_ops`` needs the optional ``mesh`` dependencies (see the installation instructions on
    :doc:`/index`). It is not imported by ``import im2sim``, so import it explicitly:

    .. code-block:: python

        import im2sim.mesh_ops as M     # works

        import im2sim
        im2sim.mesh_ops.get_edges_tet   # AttributeError unless im2sim.mesh_ops was imported

From a PyVista mesh to a graph
------------------------------

.. figure:: mesh_ops/diagrams/mesh_to_graph.svg
   :alt: A mesh of triangles, and the same mesh as a graph of nodes and edges. The nodes at the inlet, wall and outlet have
         different colours.

   The corners of the cells become nodes, and their sides become edges. The colours show the structures: inlet (green), wall
   (blue) and outlet (orange).

Each part of the mesh becomes an attribute of the graph:

.. list-table::
    :header-rows: 1
    :widths: 32 30 38

    * - In the mesh
      - Function
      - In the graph
    * - Points
      - (none needed)
      - ``coords``: the position of every node
    * - Cells
      - ``get_edges_tet``
      - ``edge_index``: which nodes are connected
    * - ``CellEntityIds``, a number for each cell that says which structure it is in
      - ``get_structure_ids``
      - ``wall_index``, ``inlet_index``, ...: the nodes of each structure
    * - The same
      - ``get_structure_cells``
      - ``wall_cell_index``, ``inlet_cell_index``, ...: the cells of each structure
    * - Point data, such as the pressure
      - ``get_node_features``
      - any name you like: the values at every node

In code, for a mesh saved as ``.vtu``:

.. code-block:: python

    import pyvista as pv
    import torch
    from torch_geometric.data import Data

    import im2sim.mesh_ops as M

    mesh = pv.read("example_mesh.vtu")

    data = Data()
    data.coords = torch.from_numpy(mesh.points).float()
    data.edge_index = M.get_edges_tet(mesh)

    # Map CellEntityIds to structure names.
    names = {1: "wall", 2: "inlet", 3: "outlet"}

    # Node indices per structure: data.wall_index, data.inlet_index, data.outlet_index
    M.set_attrs(data, M.get_structure_ids(mesh, names))

    # Cell connectivity per structure, [3, M] for triangles:
    # data.wall_cell_index, data.inlet_cell_index, data.outlet_cell_index
    M.set_attrs(data, M.get_structure_cells(mesh, names))

    # Node features [N, F], one column per scalar point-data array.
    data.cfd = M.get_node_features(mesh, ["pressure", "velocity_x", "velocity_y", "velocity_z"])

Points to watch:

* ``get_edges_tet`` takes its edges from the cells with ``CellEntityIds == 0``, which is
  where tetrahedral meshers usually put the volume. For surface meshes without entity ids, such
  as ``.vtk`` surfaces, use ``get_edges_surf``.
* ``get_structure_cells`` raises an error if an id in ``names`` does not occur in the mesh.
* ``get_node_features`` expects one **scalar** array per name. Split vector fields into
  components first.

The attributes these functions produce are the inputs used elsewhere in ``im2sim``:

* ``coords`` is read by ``TrilinearProjection``, ``MaskRasterizer`` and every graph loss.
* ``*_index`` attributes can be passed as ``include_ids`` / ``exclude_ids`` to the graph decoder
  (see :doc:`gnn`), or as ``id_attr`` to ``ChamferLoss``.
* ``*_cell_index`` attributes can be passed as ``cell_attr`` / ``face_attr`` to the mesh quality
  losses (see :doc:`losses/mesh_quality`).

Preparing inputs and targets
----------------------------

``structure_flags``
    Tells a network which structure each node belongs to: one column per structure, with 1 inside it and 0 outside.
``mask_to_points``
    Points on the surface of a segmentation mask, to train a mesh model with ``ChamferLoss`` if you have no true meshes. They
    lie halfway between the voxels inside and outside. The centres of the outer voxels would make every shape half a voxel too
    thin on each side.

.. code-block:: python

    ids = M.get_structure_ids(mesh, names)
    flags = M.structure_flags(ids, ["wall", "inlet", "outlet"], n_nodes=mesh.n_points)
    data.x = torch.cat([data.coords, flags], dim=1)

    points = M.mask_to_points(mask, voxel_size=0.8)  # [n_points, 3]

Measuring a predicted mesh
--------------------------

``surface_distance``
    Mean distance from points, such as the predicted surface nodes, to the surface of the true mesh.
``count_inverted``
    Number of tetrahedra that are flat or inside out. A simulation needs a mesh without any.

.. code-block:: python

    distance = M.surface_distance(prediction.coords[surface_index], true_mesh)
    n_bad = M.count_inverted(prediction.coords, template_graph.volume_cell_index)

Other utilities
---------------

``get_structure_edges``
    Edge indices per structure, like ``get_structure_ids`` but returning ``*_edge_index``.
``compute_edge_lengths``
    Euclidean length of each edge in an ``edge_index``.
``make_padded_batch``
    Converts concatenated batched nodes into a padded ``[B, max_nodes, C]`` tensor and a mask.
``cluster_pool``
    Coarsens a mesh graph with Graclus clustering, weighted by inverse edge length.
``rasterize``
    Distance from every voxel centre of a grid to the nearest point of a point cloud.
    Voxel ``i`` is centred at ``i * voxel_size``, as in the rasterizers in :doc:`hybrid`.
``hard_threshold``, ``soft_threshold``
    Turn such a distance map into a mask: a step, or a differentiable sigmoid.

