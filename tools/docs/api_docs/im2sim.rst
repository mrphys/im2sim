
im2sim
=========

.. automodule:: im2sim

Modules
-------

.. list-table::
    :header-rows: 1

    * - Module
      - Description
    * - :py:mod:`im2sim.cnn`
      - Image models, with their configs and layers.
    * - :py:mod:`im2sim.gnn`
      - Graph and mesh models, with their configs and layers.
    * - :py:mod:`im2sim.hybrid`
      - Models that predict on a graph from an image.
    * - :py:mod:`im2sim.losses`
      - All losses, by what they are for: segmentation, images, points and fields, and meshes.
    * - :py:mod:`im2sim.data`
      - Datasets, pipelines and data loading.
    * - :py:mod:`im2sim.transforms`
      - Transforms that prepare the data, and augmentations for training.
    * - :py:mod:`im2sim.mesh_ops`
      - Mesh operations for 3D data processing and manipulation.
    * - :py:mod:`im2sim.plot`
      - Plotting utilities for visualising point clouds, meshes, graphs and volumes.
    * - :py:mod:`im2sim.lab`
      - Controlled experiments for testing what a graph neural network can and cannot do.
    * - :py:mod:`im2sim.utils`
      - Internal utilities, such as the layer registries.
