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
    * - :doc:`Image to mesh segmentation <synthetic_2_im2mesh>`
      - Deforming a template mesh to fit an image, with masks as training data
      - :class:`~im2sim.hybrid.HybridModel`, :class:`~im2sim.losses.ChamferLoss`
    * - :doc:`Improve mesh quality <better_meshes>`
      - Mesh losses for the elements and the ends, tested in a FEM simulation
      - :class:`~im2sim.losses.InversionLoss`, :class:`~im2sim.losses.SmoothDisplacementLoss`, :class:`~im2sim.losses.PerpendicularCapLoss`
    * - :doc:`Image to simulation results <image_to_flow>`
      - Shape and flow from one two-stage model, and from a chain of two models
      - :class:`~im2sim.hybrid.HybridModel`, :class:`~im2sim.gnn.VirtualNodeGNN`

Time and resources
------------------

The notebooks run on a CPU, and use a GPU if PyTorch finds one. We recommend a GPU for :doc:`Image to simulation results <image_to_flow>`, which trains two larger models.

.. list-table::
    :header-rows: 1
    :widths: 28 18 18 18 18

    * - Tutorial
      - Simulations
      - Training
      - Total
      - Memory
    * - :doc:`Image to mesh segmentation <synthetic_2_im2mesh>`
      - none
      - 10 min
      - **10 min**
      - 1.3 GB
    * - :doc:`Improve mesh quality <better_meshes>`
      - 1 min
      - 10 min
      - **11 min**
      - 1.3 GB
    * - :doc:`Image to simulation results <image_to_flow>`
      - 7 min
      - about 1 hour
      - **about 1 hour** (with a GPU: 10 min)
      - about 2 GB

The times are for running all cells on four CPU cores (AMD Threadripper 3960X). Those with "about" are estimates.

:doc:`The overview <index>` explains how to run the notebooks, and has the files you need.

.. toctree::
   :hidden:

   Image to mesh segmentation <synthetic_2_im2mesh>
   Improve mesh quality <better_meshes>
   Image to simulation results <image_to_flow>
