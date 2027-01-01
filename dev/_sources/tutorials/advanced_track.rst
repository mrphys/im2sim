Advanced
========

Building your own models from im2sim parts, and testing graph networks before training.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - What it covers
      - im2sim parts
    * - :doc:`Build your own hybrid model <custom_hybrid_model>`
      - A model that creates its own graph, with a config that can be saved and loaded
      - :func:`~im2sim.hybrid.sample_image`, :class:`~im2sim.gnn.GraphConvBlock`
    * - :doc:`Test a graph network with im2sim.lab <why_does_it_fail>`
      - Experiments on how far information travels through a graph network, without a dataset
      - :mod:`im2sim.lab`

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
    * - :doc:`Build your own hybrid model <custom_hybrid_model>`
      - none
      - about 2 min
      - **about 3 min**
      - about 1 GB
    * - :doc:`Test a graph network with im2sim.lab <why_does_it_fail>`
      - none
      - 2 min
      - **2 min**
      - about 1 GB

The times are for running all cells on four CPU cores (AMD Threadripper 3960X). Those with "about" are estimates.

:doc:`The overview <index>` explains how to run the notebooks, and has the files you need.

.. toctree::
   :hidden:

   Build your own hybrid model <custom_hybrid_model>
   Test a graph network with im2sim.lab <why_does_it_fail>
