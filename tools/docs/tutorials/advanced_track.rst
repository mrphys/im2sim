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

:doc:`The overview <index>` has the time, resources and files you need.

.. toctree::
   :hidden:

   Build your own hybrid model <custom_hybrid_model>
   Test a graph network with im2sim.lab <why_does_it_fail>
