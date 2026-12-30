Advanced
========

These tutorials are for building models that im2sim does not have yet, and for finding out why a model does not work.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - You learn
      - im2sim parts
    * - :doc:`Build your own hybrid model <custom_hybrid_model>`
      - When a setting of ``HybridModel`` is enough, and how to build and train a new model when it is not
      - :func:`~im2sim.hybrid.sample_image`, :class:`~im2sim.gnn.GraphConvBlock`
    * - :doc:`Test a graph network with im2sim.lab <why_does_it_fail>`
      - To test how far a graph network can see, before you train it
      - :mod:`im2sim.lab`


:doc:`The overview <index>` has the time, resources and files you need.

.. toctree::
   :hidden:

   Build your own hybrid model <custom_hybrid_model>
   Test a graph network with im2sim.lab <why_does_it_fail>
