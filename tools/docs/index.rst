:html_theme.sidebar_secondary.remove: true

im2sim
======

.. div:: landing-lead

   Image, graph and hybrid networks in PyTorch, for going from medical images to meshes and simulation results.

.. container:: landing-buttons

   .. button-ref:: landing-install
      :ref-type: ref
      :color: primary

      Get started

   .. button-ref:: tutorials/index
      :ref-type: doc
      :color: primary
      :outline:

      Tutorials

   .. button-ref:: api_docs/im2sim
      :ref-type: doc
      :color: primary
      :outline:

      API

   .. button-link:: https://github.com/mrphys/im2sim
      :color: primary
      :outline:

      GitHub

.. container:: landing-badges

   .. include:: ../../README.rst
      :start-after: start-badges
      :end-before: end-badges

.. grid:: 2 2 4 4
   :gutter: 4
   :class-container: landing-steps

   .. grid-item::

      .. image:: landing/step_image.png
         :alt: A slice through a noisy 3D image of a vessel with a narrowing

      **Image**

   .. grid-item::

      .. image:: landing/step_mask.png
         :alt: The same slice, with the segmented vessel in orange

      **Mask**

      :doc:`im2sim.cnn <api_docs/im2sim/cnn>`

   .. grid-item::

      .. image:: landing/step_mesh.png
         :alt: The mesh of the vessel

      **Mesh**

      :doc:`im2sim.hybrid <api_docs/im2sim/hybrid>`

   .. grid-item::

      .. image:: landing/step_flow.png
         :alt: The blood speed inside the vessel, highest in the narrowing

      **Flow**

      :doc:`im2sim.gnn <api_docs/im2sim/gnn>`

.. div:: landing-note

   One synthetic test vessel. The mask, mesh and flow are predictions of the small networks from the tutorials.

What you can do
---------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Segment and restore images
      :img-top: landing/image.png
      :img-alt: A noisy image on the left, and the output of a U-Net on the right
      :link: tutorials/image_track
      :link-type: doc

      Configurable U-Nets with presets for segmentation and reconstruction. *Shown: noise removal.*
      +++
      ``im2sim.cnn``

   .. grid-item-card:: Predict simulation results on a mesh
      :img-top: landing/graph.png
      :img-alt: Predicted stress on a vessel, highest in the narrowing
      :link: tutorials/graph_track
      :link-type: doc

      Graph networks that carry boundary conditions across the whole mesh. *Shown: von Mises stress.*
      +++
      ``im2sim.gnn``

   .. grid-item-card:: Go from an image to a mesh or flow field
      :img-top: landing/hybrid.png
      :img-alt: A slice of an image, with the predicted vessel and its blood speed on top
      :link: tutorials/hybrid_track
      :link-type: doc

      Join any image model and any graph model. *Shown: shape and blood speed from one model.*
      +++
      ``im2sim.hybrid``

   .. grid-item-card:: Test a graph network
      :img-top: landing/lab.png
      :img-alt: How far an input at the inlet has influence, for two networks. In the second, it covers the whole vessel
      :link: tutorials/why_does_it_fail
      :link-type: doc

      Short experiments that show what a network can learn. *Shown: the reach of* ``SimpleGNN`` *(top) and* ``VirtualNodeGNN``.
      +++
      ``im2sim.lab``

A hybrid model in a few lines
-----------------------------

.. code-block:: python

   from im2sim.cnn import UNet
   from im2sim.gnn import VirtualNodeGNN
   from im2sim.hybrid import HybridModel

   model = HybridModel(
       image_encoder=UNet.Config(filters=[16, 32, 64]),
       graph_model=VirtualNodeGNN.Config(structure_attrs=["inlet_index", "wall_index"]),
       image_shape=(64, 64, 64),
       input_image_channels=1,
       input_graph_channels=8,
       predict={"coords": 3, "pressure": 1},
       mode={"coords": "add", "pressure": "replace"},
   )

   out = model(image, graph)
   out.coords    # the nodes, moved to fit the image
   out.pressure  # a pressure at every node

:class:`~im2sim.hybrid.HybridModel` works out the channels between the two networks. Each part can also be your own PyTorch or
PyTorch Geometric module.

**Published models** are included, with the settings of their papers as defaults:

* :class:`~im2sim.hybrid.MeshDeformNet`: deforms template meshes to the surfaces of organs, and segments the image.
* :class:`~im2sim.hybrid.HybridGNet`: predicts landmarks on the contours of organs in 2D images.
* :class:`~im2sim.hybrid.Image2Flow`: deforms a template mesh to an image, and predicts pressure and velocity at every node.

.. _landing-install:

Install
-------

.. tab-set::

   .. tab-item:: Images and graphs

      .. code-block:: bash

         pip install im2sim

   .. tab-item:: With meshes

      Adds VTK and PyVista, to read, process and draw meshes.

      .. code-block:: bash

         pip install "im2sim[mesh]"

   .. tab-item:: With im2sim.lab

      .. code-block:: bash

         pip install "im2sim[lab]"

   .. tab-item:: Latest from GitHub

      .. code-block:: bash

         pip install git+https://github.com/mrphys/im2sim.git

To speed up graph networks, add the compiled PyTorch Geometric extensions for your version of PyTorch and CUDA by running
``im2sim-install-pyg-addons``. Then start with :doc:`the tutorials <tutorials/index>`.

Cite
----

.. code-block:: bibtex

   @software{im2sim,
     author  = {Raman, Anirudh and Muthurangu, Vivek and Montalt-Tordera, Javier},
     title   = {im2sim: a framework for ML-accelerated digital twins},
     url     = {https://github.com/mrphys/im2sim},
   }

.. toctree::
   :caption: Tutorials
   :hidden:

   Overview <tutorials/index>
   Meet the vessels <tutorials/meet_the_vessels>
   Image models <tutorials/image_track>
   Graph models <tutorials/graph_track>
   Hybrid models <tutorials/hybrid_track>
   Advanced <tutorials/advanced_track>

.. toctree::
   :caption: Upgrading
   :hidden:

   migration

.. toctree::
   :caption: API Documentation
   :hidden:

   API documentation <api_docs>
   api_docs/im2sim
   api_docs/im2sim/cnn
   api_docs/im2sim/gnn
   api_docs/im2sim/hybrid
   api_docs/im2sim/losses
   api_docs/im2sim/data
   api_docs/im2sim/transforms
   api_docs/im2sim/mesh_ops
   api_docs/im2sim/plot
   api_docs/im2sim/lab
   api_docs/im2sim/utils


.. meta::
   :google-site-verification: 8PySedj6KJ0kc5qC1CbO6_9blFB9Nho3SgXvbRzyVOU
