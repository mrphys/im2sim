:html_theme.sidebar_secondary.remove: true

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

im2sim
======

.. div:: landing-lead

   A PyTorch library for building Deep Learning pipelines to derive meshes and physics simulation results from medical images.

.. container:: landing-badges

   .. include:: ../../README.rst
      :start-after: start-badges
      :end-before: end-badges

Getting from a scan to physics simulation results usually takes a segmentation, a mesh and a solver, for every patient. im2sim has the building blocks
to replace any of these steps, or all of them at once: convolutional networks (CNNs) for images, graph networks (GNNs) for meshes,
and hybrid architectures that combine them.

``im2sim`` has got you covered for end-to-end DL model development with tools for:

* :doc:`Turning meshes into graphs <api_docs/im2sim/mesh_ops>`: get the nodes, edges and simulation results from a surface or volume
  mesh.
* :doc:`Loading images and graphs together <api_docs/im2sim/data>`: keep the image, mask and graph of a case in one sample, with flexible batching.
* :doc:`Transforms and augmentations <api_docs/im2sim/transforms>`: scale your data, with statistics from your training set, and
  augment images, masks and graphs together.
* :doc:`Losses <api_docs/im2sim/losses>`: compare masks (Dice, IoU, Tversky), images (SSIM), mesh shapes (Chamfer) and the
  simulation results on them (nearest neighbours), and improve mesh quality.
* :doc:`Plotting <api_docs/im2sim/plot>`: draw meshes, graphs, point clouds and streamlines side by side, step through a 3D image
  with its masks on top, and save the result as a picture or an animation.

What you can do
---------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Segment and restore images
      :img-top: landing/image.png
      :img-alt: One vessel in three parts: the noisy image, the denoised image, and the segmented vessel in orange
      :link: tutorials/image_track
      :link-type: doc

      Train 2D and 3D U-Nets for segmentation, denoising and reconstruction. Presets set up the network for each task, and options
      such as attention, residual blocks and depthwise separable convolutions are settings in the config.

      *Shown: a noisy image, the same image denoised, and the segmented vessel.*
      +++
      ``im2sim.cnn``

   .. grid-item-card:: Predict simulation results on a mesh
      :img-top: landing/graph.png
      :img-alt: Predicted stress on a vessel, highest in the narrowing
      :link: tutorials/graph_track
      :link-type: doc

      Train graph networks on the results of FEM or CFD simulations, to predict stress, displacement, velocity or pressure at every
      node of a new mesh. ``VirtualNodeGNN`` carries boundary conditions, such as the inlet velocity, across the whole mesh.

      *Shown: predicted von Mises stress.*
      +++
      ``im2sim.gnn``

   .. grid-item-card:: Derive meshes and simulation results from images
      :img-top: landing/hybrid.png
      :img-alt: A slice of an image, with the predicted vessel and its blood speed on top
      :link: tutorials/hybrid_track
      :link-type: doc

      Join any image model and any graph model. The hybrid model moves the nodes of a template mesh to fit the image, and can predict
      simulation results at the same nodes. Every predicted mesh has the same nodes and cells, so they are easy to compare.

      *Shown: the shape and blood speed predicted by one model.*
      +++
      ``im2sim.hybrid``

   .. grid-item-card:: Prototype and experiment with graph networks
      :img-top: landing/lab.png
      :img-alt: How far an input at the inlet has influence, for two networks. In the second, it covers the whole vessel
      :link: tutorials/why_does_it_fail
      :link-type: doc

      Find out what a graph network can learn before you train it on your data. Short experiments measure how far information travels
      through a network and whether the network can use it, without a dataset.

      *Shown: the reach of the inlet in* ``SimpleGNN`` *(top) and* ``VirtualNodeGNN`` *(bottom).*
      +++
      ``im2sim.lab``

.. div:: landing-note

   All pictures show predictions or experiments on the synthetic vessels from the tutorials.

Hybrid CNN-GNN models in a few lines of code!
---------------------------------------------

To derive the 3D mesh and pressure values from an image, you can combine a U-Net and a VirtualNodeGNN in a HybridModel:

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

Then start with :doc:`the tutorials <tutorials/index>`.

**To use an NVIDIA GPU**, check that PyTorch can see it:

.. code-block:: bash

   python -c "import torch; print(torch.cuda.is_available())"

If this prints ``False``, your GPU driver is probably too old for the PyTorch that ``pip`` chose, and everything runs on the CPU.
Update the driver, or install a PyTorch for an older CUDA version with the command from `pytorch.org <https://pytorch.org>`_.

Faster graph networks (optional)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you use graph or hybrid models, run this command once after installing im2sim:

.. code-block:: bash

   im2sim-install-pyg-addons

It installs the compiled extensions of PyTorch Geometric (``pyg-lib`` or ``torch-cluster``, and ``torch-scatter``), which speed up
finding neighbours and passing messages between nodes. The command checks your versions of PyTorch, PyTorch Geometric and CUDA, and
picks the packages that match. Run it again if you change one of these versions.

Everything also works without the extensions, only slower. You don't need them for image models.

Cite
----

.. code-block:: bibtex

   @software{im2sim,
     author  = {Raman, Anirudh and Hartmann, Luca and Wrobel, Mark and Yao, Tina and Montalt-Tordera, Javier and Steeden, Jennifer and Muthurangu, Vivek},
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
