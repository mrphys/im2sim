Tutorials
=========

The tutorials show how to use im2sim on one shared set of synthetic vessels. They are in four tracks:

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Image models
      :img-top: ../landing/image.png
      :img-alt: One vessel in three parts: the noisy image, the denoised image, and the segmented vessel in orange
      :link: image_track
      :link-type: doc

      Segment or restore images.
      +++
      4 tutorials · start here for images

   .. grid-item-card:: Graph models
      :img-top: ../landing/graph.png
      :img-alt: Predicted stress on a vessel, highest in the narrowing
      :link: graph_track
      :link-type: doc

      Predict simulation results on a mesh.
      +++
      4 tutorials · start here for meshes

   .. grid-item-card:: Hybrid models
      :img-top: ../landing/hybrid.png
      :img-alt: A slice of an image, with the predicted vessel and its blood speed on top
      :link: hybrid_track
      :link-type: doc

      Predict a mesh, or simulation results, from an image.
      +++
      3 tutorials · builds on image and graph models

   .. grid-item-card:: Advanced
      :img-top: ../landing/lab.png
      :img-alt: How far an input at the inlet has influence, for two networks. In the second, it covers the whole vessel
      :link: advanced_track
      :link-type: doc

      Build your own models, and test graph networks.
      +++
      2 tutorials · builds on hybrid models

The tutorials assume that you can train a model in PyTorch. Graph network terms are explained where they first appear.
:doc:`Meet the vessels <meet_the_vessels>` shows the data, and runs in a few seconds.

The notebooks
-------------

Every notebook creates its own data, so you can start with any of them. The exception is :doc:`Image to simulation results <image_to_flow>`, which uses the network of :doc:`Mesh to CFD <synthetic_4_mesh2cfd>`. If you work in one folder, later notebooks reuse the data of earlier ones.

**The data** is synthetic: 3D images of tubes with random narrowings or bulges, with their masks, meshes and simulation results.
There is nothing to download. All notebooks together use about 200 MB of disk space.

**The time and memory** each notebook needs are on the page of its track. Most take less than 20 minutes on a CPU.

.. note::

    The models are small so that they train in minutes. They show how to use im2sim, not the best accuracy it can reach, and are not
    for research conclusions or clinical use.

Run on your computer
^^^^^^^^^^^^^^^^^^^^

#. Install im2sim with its mesh tools, and Jupyter. scikit-fem runs the simulations in *Meet the vessels*, the graph tutorials, *Improve mesh quality* and *Image to simulation results*:

   .. code-block:: bash

       pip install "im2sim[mesh]" jupyterlab scikit-fem

#. Open a tutorial and download it with the download button at the top of the page (choose **.ipynb**).

#. Download these files to the same folder:

   * :download:`synthetic_vessels.py` (all notebooks)
   * :download:`synthetic_simulations.py` (*Meet the vessels*, the graph tutorials, *Improve mesh quality* and *Image to simulation results*)

The graph and hybrid tutorials draw 3D meshes. On a Linux server without a display, this may also need ``sudo apt-get install libosmesa6``.

Run in Google Colab
^^^^^^^^^^^^^^^^^^^

Open a tutorial, click the rocket icon at the top of the page and choose **Colab**. The first code
cell installs im2sim and downloads the files. To use a GPU, choose **Runtime > Change runtime type**.
