Tutorials
=========

Start with :doc:`Meet the vessels <meet_the_vessels>`, which shows the data that all tutorials use. The tutorials are in four tracks. Choose the one that fits your work:

.. list-table::
    :header-rows: 1
    :widths: 22 48 30

    * - Track
      - You want to
      - Before you start
    * - :doc:`Image models <image_track>`
      - Segment or restore images
      - Nothing
    * - :doc:`Graph models <graph_track>`
      - Predict values on a mesh, such as the result of a simulation
      - Nothing
    * - :doc:`Hybrid models <hybrid_track>`
      - Predict a mesh, or values on it, from an image
      - The basics of both tracks above
    * - :doc:`Advanced <advanced_track>`
      - Build your own kind of model
      - The hybrid track

You should know how to train a model in PyTorch. You do not need to know about graph networks or simulation.

The notebooks
-------------

Most notebooks train a model, from making the data to checking the results. Every notebook makes the data it needs, so you can start
with any of them. The exception is :doc:`Image to flow <image_to_flow>`, which uses the networks of two earlier notebooks. If you work in one folder, later notebooks reuse the data of earlier ones.

**The data** is synthetic, so there is nothing to download. Each vessel is a tube with one or two random narrowings or bulges, placed
on a smooth random background with noise. The graph tutorials also run a simulation for every vessel.

.. note::

    These are small models for teaching, which train in minutes. They show how to use im2sim, not the best accuracy it can reach. They
    are not suitable for research conclusions or clinical use.

Time and resources
^^^^^^^^^^^^^^^^^^

You do not need a GPU. The notebooks use one if PyTorch finds it. :doc:`Build your own hybrid model <custom_hybrid_model>` is a page with
code to copy, which runs in a few seconds and only needs ``pip install im2sim``.

.. list-table::
    :header-rows: 1
    :widths: 28 18 18 18 18

    * - Tutorial
      - Simulations
      - Training
      - Total
      - Memory
    * - :doc:`Meet the vessels <meet_the_vessels>`
      - a few seconds
      - none
      - **a few seconds**
      - to be measured
    * - :doc:`Image to mask <synthetic_1_im2mask>`
      - none
      - 5 min
      - **5 min**
      - 1.1 GB
    * - :doc:`Load and prepare your images <load_and_prepare>`
      - none
      - to be timed
      - **to be timed**
      - to be measured
    * - :doc:`Remove noise from an image <remove_noise>`
      - none
      - to be timed
      - **to be timed**
      - to be measured
    * - :doc:`Change the network <change_the_network>`
      - none
      - to be timed
      - **to be timed**
      - to be measured
    * - :doc:`Image to mesh <synthetic_2_im2mesh>`
      - none
      - 10 min
      - **10 min**
      - 1.3 GB
    * - :doc:`Better meshes <better_meshes>`
      - 1 min
      - 10 min
      - **11 min**
      - 1.3 GB
    * - :doc:`Image to flow <image_to_flow>`
      - 7 min
      - to be timed
      - **to be timed**
      - to be measured
    * - :doc:`Mesh to graph <mesh_to_graph>`
      - none
      - none
      - **a few seconds**
      - 0.6 GB
    * - :doc:`Your first graph network <first_graph_network>`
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

The times are estimates for running all cells on four CPU cores (AMD Threadripper 3960X), without the time to read. A computer with fewer
or slower cores takes longer. The graph tutorials share their simulations, so each one after the first is about 3 minutes shorter.

All notebooks together use about 200 MB of disk space.

Run on your computer
^^^^^^^^^^^^^^^^^^^^

#. Install im2sim with its mesh tools, and Jupyter. scikit-fem runs the simulations of the graph tutorials of *Meet the vessels*, *Better meshes* and *Image to flow*:

   .. code-block:: bash

       pip install "im2sim[mesh]" jupyterlab scikit-fem

#. Open a tutorial and download it with the download button at the top of the page (choose **.ipynb**).

#. Download these files to the same folder:

   * :download:`synthetic_vessels.py` (all notebooks)
   * :download:`synthetic_simulations.py` (*Meet the vessels*, the graph tutorials, *Better meshes* and *Image to flow*)

The graph and hybrid tutorials draw 3D meshes. On a Linux server without a display, this may also need ``sudo apt-get install libosmesa6``.

Run in Google Colab
^^^^^^^^^^^^^^^^^^^

Colab runs notebooks in your browser. Open a tutorial, click the rocket icon at the top of the page and choose **Colab**. The first code
cell installs im2sim and downloads the files. To use a GPU, choose **Runtime > Change runtime type**.
