Tutorials
=========

The tutorials show how to use im2sim on one shared set of synthetic vessels. They are in four tracks:

.. list-table::
    :header-rows: 1
    :widths: 22 48 30

    * - Track
      - Task
      - Builds on
    * - :doc:`Image models <image_track>`
      - Segment or restore images
      - \-
    * - :doc:`Graph models <graph_track>`
      - Predict simulation results on a mesh
      - \-
    * - :doc:`Hybrid models <hybrid_track>`
      - Predict a mesh, or simulation results, from an image
      - Image and graph models
    * - :doc:`Advanced <advanced_track>`
      - Build your own models, and test graph networks
      - Hybrid models

They assume that you can train a model in PyTorch. Graph network terms are explained where they first appear.
:doc:`Meet the vessels <meet_the_vessels>` shows the data.

The notebooks
-------------

Every notebook creates its own data, so you can start with any of them. The exception is :doc:`Image to flow <image_to_flow>`, which uses the network of :doc:`Mesh to CFD <synthetic_4_mesh2cfd>`. If you work in one folder, later notebooks reuse the data of earlier ones.

**The data** is synthetic: 3D images of tubes with random narrowings or bulges, with their masks, meshes and simulation results.
There is nothing to download.

.. note::

    The models are small so that they train in minutes. They show how to use im2sim, not the best accuracy it can reach, and are not
    for research conclusions or clinical use.

Time and resources
^^^^^^^^^^^^^^^^^^

The notebooks run on a CPU, and use a GPU if PyTorch finds one. We recommend a GPU for :doc:`Image to flow <image_to_flow>`, which trains two larger models.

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
      - about 1 GB
    * - :doc:`Image to mask <synthetic_1_im2mask>`
      - none
      - 5 min
      - **5 min**
      - 1.1 GB
    * - :doc:`Datasets and transforms <load_and_prepare>`
      - none
      - about 5 min
      - **about 5 min**
      - about 1 GB
    * - :doc:`Remove noise from an image <remove_noise>`
      - none
      - about 6 min
      - **about 6 min**
      - about 1 GB
    * - :doc:`Change the network <change_the_network>`
      - none
      - about 10 min
      - **about 10 min**
      - about 1 GB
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
      - about 1 hour
      - **about 1 hour** (with a GPU: 10 min)
      - about 2 GB
    * - :doc:`Mesh to graph <mesh_to_graph>`
      - none
      - none
      - **a few seconds**
      - 0.6 GB
    * - :doc:`Train a graph network <first_graph_network>`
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

The times are for running all cells on four CPU cores (AMD Threadripper 3960X). Those with "about" are estimates, and the others are
measured. The graph tutorials share their simulations, so each one after the first is about 3 minutes shorter.

All notebooks together use about 200 MB of disk space.

Run on your computer
^^^^^^^^^^^^^^^^^^^^

#. Install im2sim with its mesh tools, and Jupyter. scikit-fem runs the simulations in *Meet the vessels*, the graph tutorials, *Better meshes* and *Image to flow*:

   .. code-block:: bash

       pip install "im2sim[mesh]" jupyterlab scikit-fem

#. Open a tutorial and download it with the download button at the top of the page (choose **.ipynb**).

#. Download these files to the same folder:

   * :download:`synthetic_vessels.py` (all notebooks)
   * :download:`synthetic_simulations.py` (*Meet the vessels*, the graph tutorials, *Better meshes* and *Image to flow*)

The graph and hybrid tutorials draw 3D meshes. On a Linux server without a display, this may also need ``sudo apt-get install libosmesa6``.

Run in Google Colab
^^^^^^^^^^^^^^^^^^^

Open a tutorial, click the rocket icon at the top of the page and choose **Colab**. The first code
cell installs im2sim and downloads the files. To use a GPU, choose **Runtime > Change runtime type**.
