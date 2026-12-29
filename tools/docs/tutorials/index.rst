Tutorials
=========

There are two kinds of tutorial:

* `Synthetic vessels`_: four notebooks that go from an image to a simulation, one step at a time. Start here to learn how to train
  im2sim models.
* `Build your own hybrid model`_: a page that builds a new model from im2sim parts. Start here if the models in im2sim do not fit
  your problem.

Synthetic vessels
-----------------

Each notebook trains one model, from making the data to checking the results. **You do not have to do them in order**: every notebook
makes the data it needs. If you work in one folder, later notebooks reuse the data of earlier ones.

.. list-table::
    :header-rows: 1
    :widths: 30 38 14 18

    * - Tutorial
      - What the model does
      - Type
      - im2sim model
    * - :doc:`1. Image to mask <synthetic_1_im2mask>`
      - Segments the vessel in a 3D image
      - Image
      - :class:`~im2sim.image.UNet`
    * - :doc:`2. Image to mesh <synthetic_2_im2mesh>`
      - Predicts the mesh of the vessel from the image, by deforming a cylinder
      - Hybrid
      - :class:`~im2sim.hybrid.HybridModel`
    * - :doc:`3. Mesh to FEM <synthetic_3_mesh2fem>`
      - Predicts displacement and stress when the vessel is stretched
      - Graph
      - :class:`~im2sim.graph.StructVN`
    * - :doc:`4. Mesh to CFD <synthetic_4_mesh2cfd>`
      - Predicts velocity and pressure of the flow through the vessel
      - Graph
      - :class:`~im2sim.graph.StructVN`

**The data** is synthetic, so there is nothing to download. Each vessel is a tube with one or two random narrowings or bulges, placed
on a smooth random background with noise. Tutorials 3 and 4 also run a simulation for every vessel.

.. note::

    These are small models for teaching, which train in minutes. They show how to use im2sim, not the best accuracy it can reach. They
    are not suitable for research conclusions or clinical use.

Time and resources
^^^^^^^^^^^^^^^^^^

You do not need a GPU. The notebooks use one if PyTorch finds it.

.. list-table::
    :header-rows: 1
    :widths: 28 18 18 18 18

    * - Tutorial
      - Simulations
      - Training
      - Total
      - Memory
    * - 1. Image to mask
      - none
      - 5 min
      - **5 min**
      - 1.1 GB
    * - 2. Image to mesh
      - none
      - 10 min
      - **10 min**
      - 1.3 GB
    * - 3. Mesh to FEM
      - 3 min
      - 8 min
      - **12 min**
      - 0.9 GB
    * - 4. Mesh to CFD
      - 7 min
      - 15 min
      - **22 min**
      - 1.2 GB

The times are estimates for running all cells on four CPU cores (AMD Threadripper 3960X), without the time to read. A computer with fewer
or slower cores takes longer. Tutorial 4 is about 3 minutes shorter after tutorial 3, because it reuses the simulations.

All four together use about 200 MB of disk space.

Run on your computer
^^^^^^^^^^^^^^^^^^^^

#. Install im2sim with its mesh tools, and Jupyter. scikit-fem runs the simulations of tutorials 3 and 4:

   .. code-block:: bash

       pip install "im2sim[mesh]" jupyterlab scikit-fem

#. Open a tutorial and download it with the download button at the top of the page (choose **.ipynb**).

#. Download these files to the same folder:

   * :download:`synthetic_vessels.py` (all four tutorials)
   * :download:`synthetic_simulations.py` (tutorials 3 and 4)

Tutorials 2 to 4 draw 3D meshes. On a Linux server without a display, this may also need ``sudo apt-get install libosmesa6``.

Run in Google Colab
^^^^^^^^^^^^^^^^^^^

Colab runs notebooks in your browser. Open a tutorial, click the rocket icon at the top of the page and choose **Colab**. The first code
cell installs im2sim and downloads the files. To use a GPU, choose **Runtime > Change runtime type**.

Build your own hybrid model
---------------------------

:doc:`custom_hybrid_model` builds a simple version of HybridGNet, which finds landmarks in an X-ray, in four steps. It also shows when a
setting of :class:`~im2sim.hybrid.HybridModel` is enough.

* **You need** ``pip install im2sim``, and to know how to write a PyTorch module. It does not need the tutorials above.
* **Time and resources:** all code runs in a few seconds without a GPU. It uses random images and does not train the model.
* **Format:** a page with code to copy, not a notebook.
