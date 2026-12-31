Image models
============

Segmentation and restoration of 3D images with the networks in :mod:`im2sim.cnn`. No meshes or graphs are involved.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - What it covers
      - im2sim parts
    * - :doc:`Simple segmentation <synthetic_1_im2mask>`
      - Training a 3D U-Net for a binary mask, with a segmentation preset
      - :class:`~im2sim.cnn.UNet`, :class:`~im2sim.losses.DiceLoss`
    * - :doc:`Improving segmentation with transforms <load_and_prepare>`
      - Loading your own images, scaling, augmentation and custom transforms
      - :class:`~im2sim.data.Dataset`, :class:`~im2sim.data.Pipeline`
    * - :doc:`Image denoising <remove_noise>`
      - Image-to-image regression, with one scaling for input and target
      - ``reconstruction_mode()``, :class:`~im2sim.losses.SSIMLoss`
    * - :doc:`Testing other CNNs <change_the_network>`
      - Configs and presets, a comparison of four variants, and saving a network
      - :class:`~im2sim.cnn.UNet`, :class:`~im2sim.cnn.HalfUNet`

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
    * - :doc:`Simple segmentation <synthetic_1_im2mask>`
      - none
      - 5 min
      - **5 min**
      - 1.1 GB
    * - :doc:`Improving segmentation with transforms <load_and_prepare>`
      - none
      - about 5 min
      - **about 5 min**
      - about 1 GB
    * - :doc:`Image denoising <remove_noise>`
      - none
      - about 6 min
      - **about 6 min**
      - about 1 GB
    * - :doc:`Testing other CNNs <change_the_network>`
      - none
      - about 10 min
      - **about 10 min**
      - about 1 GB

The times are for running all cells on four CPU cores (AMD Threadripper 3960X). Those with "about" are estimates.

:doc:`The overview <index>` explains how to run the notebooks, and has the files you need.

.. toctree::
   :hidden:

   Simple segmentation <synthetic_1_im2mask>
   Improving segmentation with transforms <load_and_prepare>
   Image denoising <remove_noise>
   Testing other CNNs <change_the_network>
