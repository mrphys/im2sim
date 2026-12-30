Image models
============

Segmentation and restoration of 3D images with the networks in :mod:`im2sim.cnn`. No meshes or graphs are involved.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - What it covers
      - im2sim parts
    * - :doc:`Image to mask <synthetic_1_im2mask>`
      - Training a 3D U-Net for a binary mask, with a segmentation preset
      - :class:`~im2sim.cnn.UNet`, :class:`~im2sim.losses.DiceLoss`
    * - :doc:`Datasets and transforms <load_and_prepare>`
      - Loading your own images, scaling, augmentation and custom transforms
      - :class:`~im2sim.data.Dataset`, :class:`~im2sim.data.Pipeline`
    * - :doc:`Remove noise from an image <remove_noise>`
      - Image-to-image regression, with one scaling for input and target
      - ``reconstruction_mode()``, :class:`~im2sim.losses.SSIMLoss`
    * - :doc:`Change the network <change_the_network>`
      - Configs and presets, a comparison of four variants, and saving a network
      - :class:`~im2sim.cnn.UNet`, :class:`~im2sim.cnn.HalfUNet`

:doc:`The overview <index>` has the time, resources and files you need.

.. toctree::
   :hidden:

   Image to mask <synthetic_1_im2mask>
   Datasets and transforms <load_and_prepare>
   Remove noise from an image <remove_noise>
   Change the network <change_the_network>
