Image models
============

These tutorials only use images. Start here if you want to segment or restore images.

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Tutorial
      - You learn
      - im2sim parts
    * - :doc:`Image to mask <synthetic_1_im2mask>`
      - To segment a vessel in a 3D image, and to check the result against a simple method
      - :class:`~im2sim.cnn.UNet`, :class:`~im2sim.losses.DiceLoss`
    * - :doc:`Load and prepare your images <load_and_prepare>`
      - To load your own images, scale them, and add random changes, so that a network also works on another scanner
      - :class:`~im2sim.data.Dataset`, :class:`~im2sim.data.Pipeline`
    * - :doc:`Remove noise from an image <remove_noise>`
      - To predict an image instead of a mask, and to compare with simple smoothing
      - ``reconstruction_mode()``, :class:`~im2sim.losses.SSIMLoss`
    * - :doc:`Change the network <change_the_network>`
      - To change a network with its config, and to compare networks fairly
      - :class:`~im2sim.cnn.UNet`, :class:`~im2sim.cnn.HalfUNet`


:doc:`The overview <index>` has the time, resources and files you need.

.. toctree::
   :hidden:

   Image to mask <synthetic_1_im2mask>
   Load and prepare your images <load_and_prepare>
   Remove noise from an image <remove_noise>
   Change the network <change_the_network>
