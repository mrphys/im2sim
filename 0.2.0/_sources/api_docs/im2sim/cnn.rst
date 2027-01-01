im2sim.cnn
==========

.. automodule:: im2sim.cnn

Classes
-------

.. autosummary::
    :toctree: cnn
    :template: cnn/class.rst
    :nosignatures:

    ConditionedSqueezeExcite
    DepthwiseConv
    DepthwiseSeparableConv
    EfficientChannelAttn
    GhostConv
    HalfUNet
    HalfUNetConfig
    ImageConvBlock
    ImageConvBlockConfig
    LayerConfig
    ReverseHalfUNet
    ReverseHalfUNetConfig
    SqueezeExcite
    UNet
    UNetConfig

Functions
---------

.. autosummary::
    :toctree: cnn
    :template: cnn/function.rst
    :nosignatures:

    

Guide
=====

Networks that map an image to an image, in 2D or 3D, for tasks such as segmentation and denoising:

.. code-block:: python

    from im2sim.cnn import UNet
    from im2sim.losses import DiceLoss

    cfg = UNet.Config(filters=[32, 64, 128]).single_class_segmentation_mode()
    model = UNet(in_channels=1, out_channels=1, rank=3, cfg=cfg)

    loss = DiceLoss()(target, model(x))  # x: [B, 1, D, H, W]

The configs come with the models. ``UNet.Config``, ``UNet.BlockConfig`` and ``UNet.LayerConfig`` are the
classes ``UNetConfig``, ``ImageConvBlockConfig`` and ``LayerConfig``, so importing ``UNet`` is enough:

.. code-block:: python

    from im2sim.cnn import UNet

    model = UNet(in_channels=1, out_channels=1, rank=2)  # default config
    model = UNet(1, 1, rank=2, cfg=UNet.Config(filters=[16, 32]))

Choosing a network
------------------

* :class:`UNet` has an encoder and a decoder with skip connections.
* :class:`HalfUNet` adds up its levels instead of using a full decoder, which makes it lighter.
* :class:`ReverseHalfUNet` keeps the decoder and drops the encoder.

All three take the channels and the spatial ``rank`` as arguments, and everything else from the config. The
same config can build a 2D or a 3D network.

**Images of any size.** Images are padded inside the network when their size does not divide by the pooling,
by repeating the border. The output is cropped back, so it always has the size of the input.

**The features of every level.** With ``return_levels=True`` the network returns a list of feature maps,
from the finest level to the coarsest. Each has its own resolution. ``model.level_channels`` holds the channels of each map:

.. code-block:: python

    model = UNet(1, None, rank=3, cfg=UNet.Config(filters=[32, 64, 128]), return_levels=True)
    fine, middle, coarse = model(x)  # sizes 1, 1/2 and 1/4 of the (padded) image

``UNet`` gives the levels of the decoder. ``return_levels="encoder"`` gives those of the encoder instead. With
``out_channels=4`` instead of ``None``, the network returns ``(output, levels)``.

**Deep supervision.** ``supervision_levels=[0, 1]`` makes ``UNet`` and ``ReverseHalfUNet`` return a prediction from
each of these levels, all resized to the size of the image, to compare with the same target. Level ``0`` is the
full resolution, and comes last in the list.

How configs nest
----------------

A config describes a network without building it, so you can change it, copy it and save it. There are three kinds, one
inside the other:

.. figure:: cnn/diagrams/configs.svg
   :alt: A U-Net made of blocks. One block is made of two layers, and one layer of a convolution, normalisation and dropout.

   A network is made of blocks (red: one of them), and a block is made of layers.

* ``UNet.Config`` describes the whole network: the number of levels, and how to go from one to the next.
* ``UNet.BlockConfig`` describes one block: how many layers it has (``depth``), and what is in them.
* ``UNet.LayerConfig`` describes one part of a layer, such as the convolution: its name and its arguments.

In code, you build them from the inside out:

.. code-block:: python

    from im2sim.cnn import UNet

    block_cfg = UNet.BlockConfig(
        depth=2,
        activation="ReLU",
        conv_cfg=UNet.LayerConfig(name="Conv", kwargs={"kernel_size": 3, "padding": "same"}),
        norm_cfg=UNet.LayerConfig(name="InstanceNorm", kwargs={"affine": True}),
    )

    cfg = UNet.Config(
        filters=[32, 64, 128, 256],
        pool_cfg=UNet.LayerConfig(name="MaxPool", kwargs={"kernel_size": 2}),
        block_cfg=block_cfg,
    )

Every level gets its own copy of ``block_cfg``. To give the levels different blocks, pass a list with one block config per
level as ``encoder_block_cfg`` or ``decoder_block_cfg``.

A config does not say whether the network is 2D or 3D. Write ``"Conv"``, and the ``rank`` of the model makes it ``Conv2d`` or
``Conv3d``.

Modifying configs
-----------------

``mod()`` returns a new config with some fields replaced:

.. code-block:: python

    block_cfg = UNet.BlockConfig(depth=4, activation="LeakyReLU")
    small_block_cfg = block_cfg.mod(depth=2, activation="ReLU")

Presets are methods that apply a common change and return the config, so they can be chained:

.. code-block:: python

    cfg = (
        UNet.Config(filters=[32, 32, 32])
        .to_depthwise_separable()
        .add_input_residual()
    )

There are presets for task set-up (``reconstruction_mode()``, ``single_class_segmentation_mode()``,
``multiclass_segmentation_mode()``), convolution types (``to_depthwise_separable()``,
``to_ghost_depthwise()``), attention (``add_se()``, ``add_eca()``), dilation and residual
connections. The API pages for each config class list them all. Model-level presets such as
``UNetConfig.add_se()`` apply the change to every encoder and decoder block.

.. important::

    Presets change the config **in place** and return the same object. ``mod()`` always returns an
    independent copy. Use ``inplace=False`` to make a preset return a copy too:

    .. code-block:: python

        base_cfg = UNet.Config(filters=[32, 64, 128])
        se_cfg = base_cfg.add_se(inplace=False)   # base_cfg is unchanged

The U-Net configs fill in one block config per level from ``block_cfg``. ``mod()`` updates these when
``block_cfg``, ``out_activation`` or the number of levels changes. It raises an error if you change
``block_cfg`` after customising the levels, because it cannot tell which settings to keep.

Residual connections
--------------------

A residual connection takes the values from one point in a block and merges them in again further on. There are three
presets:

.. figure:: cnn/diagrams/residual_connections.svg
   :alt: Three blocks with four layers each. The first connection goes from the input to after layer 4, the second from
         after layer 1 to after layer 4, and the third from the input to after layer 3.

   The same block of four layers with each preset. The red line shows where the values are taken, and where they come back.

* ``add_input_residual()`` adds the input of the block to its output.
* ``add_conv1_residual()`` adds the output of layer 1 to the output of the block. Use it if the input has a different
  number of channels.
* ``add_input_concat_residual()`` puts the input next to the output of the second-to-last layer, as extra channels. The last
  layer then brings them back to ``out_channels``.

**Your own connections.** ``residual_connections`` is a dictionary ``{to: [from, ...]}``. The numbers are layers: ``3`` means
after layer 3, and ``0`` means the input of the block. In a block with four layers, the presets are ``{4: [0]}``, ``{4: [1]}`` and
``{3: [0]}``. This one brings both the input and the output of layer 1 back after layer 3:

.. code-block:: python

    cfg = UNet.BlockConfig(
        depth=4,
        residual_connections={3: [0, 1]},
        residual_type="concat",
    )

``residual_type`` sets how the values are merged: ``"add"`` (the default), ``"multiply"``, ``"average"`` or ``"concat"``. The
first three need the same number of channels on both sides. ``"concat"`` adds channels, so leave at least one layer after it.

Blocks and layers
-----------------

:class:`ImageConvBlock` is what the networks are made of, and you can use it in your own. It is a stack of
``depth`` layers. Each layer runs these steps in order:

#. a convolution;
#. normalisation;
#. dropout, if the layer number is in ``dropout_position``;
#. attention: on the last layer, or before a residual connection;
#. the activation.

Residual connections are added after the activation of the target layer. ``residual_position="before_activation"`` adds them
before it, as in most ResNets. For the settings of an activation, use a layer config:
``activation=LayerConfig("LeakyReLU", {"negative_slope": 0.3})``.

The activation follows every layer, including the last. For a block that must give unrestricted values,
such as an output block, use ``activation=None``, and ``out_activation`` for a final sigmoid or softmax.

.. code-block:: python

    from im2sim.cnn import ImageConvBlock

    cfg = ImageConvBlock.Config(
        depth=3,
        activation="ReLU",
        conv_cfg=ImageConvBlock.LayerConfig(name="Conv", kwargs={"kernel_size": 5, "padding": "same"}),
        norm_cfg=ImageConvBlock.LayerConfig(name="BatchNorm", kwargs={"affine": True}),
    ).add_se()

    block = ImageConvBlock(in_channels=16, out_channels=32, rank=3, cfg=cfg)
    y = block(x)  # x: [B, 16, D, H, W] -> y: [B, 32, D, H, W]

* Any ``torch.nn`` layer whose name contains ``Conv``, ``Pool``, ``Norm``, ``Upsample`` or ``Dropout`` can be used by
  name, without the rank: ``"Conv"``, not ``"Conv3d"``.
* ``norm_cfg.name`` must be ``"BatchNorm"``, ``"InstanceNorm"`` or ``None``.
* ``attn_cfg.name`` must be ``"SqueezeExcite"``, ``"EfficientChannelAttn"`` or ``None``.

To use your own layer in a config, register it under a name with ``register_image_layer`` (see :doc:`utils`).
A convolution is built as ``layer(in_channels=..., out_channels=..., **kwargs)``.

Losses
------

The losses are in :doc:`losses`. For images, see :doc:`losses/segmentation` and :doc:`losses/reconstruction`.

Saving and loading
------------------

Save the weights with ``state_dict`` and the architecture with the config:

.. code-block:: python

    torch.save(model.state_dict(), "unet.pt")
    cfg.save("unet.json")

    cfg = UNet.Config.load("unet.json")
    model = UNet(in_channels=1, out_channels=1, rank=3, cfg=cfg)
    model.load_state_dict(torch.load("unet.pt"))

``save()`` writes a JSON file with all nested configs. ``to_dict()`` and ``from_dict()`` do the same without a file,
for example to store the config in a checkpoint or an experiment log.

