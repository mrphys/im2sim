im2sim.image
============

.. automodule:: im2sim.image

Classes
-------

.. autosummary::
    :toctree: image
    :template: image/class.rst
    :nosignatures:

    ConditionedSqueezeExcite
    ConfusionLoss
    DepthwiseConv
    DepthwiseSeparableConv
    DiceLoss
    EfficientChannelAttn
    FocalTverskyLoss
    GhostConv
    HalfUNet
    HalfUNetConfig
    ImageConvBlock
    ImageConvBlockConfig
    IoULoss
    LayerConfig
    ReverseHalfUNet
    ReverseHalfUNetConfig
    SSIMLoss
    SqueezeExcite
    TverskyLoss
    UNet
    UNetConfig

Functions
---------

.. autosummary::
    :toctree: image
    :template: image/function.rst
    :nosignatures:

    dice_score

Guide
=====

Everything for models that map an image to an image, in 2D or 3D: networks, their configs, layers and
losses.

.. code-block:: python

    from im2sim import image

    cfg = image.UNet.Config(filters=[32, 64, 128]).single_class_segmentation_mode()
    model = image.UNet(in_channels=1, out_channels=1, rank=3, cfg=cfg)
    loss_fn = image.DiceLoss()

    loss = loss_fn(target, model(x))  # x: [B, 1, D, H, W]

The configs come with the models. ``UNet.Config``, ``UNet.BlockConfig`` and ``UNet.LayerConfig`` are the
classes ``UNetConfig``, ``ImageConvBlockConfig`` and ``LayerConfig``, so importing ``UNet`` is enough:

.. code-block:: python

    from im2sim.image import UNet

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

A config describes a network without building it, so it can be changed, copied, saved and reloaded.
Configs are nested. A model config holds one block config per level, and each block config holds
:class:`LayerConfig` objects. A ``LayerConfig`` names a single layer and the keyword arguments
passed to it when the layer is built.

.. figure:: image/diagrams/config_hierarchy.svg
   :alt: A UNetConfig containing LayerConfigs for pooling and upsampling and a list of
         ImageConvBlockConfigs, each of which contains LayerConfigs for its convolution,
         normalisation, dropout and attention. Next to it, the same tree as JSON.

.. code-block:: python

    from im2sim.image import UNet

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

``block_cfg`` is a template: when ``encoder_block_cfg`` and ``decoder_block_cfg`` are not given,
``UNetConfig`` gives every level its own copy of it. To configure levels individually, pass a list
with one ``ImageConvBlockConfig`` per level instead.

Configs carry no spatial rank. Layer names are resolved when the model is built, so ``"Conv"``
becomes ``Conv2d`` or ``Conv3d`` depending on the ``rank`` passed to the model, and the same config can build a 2D or a 3D network.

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

``ImageConvBlockConfig`` describes residual connections with two fields. ``residual_connections`` is a dict ``{target: [sources]}``, and ``residual_type`` sets how
the tensors are combined: ``"add"``, ``"concat"``, ``"multiply"`` or ``"average"``.

Each index refers to a point between layers. ``0`` is the block input and ``k`` is the output of
layer ``k``. Each source tensor is merged into the target point before the next layer runs.

.. figure:: image/diagrams/residual_connections.svg
   :alt: Four copies of a depth-4 block showing where add_input_residual, add_conv1_residual,
         add_input_concat_residual and a custom two-source concat connection attach.

The three residual presets set both fields for you:

.. code-block:: python

    UNet.BlockConfig(depth=4).add_input_residual()         # {4: [0]}, "add"
    UNet.BlockConfig(depth=4).add_conv1_residual()         # {4: [1]}, "add"
    UNet.BlockConfig(depth=4).add_input_concat_residual()  # {3: [0]}, "concat"

Connections can also be written directly:

.. code-block:: python

    cfg = UNet.BlockConfig(
        depth=4,
        residual_connections={3: [0, 1]},
        residual_type="concat",
    )

``"add"``, ``"multiply"`` and ``"average"`` need the merged tensors to have the same number of
channels. ``"concat"`` increases the channel count, which is why ``add_input_concat_residual()``
targets the input of the last layer rather than its output: the last layer maps the wider tensor
back to ``out_channels``. The default is ``"add"``.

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

    from im2sim.image import ImageConvBlock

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

Every loss is called as ``loss(target, prediction)``.

.. list-table::
    :header-rows: 1
    :widths: 26 34 40

    * - Prediction
      - Loss
      - Main consideration
    * - Segmentation
      - ``DiceLoss``, ``IoULoss``, ``TverskyLoss``, ``FocalTverskyLoss``
      - class imbalance; weighting of false positives against false negatives
    * - Reconstruction
      - ``SSIMLoss``
      - local structure; ``max_val`` must match the data range

Segmentation
~~~~~~~~~~~~

The confusion losses build a soft confusion matrix from probabilities, per batch element and
channel, and turn it into an overlap score. They optimise overlap rather than per-voxel accuracy,
so a small foreground counts as much as a large background.

.. code-block:: python

    from im2sim.image import DiceLoss, TverskyLoss

    loss_fn = DiceLoss(average="macro")
    loss = loss_fn(target, prediction)  # both [B, C, *spatial], prediction as probabilities

* Inputs are channel-first, ``[B, C, *spatial]``, with one channel per class, and the target and
  prediction must have the same shape. Predictions must be probabilities, for example after
  ``sigmoid`` or ``softmax``, not class labels.
* ``average`` sets how classes are combined. ``"macro"`` gives each class equal weight.
  ``"micro"`` pools all voxels, so large classes dominate. ``"weighted"`` uses ``class_weights``
  if they are given, and otherwise weights each class by its share of the target voxels.
* ``DiceLoss`` and ``IoULoss`` weight false positives and false negatives equally. The Tversky
  losses let you weight them differently, and ``FocalTverskyLoss`` also emphasises hard examples.

To **measure** a segmentation, use ``dice_score``. It first turns the probabilities into a mask, so it describes the
segmentation that you would use. It returns a number, and cannot be used for training:

.. code-block:: python

    from im2sim.image import dice_score

    score = dice_score(target, prediction)  # 1 is perfect, 0 is no overlap

Reconstruction
~~~~~~~~~~~~~~

``SSIMLoss`` returns ``1 - SSIM``. SSIM compares local means, variances and covariances under a
Gaussian window, so it rewards preserved structure rather than exact intensities.

.. code-block:: python

    from im2sim.image import SSIMLoss

    loss_fn = SSIMLoss(max_val=1.0, rank=3)
    loss = loss_fn(target, prediction)  # [B, C, D, H, W]

* ``max_val`` must match the range of the data: ``1.0`` for images in ``[0, 1]``.
* ``filter_size`` and ``filter_sigma`` set the spatial scale of the comparison.
* ``rank=2`` on a 3D tensor computes 2D SSIM slice by slice.
* SSIM tolerates small intensity offsets. Add an L1 term when absolute intensities matter.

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

