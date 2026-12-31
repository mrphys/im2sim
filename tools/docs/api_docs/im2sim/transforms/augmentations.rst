Augmentations
=============

.. currentmodule:: im2sim.transforms

.. autosummary::
    :toctree: .
    :template: transforms/function.rst
    :nosignatures:

    RandomAffine
    RandomElastic
    RandomFlip
    RandomCrop
    RandomNoise
    RandomContrast
    RandomGamma
    RandomBiasField
    RandomBlur
    RandomLowResolution
    RandomCoordNoise

Guide
=====

These transforms show the network a different version of each sample every time (augmentation). Use them for the training
set only:

.. code-block:: python

    from im2sim.data import Dataset, Pipeline
    from im2sim.transforms import RandomAffine, RandomGamma, RandomNoise

    augment = Pipeline([
        RandomAffine(["image", "mask"], mask_keys=["mask"], rotation=15, p=0.7),
        RandomGamma(keys=["image"]),
        RandomNoise(keys=["image"], std=0.2),
    ])

    train_dataset = Dataset(load, train_cases, transforms=[augment, pipeline])
    val_dataset = Dataset(load, val_cases, transforms=pipeline)

Here, ``pipeline`` holds the :doc:`transforms <general>` that prepare the data, such as ``ZScore``.

Available augmentations
-----------------------

.. figure:: diagrams/augmentations.png
   :alt: One slice of a synthetic vessel after each of the random transforms. The outline of the mesh follows the vessel in
         the images that are rotated, deformed, flipped and cropped.

   One slice of a synthetic vessel after each transform. The red line is the surface of its mesh.

.. list-table::
    :header-rows: 1

    * - Transform
      - Changes
      - Images
      - Masks
      - Graphs
    * - ``RandomAffine``
      - rotation, translation and scale
      - yes
      - yes
      - yes
    * - ``RandomElastic``
      - smooth deformation
      - yes
      - yes
      - yes
    * - ``RandomFlip``
      - mirror image
      - yes
      - yes
      - yes
    * - ``RandomCrop``
      - a part of the image
      - yes
      - yes
      - yes
    * - ``RandomNoise``
      - Gaussian noise
      - yes
      -
      -
    * - ``RandomContrast``
      - contrast and brightness
      - yes
      -
      -
    * - ``RandomGamma``
      - brightness of the middle values
      - yes
      -
      -
    * - ``RandomBiasField``
      - brightness that varies slowly over the image
      - yes
      -
      -
    * - ``RandomBlur``
      - sharpness
      - yes
      -
      -
    * - ``RandomLowResolution``
      - resolution, with the same number of voxels
      - yes
      -
      -
    * - ``RandomCoordNoise``
      - position of each node
      -
      -
      - yes

Strength and probability
------------------------

The settings are the **largest** change. Each sample gets a random strength up to that, and ``p`` is the probability that it
is changed at all. For ``RandomFlip``, ``p`` is the probability for each axis.

Strong random changes make training slower. Leave some samples unchanged, for example with ``p=0.7`` in ``RandomAffine``, so that
the network stays good at them.

``RandomAffine`` and ``RandomElastic`` take up to a second for a 3D image with 128 voxels per axis. If your GPU has to wait, set
``num_workers`` in the ``DataLoader``.

Images, masks and meshes together
---------------------------------

``RandomAffine``, ``RandomElastic``, ``RandomFlip`` and ``RandomCrop`` change all their ``keys`` in the same way, so give everything
that belongs together to the **same** transform:

.. code-block:: python

    RandomAffine(
        keys=["image", "mask", "graph"],
        mask_keys=["mask"],
        rotation=15,
        voxel_size=1.25,
    )

- ``keys`` are the entries of your sample. Images and masks have the shape ``(channel, *spatial)``. Graphs need the node positions
  in ``coords`` or ``pos``.
- ``mask_keys`` says which of them are masks, so that their labels are not mixed.
- ``voxel_size`` is the size of a voxel in the units of the node positions. Voxel ``i`` is centred at ``i * voxel_size``, as in the
  hybrid models.

Velocities and other vectors
----------------------------

When a mesh turns, a velocity at its nodes has to turn with it. A pressure does not. im2sim cannot tell which of your graph
attributes have a direction, so name them in ``vectors``. For each one, give the columns with the x, y and z components, in the order
of the columns of ``coords``.

Take a graph with a simulated velocity and pressure at each node:

.. code-block:: python

    from torch_geometric.data import Data

    graph = Data(
        coords=coords,      # (N, 3) node positions
        velocity=velocity,  # (N, 3) one vector per node
        pressure=pressure,  # (N, 1) one number per node
    )

    RandomAffine(
        keys=["image", "graph"],
        rotation=15,
        vectors={"velocity": [0, 1, 2]},  # turn graph.velocity
    )

In the graph, only ``coords`` and ``velocity`` change. The names are your own: ``vectors`` takes any attribute of the graph.

Many datasets keep all the values to predict in one attribute, which PyTorch Geometric calls ``y``. The columns then say which part
of it is the vector:

.. code-block:: python

    graph = Data(
        coords=coords,
        y=torch.cat([velocity, pressure], dim=1),  # (N, 4)
    )

    RandomAffine(
        keys=["image", "graph"],
        rotation=15,
        vectors={"y": [0, 1, 2]},  # turn the velocity, columns 0 to 2 of graph.y
    )                              # column 3, the pressure, stays as it is

``RandomFlip`` has the same argument.

Meshes and simulation results
-----------------------------

- **Simulation results.** They stay true after a rotation, translation or flip, if ``vectors`` names those with a direction and
  no direction is special, such as that of gravity. They do **not** stay true after a change of scale or an elastic deformation.
  ``RandomElastic`` therefore has no ``vectors``.
- **One scale for all components of a vector.** Rotate vectors before you normalise them, or use one scale for the three
  components. ``FitZScore(..., per_channel=True)`` gives each its own.
- **Features made from the positions**, such as scaled coordinates in ``graph.x``, do not change. Compute them in a transform
  after the random ones.
- **Template meshes** that a network deforms stay where they are. Leave them out of ``keys``, and move only the image and the
  target.
- **Flipped meshes** no longer correspond to a template node by node.

Brightness and sharpness
------------------------

:doc:`ZScore and Norm <general>` undo a change of contrast or brightness, so put ``RandomContrast`` **after** them. The other
transforms still have an effect if they come before.


Operations
==========

The operations behind these functions. You only need them to build a :class:`~im2sim.data.Transform` yourself.

.. autosummary::
    :toctree: .
    :template: transforms/class.rst
    :nosignatures:

    RandomAffineOp
    RandomElasticOp
    RandomFlipOp
    RandomCropOp
    RandomNoiseOp
    RandomContrastOp
    RandomGammaOp
    RandomBiasFieldOp
    RandomBlurOp
    RandomLowResolutionOp
    RandomCoordNoiseOp
