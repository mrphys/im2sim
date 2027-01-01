IM2SIM
======

`For documentation, tutorials and examples, please visit`

https://mrphys.github.io/im2sim/


.. start-badges

.. image:: https://img.shields.io/pypi/v/im2sim
   :target: https://pypi.org/project/im2sim/
   :alt: PyPI version

.. image:: https://img.shields.io/pypi/pyversions/im2sim
   :target: https://pypi.org/project/im2sim/
   :alt: Python versions

.. image:: https://img.shields.io/pypi/l/im2sim
   :target: https://github.com/mrphys/im2sim/blob/main/LICENSE
   :alt: Licence

.. image:: https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white
   :target: https://pytorch.org
   :alt: PyTorch 2.3 or newer

.. image:: https://img.shields.io/badge/PyTorch_Geometric-3C2179?logo=pyg&logoColor=white
   :target: https://pytorch-geometric.readthedocs.io
   :alt: PyTorch Geometric

.. end-badges

.. image:: https://raw.githubusercontent.com/mrphys/im2sim/main/tools/docs/landing/image_to_simulation.png
   :alt: An image of a synthetic vessel, and the mask, mesh and blood flow that im2sim networks predict from it

*One synthetic test vessel. The mask, mesh and flow are predictions of the small networks from the tutorials.*

`im2sim` is a library designed to simplify the development of ML-accelerated
digital twins based on medical images.

This includes two main components:

1. Deep Learning (DL) frameworks based on
   `PyTorch <https://pytorch.org>`_ and
   `PyTorch Geometric <https://pytorch-geometric.readthedocs.io/en/latest/>`_.

2. Mesh processing frameworks based on
   `VTK <https://vtk.org>`_ and
   `PyVista <https://docs.pyvista.org/index.html>`_.


`Features`

* Image and Mesh Data Processing
* DL models for medical imaging applications
* DL models for digital twin applications
* Hybrid DL models for simulation outputs directly from images
* Building blocks for custom DL models
* Visualisation utilities

`Installation`

To install the base package for imaging tasks, run:

.. code-block:: bash

   pip install im2sim

To install with optional mesh dependencies, run:

.. code-block:: bash

   pip install "im2sim[mesh]"

To install with the optional dependencies of ``im2sim.lab``, the experiments for
testing graph neural networks, run:

.. code-block:: bash

   pip install "im2sim[lab]"

To use an NVIDIA GPU, check that ``python -c "import torch; print(torch.cuda.is_available())"``
prints ``True``. If not, update your GPU driver, or install a PyTorch for an older
CUDA version from `pytorch.org <https://pytorch.org>`__.

Optional, for faster graph and hybrid models: run this command once after
installing im2sim. It installs the compiled extensions of PyTorch Geometric that
match your versions of PyTorch and CUDA. Everything also works without them, only
slower, and image models don't need them.

.. code-block:: bash

   im2sim-install-pyg-addons

To install the latest development version from GitHub, run:

.. code-block:: bash

   pip install git+https://github.com/mrphys/im2sim.git
