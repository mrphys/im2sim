# Copyright 2026 University College London. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""RST document generator."""

import dataclasses
import inspect
import os
import shutil
import string
import sys
import typing
import ast
import importlib



DOCS_PATH = os.path.dirname(os.path.realpath(__file__))
ROOT_PATH = os.path.join(DOCS_PATH, '..', '..')
TEMPLATES_PATH = os.path.join(DOCS_PATH, 'templates')
API_DOCS_PATH = os.path.join(DOCS_PATH, 'api_docs')

sys.path.insert(0, ROOT_PATH)


# Create API docs directory.
os.makedirs(os.path.join(API_DOCS_PATH, 'im2sim'), exist_ok=True)

# Read the index template.
with open(os.path.join(TEMPLATES_PATH, 'index.rst'), 'r') as f:
  INDEX_TEMPLATE = string.Template(f.read())

#  .. autosummary::
#     :nosignatures:

#     ${namespaces}

im2sim_DOC_TEMPLATE = string.Template(
"""
im2sim
=========

.. automodule:: im2sim

Modules
-------

.. list-table::
    :header-rows: 1

    * - Module
      - Description
${module_rows}
""")

MODULE_DOC_TEMPLATE = string.Template(
"""im2sim.${module}
=======${underline}

.. automodule:: im2sim.${module}

Classes
-------

.. autosummary::
    :toctree: ${module}
    :template: ${module}/class.rst
    :nosignatures:

    ${classes}

Functions
---------

.. autosummary::
    :toctree: ${module}
    :template: ${module}/function.rst
    :nosignatures:

    ${functions}

Guide
=====

${module_guide_text}
""")


# The losses are split over several pages, by what they are for: file name -> (title, public names).
# Each page has a guide in im2sim/losses/guides/.
LOSS_PAGES = {
    'segmentation': ('Segmentation', [
        'ConfusionLoss', 'DiceLoss', 'FocalTverskyLoss', 'IoULoss', 'TverskyLoss', 'dice_score']),
    'reconstruction': ('Image reconstruction', ['SSIMLoss']),
    'points_and_fields': ('Points and fields on graphs', ['ChamferLoss', 'KnnFeatureLoss']),
    'mesh_quality': ('Mesh quality', [
        'AspectRatioLoss', 'CapAlignmentLoss', 'EdgeLengthDeviationLoss', 'InversionLoss',
        'PerpendicularCapLoss', 'SmoothDisplacementLoss']),
}

OVERVIEW_DOC_TEMPLATE = string.Template(
"""im2sim.${module}
=======${module_underline}

.. automodule:: im2sim.${module}

${guide}

.. toctree::
    :hidden:

    ${pages}
""")

LOSS_PAGE_TEMPLATE = string.Template(
"""${title}
${underline}

.. currentmodule:: im2sim.losses

.. autosummary::
    :toctree: .
    :template: losses/${template}.rst
    :nosignatures:

    ${classes}
${functions}
Guide
=====

${guide}
""")

LOSS_FUNCTIONS_TEMPLATE = string.Template(
"""
.. autosummary::
    :toctree: .
    :template: losses/function.rst
    :nosignatures:

    ${functions}
""")


# The transforms have two pages, in the same way, with guides in im2sim/transforms/guides/. The operations behind the
# functions come last on each page, because most users do not need them.
TRANSFORM_PAGES = {
    'general': ('Transforms', [
        'FitNorm', 'FitPCA', 'FitRangeNorm', 'FitZScore', 'Norm', 'PowerScaling', 'RangeNorm', 'ZScore',
        'explained_variance', 'transform_from_fn',
        'FitNormOp', 'FitPCAOp', 'FitRangeNormOp', 'FitZScoreOp', 'NormOp', 'PowerScaleOp', 'RangeNormOp', 'ZScoreOp']),
    'augmentations': ('Augmentations', [
        'RandomAffine', 'RandomElastic', 'RandomFlip', 'RandomCrop', 'RandomNoise', 'RandomContrast', 'RandomGamma',
        'RandomBiasField', 'RandomBlur', 'RandomLowResolution', 'RandomCoordNoise',
        'RandomAffineOp', 'RandomElasticOp', 'RandomFlipOp', 'RandomCropOp', 'RandomNoiseOp', 'RandomContrastOp',
        'RandomGammaOp', 'RandomBiasFieldOp', 'RandomBlurOp', 'RandomLowResolutionOp', 'RandomCoordNoiseOp']),
}

TRANSFORM_PAGE_TEMPLATE = string.Template(
"""${title}
${underline}

.. currentmodule:: im2sim.transforms

.. autosummary::
    :toctree: .
    :template: transforms/function.rst
    :nosignatures:

    ${functions}

Guide
=====

${guide}

Operations
==========

The operations behind these functions. You only need them to build a :class:`~im2sim.data.Transform` yourself.

.. autosummary::
    :toctree: .
    :template: transforms/class.rst
    :nosignatures:

    ${classes}
""")


# One-line description of each module, shown in the table on the im2sim page.
# Modules are listed in this order; any module missing here is added at the end.
MODULE_DESCRIPTIONS = {
    'cnn': 'Image models, with their configs and layers.',
    'gnn': 'Graph and mesh models, with their configs and layers.',
    'hybrid': 'Models that predict on a graph from an image.',
    'losses': 'All losses, by what they are for: segmentation, images, points and fields, and meshes.',
    'data': 'Datasets, pipelines and data loading.',
    'transforms': 'Transforms that prepare the data, and augmentations for training.',
    'mesh_ops': 'Mesh operations for 3D data processing and manipulation.',
    'plot': 'Plotting utilities for visualising point clouds, meshes, graphs and volumes.',
    'lab': 'Controlled experiments for testing what a graph neural network can and cannot do.',
    'utils': 'Internal utilities, such as the layer registries.',
}


# These folders only hold code. Their contents are imported from, and documented in, cnn, gnn and hybrid.
INTERNAL = ('models', 'configs', 'layers')


def module_rows(names):
  """RST list-table rows (module, description) for the given module names."""
  ordered = [n for n in MODULE_DESCRIPTIONS if n in names]
  ordered += sorted(n for n in names if n not in MODULE_DESCRIPTIONS)
  return '\n'.join(
      f"    * - :py:mod:`im2sim.{n}`\n"
      f"      - {MODULE_DESCRIPTIONS.get(n, '')}" for n in ordered)


@dataclasses.dataclass
class Module:
  """A module."""
  classes: typing.List[str] = dataclasses.field(default_factory=list)
  functions: typing.List[str] = dataclasses.field(default_factory=list)

def get_public_symbols_from_init(module_name):
    module = importlib.import_module(module_name)

    classes = []
    functions = []

    for name, obj in vars(module).items():
        if name.startswith("_"):
            continue

        if inspect.isclass(obj):
            classes.append(name)

        elif inspect.isfunction(obj):
            functions.append(name)

    return classes, functions


code_path = os.path.join(ROOT_PATH, "im2sim")


namespaces = [
    name
    for name in os.listdir(code_path)
    if os.path.isdir(os.path.join(code_path, name)) and not name.startswith("__") and not name.startswith(".")
    and name not in INTERNAL
]


# Same order as on the im2sim page.
namespaces.sort(key=lambda n: (n not in MODULE_DESCRIPTIONS, [*MODULE_DESCRIPTIONS, n].index(n)))

modules = {}
for namespace in namespaces:
    classes, functions =  get_public_symbols_from_init("im2sim."+namespace)
    modules[namespace] = Module(classes=classes, functions=functions)


SPLIT_MODULES = {'losses': LOSS_PAGES, 'transforms': TRANSFORM_PAGES}


def write_pages(name, pages, module, guide):
  """Write the overview of a module that is split over several pages, and its pages."""
  listed = sorted(symbol for _, symbols in pages.values() for symbol in symbols)
  public = sorted(importlib.import_module(f'im2sim.{name}').__all__)
  if listed != public:
    raise ValueError(f'The pages of im2sim.{name} must list every public name once: {set(listed) ^ set(public)}')

  folder = os.path.join(API_DOCS_PATH, 'im2sim', name)
  os.makedirs(folder, exist_ok=True)
  for page, (title, symbols) in pages.items():
    functions = '\n    '.join(symbol for symbol in symbols if symbol in module.functions)
    classes = '\n    '.join(symbol for symbol in symbols if symbol not in module.functions)
    with open(os.path.join(ROOT_PATH, 'im2sim', name, 'guides', f'{page}.rst')) as f:
      page_guide = f.read()
    values = {'title': title, 'underline': '=' * len(title), 'classes': classes, 'guide': page_guide}
    if name == 'losses':
      functions = LOSS_FUNCTIONS_TEMPLATE.substitute(functions=functions) if functions else ''
      text = LOSS_PAGE_TEMPLATE.substitute(values, template='class', functions=functions)
    else:
      text = TRANSFORM_PAGE_TEMPLATE.substitute(values, functions=functions)
    with open(os.path.join(folder, f'{page}.rst'), 'w') as f:
      f.write(text)
  with open(os.path.join(API_DOCS_PATH, 'im2sim', f'{name}.rst'), 'w') as f:
    f.write(OVERVIEW_DOC_TEMPLATE.substitute(
        module=name, module_underline='=' * len(name), guide=guide,
        pages='\n    '.join(f'{name}/{page}' for page in pages)))


# Write namespace templates.
for name, module in modules.items():
  classes = '\n    '.join(sorted(set(module.classes)))
  functions = '\n    '.join(sorted(set(module.functions)))

  filename = os.path.join(API_DOCS_PATH, f'im2sim/{name}.rst')

  # The guide is pasted into api_docs/im2sim/{name}.rst, so relative paths in
  # it resolve from api_docs/im2sim/. Its diagrams are copied next to the page,
  # which lets the guide reference them as `{name}/diagrams/<file>.svg`.
  with open(f"{ROOT_PATH}/im2sim/{name}/guide.rst", "r") as src:
    module_guide_text = src.read()

  diagrams_path = os.path.join(ROOT_PATH, 'im2sim', name, 'diagrams')
  if os.path.isdir(diagrams_path):
    shutil.copytree(diagrams_path,
                    os.path.join(API_DOCS_PATH, 'im2sim', name, 'diagrams'),
                    dirs_exist_ok=True)

  if name in SPLIT_MODULES:
    write_pages(name, SPLIT_MODULES[name], module, module_guide_text)
    continue

  with open(filename, 'w') as f:
    f.write(MODULE_DOC_TEMPLATE.substitute(
        module=name,
        underline='=' * len(name),
        module_guide_text = module_guide_text,
        classes=classes,
        functions=functions))

# Write top-level API doc im2sim.rst.
filename = os.path.join(API_DOCS_PATH, 'im2sim.rst')
with open(filename, 'w') as f:
  namespaces = list(modules.keys())
  f.write(im2sim_DOC_TEMPLATE.substitute(
      module_rows=module_rows(namespaces)))

# Write index.rst.
filename = os.path.join(DOCS_PATH, 'index.rst')
with open(filename, 'w') as f:
  namespaces = list(modules.keys())
  namespaces = ['api_docs/im2sim/' + namespace for namespace in namespaces]
  f.write(INDEX_TEMPLATE.substitute(
      namespaces='\n   '.join(namespaces)))