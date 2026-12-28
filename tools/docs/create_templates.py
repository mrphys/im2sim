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
"""Autodoc template generator."""

import os
import string
import sys

DOCS_PATH = os.path.dirname(os.path.realpath(__file__))
ROOT_PATH = os.path.join(DOCS_PATH, '..', '..')

sys.path.insert(0, ROOT_PATH)



CLASS_TEMPLATE = string.Template(
"""${module}.{{ objname | escape | underline }}${underline}

.. currentmodule:: {{ module }}

.. auto{{ objtype }}:: {{ objname }}
    :members:
    :show-inheritance:
""")

FUNCTION_TEMPLATE = string.Template(
"""${module}.{{ objname | escape | underline }}${underline}

.. currentmodule:: {{ module }}

.. auto{{ objtype }}:: {{ objname }}
""")

code_path = os.path.join(ROOT_PATH, "im2sim")

NAMESPACES = [
    name
    for name in os.listdir(code_path)
    if os.path.isdir(os.path.join(code_path, name))
    # These folders only hold code, documented in image, graph and hybrid.
    and name not in ('models', 'configs', 'layers', 'losses')
    and not name.startswith('__')
]

TEMPLATE_PATH = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), '_templates')

for namespace in NAMESPACES:
  # Create directory for this namespace.
  os.makedirs(os.path.join(TEMPLATE_PATH, namespace), exist_ok=True)

  # module.
  module = f'im2sim.{namespace}'
  # Substitute the templates for this module.
  class_template = CLASS_TEMPLATE.substitute(
      module=module, underline='=' * (len(module) + 1))
  function_template = FUNCTION_TEMPLATE.substitute(
      module=module, underline='=' * (len(module) + 1))

  # Write template files.
  with open(os.path.join(TEMPLATE_PATH, namespace, 'class.rst'), 'w') as f:
    f.write(class_template)
  with open(os.path.join(TEMPLATE_PATH, namespace, 'function.rst'), 'w') as f:
    f.write(function_template)
