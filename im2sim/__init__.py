# ==============================================================================
# Copyright 2026 University College London.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================


from im2sim import cnn, data, gnn, hybrid, losses, plot, transforms
from im2sim.__about__ import __version__

__all__ = ["__version__", "cnn", "gnn", "hybrid", "losses", "data", "transforms", "plot"]


def __getattr__(name):
    # An AttributeError, because `from im2sim import lab` only loads the module after one
    if name in ("lab", "mesh_ops"):
        raise AttributeError(
            f"im2sim.{name} is not loaded by `import im2sim`. Import it with `import im2sim.{name}`."
        )
    raise AttributeError(f"module 'im2sim' has no attribute '{name}'")
