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

"""Errors that show where a name has moved."""


def moved_names(module: str, new_places: dict[str, str]):
    """
    A module `__getattr__` that explains where to import names from that are no longer in the module.

    Args:
        module (str): Name of the old module.
        new_places (dict[str, str]): The new module of every moved name, with the new name if it changed:
            `"im2sim.hybrid"` or `"im2sim.hybrid as HybridModel"`.
    """

    def __getattr__(name):
        if name in new_places:
            place, _, new_name = new_places[name].partition(" as ")
            replaced = f"is replaced by {new_name}" if new_name else "has moved"
            raise ImportError(
                f"{name} {replaced}. Import it with `from {place} import {new_name or name}`. "
                f"See the migration guide."
                if " or " not in place
                else f"{name} has moved to {place}."
            )
        raise AttributeError(f"module '{module}' has no attribute '{name}'")

    return __getattr__
