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

from im2sim.plot.data import MeshSequence, VTUSequence, graph_to_mesh, to_pyvista, vector_field
from im2sim.plot.figure import Figure, Panel
from im2sim.plot.layers import Graph, Layer, Points, Streamlines, Surface, Trace, Wireframe
from im2sim.plot.mesh import MeshPlot
from im2sim.plot.pointcloud import PointCloudPlot
from im2sim.plot.scales import ColorScale
from im2sim.plot.volume import Mask, MeshMask, VolumePlot, rasterize_mesh, rasterize_nodes
from im2sim.utils.moved import moved_names as _moved_names

__getattr__ = _moved_names(
    __name__,
    {
        "rasterise_mesh": "im2sim.plot as rasterize_mesh",
        "rasterise_nodes": "im2sim.plot as rasterize_nodes",
    },
)

__all__ = [
    "MeshSequence",
    "VTUSequence",
    "graph_to_mesh",
    "to_pyvista",
    "vector_field",
    "Figure",
    "Panel",
    "Graph",
    "Layer",
    "Points",
    "Streamlines",
    "Surface",
    "Trace",
    "Wireframe",
    "MeshPlot",
    "PointCloudPlot",
    "ColorScale",
    "Mask",
    "MeshMask",
    "VolumePlot",
    "rasterize_mesh",
    "rasterize_nodes",
]
