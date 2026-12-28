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

import inspect

import torch
import torch_geometric as pyg

from im2sim.configs.graph_decoder import SimpleGraphDecoderConfig
from im2sim.configs.halfunet import HalfUNetConfig
from im2sim.models.graph_decoders import SimpleGraphDecoder
from im2sim.models.halfunet import HalfUNet


def check_graph_decoder_signature(graph_decoder: torch.nn.Module):
    if list(inspect.signature(graph_decoder.forward).parameters.keys()) != [
        "graph",
        "projected_features",
    ]:
        raise ValueError(
            "Graph decoder must have a forward method with signature (graph, projected_features)"
        )


def check_projection_signature(projection: torch.nn.Module):
    if list(inspect.signature(projection.forward).parameters.keys()) != ["image_features", "graph"]:
        raise ValueError(
            "Projection must have a forward method with signature (image_features, graph)"
        )


def check_rasterizer_signature(rasterizer: torch.nn.Module):
    if list(inspect.signature(rasterizer.forward).parameters.keys()) != ["graph", "image_input"]:
        raise ValueError(
            "Rasterizer must have a forward method with signature (graph, image_input)"
        )


class Im2SimBase(torch.nn.Module):
    """
    A base class for the Im2Sim model that combines an image encoder, a graph decoder, and optional rasterization.

    Args:
        image_shape (tuple[int, int, int]): The spatial shape of the input image. Used when no image input is given.
        image_encoder (torch.nn.Module): The image encoder module. If a rasterizer is used, it must have an `in_channels` attribute that counts the image channels plus the rasterized channels.
        graph_decoder (torch.nn.Module): The graph decoder module, with forward signature `(graph, projected_features)`.
        projections (torch.nn.Module | list[torch.nn.Module]): The projection module(s) that project image features onto the graph,
            with forward signature `(image_features, graph)`. If a list is given, the image encoder must return a list of features, one per projection.
        rasterizer (torch.nn.Module, optional): The rasterizer module that draws the current graph as extra image channels in every iteration. It returns only those channels. Default is None.
        n_iters (int, optional): The number of iterations to run the model. Default is 1.
        return_intermediate_graphs (bool, optional): Whether to return intermediate graphs after each iteration. Default is False.

    Examples:

        .. code-block:: python

            model = Im2SimBase(
                image_shape=(16, 16, 16),
                image_encoder=UNet(1, 8, rank=3, cfg=UNetConfig(filters=[8, 16])),
                graph_decoder=SimpleGraphDecoder(
                    in_channels=32 + 8,  # graph.x and the image features
                    out_channels=1,
                    cfg=SimpleGraphDecoderConfig(pred_attr="pressure"),
                    graph_channels=32,
                ),
                projections=TrilinearProjection(image_shape=(16, 16, 16)),
            )
            out_graph = model(image, graph)  # image: [B, 1, 16, 16, 16]
    """

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        image_encoder: torch.nn.Module,
        graph_decoder: torch.nn.Module,
        projections: torch.nn.Module | list[torch.nn.Module],
        rasterizer: torch.nn.Module = None,
        n_iters: int = 1,
        return_intermediate_graphs: bool = False,
    ):
        super().__init__()
        self.image_shape = image_shape
        self.image_encoder = image_encoder

        check_graph_decoder_signature(graph_decoder)

        self.graph_decoder = graph_decoder

        if isinstance(projections, list):
            for proj in projections:
                check_projection_signature(proj)
        else:
            check_projection_signature(projections)

        # A plain list would not register the projections as submodules (parameters, state_dict, .to())
        self.projections = (
            torch.nn.ModuleList(projections) if isinstance(projections, list) else projections
        )

        if rasterizer is not None:
            check_rasterizer_signature(rasterizer)

        self.rasterizer = rasterizer
        self.n_iters = n_iters
        self.return_intermediate_graphs = return_intermediate_graphs

    def _add_rasterized(self, image_input, graph):
        """Append the rasterized graph to the image channels. `None` stands for an empty image."""
        in_channels = getattr(self.image_encoder, "in_channels", None)

        if image_input is None:
            if in_channels is None:
                raise ValueError(
                    f"The image encoder {type(self.image_encoder).__name__} needs an `in_channels` "
                    "attribute to run without an image, so that the size of the empty image is known."
                )
            batch_size = int(graph.batch.max()) + 1 if graph.batch is not None else 1
            blank = torch.zeros(batch_size, 1, *self.image_shape, device=graph.coords.device)
            rasterized = self.rasterizer(graph, blank)
            image_input = blank.expand(-1, max(in_channels - rasterized.shape[1], 0), -1, -1, -1)
        else:
            rasterized = self.rasterizer(graph, image_input)

        n_image, n_rasterized = image_input.shape[1], rasterized.shape[1]
        if in_channels is not None and n_image + n_rasterized != in_channels:
            raise ValueError(
                f"The image has {n_image} channels and the rasterizer adds {n_rasterized}, but the "
                f"image encoder expects {in_channels}. Pass only the image channels: the model "
                "appends the rasterized graph itself, so no channel should be reserved for it."
            )
        return torch.cat([image_input, rasterized], dim=1)

    def forward(
        self, image_input: torch.Tensor, graph: pyg.data.Data
    ) -> pyg.data.Data | list[pyg.data.Data]:
        """
        Forward pass of the Im2Sim model.

        Args:
            image_input (torch.Tensor): The input image tensor. With a rasterizer, pass only the image channels: the rasterized graph is appended to them.
                If None, the image channels are empty and only the rasterized graph is given to the encoder.
            graph (pyg.data.Data): The input graph data. Must have a `coords` attribute.

        Returns:
            pyg.data.Data | list[pyg.data.Data]: The output graph, or the graphs from every iteration if `return_intermediate_graphs` is True.
        """
        graph = graph.clone()
        if image_input is None and self.rasterizer is None:
            raise ValueError("Image input is None and no rasterizer is provided.")

        if "coords" not in graph:
            raise ValueError("Graph must have 'coords' attribute for projection.")

        # Encode the image features only once if rasterizer is not provided
        if self.rasterizer is None:
            image_features = self.image_encoder(image_input)

        out_graphs = []
        for _ in range(self.n_iters):
            # Encode the image each iteration if rasterizer is provided
            if self.rasterizer is not None:
                image_features = self.image_encoder(self._add_rasterized(image_input, graph))

            if not isinstance(self.projections, torch.nn.ModuleList):
                projected_features = self.projections(image_features, graph)
            else:
                projected_features = []
                for feat, proj in zip(image_features, self.projections, strict=True):
                    projected_features.append(proj(feat, graph))

            # Decode the graph
            graph = self.graph_decoder(graph, projected_features)
            out_graphs.append(graph)

        if self.return_intermediate_graphs:
            return out_graphs

        return graph


class Im2SimGen2(Im2SimBase):
    """
    A specific implementation of the Im2Sim model that uses a HalfUNet for image encoding and a SimpleGraphDecoder for graph decoding.

    Args:
        image_shape (tuple[int, int, int]): The spatial shape of the input image.
        image_channels (int): The number of input channels of the image encoder: the channels of the input image, plus the channels added by the rasterizer if there is one.
        projection_channels (int): The number of channels in the projected image features (the output channels of the 3D HalfUNet encoder).
        graph_channels (int): The number of channels in the input graph features.
        out_channels (int): The number of channels in the output graph features.
        encoder_cfg (HalfUNetConfig): Configuration for the HalfUNet image encoder.
        decoder_cfg (SimpleGraphDecoderConfig): Configuration for the SimpleGraphDecoder graph decoder.
        projection (torch.nn.Module): The projection module that projects image features onto the graph.
        rasterizer (torch.nn.Module, optional): The rasterizer module that draws the current graph as extra image channels in every iteration. It returns only those channels. Default is None.
        n_iters (int, optional): The number of iterations to run the model. Default is 1.
        return_intermediate_graphs (bool, optional): Whether to return intermediate graphs after each iteration. Default is False.

    Examples:

        .. code-block:: python

            model = Im2SimGen2(
                image_shape=(16, 16, 16),
                image_channels=1,
                projection_channels=8,
                graph_channels=32,
                out_channels=3,
                encoder_cfg=HalfUNetConfig(n_levels=3, hidden_channels=8),
                decoder_cfg=SimpleGraphDecoderConfig(protocol="update", pred_attr="coords"),
                projection=TrilinearProjection(image_shape=(16, 16, 16)),
            )
            out_graph = model(image, graph)  # image: [B, 1, 16, 16, 16]
    """

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        image_channels: int,
        projection_channels: int,
        graph_channels: int,
        out_channels: int,
        encoder_cfg: HalfUNetConfig,
        decoder_cfg: SimpleGraphDecoderConfig,
        projection: torch.nn.Module,
        rasterizer: torch.nn.Module = None,
        n_iters: int = 1,
        return_intermediate_graphs: bool = False,
    ):
        image_encoder = HalfUNet(
            in_channels=image_channels, out_channels=projection_channels, rank=3, cfg=encoder_cfg
        )

        in_graph_channels = graph_channels + projection_channels

        graph_decoder = SimpleGraphDecoder(
            in_channels=in_graph_channels,
            out_channels=out_channels,
            cfg=decoder_cfg,
            graph_channels=graph_channels,
        )

        super().__init__(
            image_shape=image_shape,
            image_encoder=image_encoder,
            graph_decoder=graph_decoder,
            projections=projection,
            rasterizer=rasterizer,
            n_iters=n_iters,
            return_intermediate_graphs=return_intermediate_graphs,
        )
