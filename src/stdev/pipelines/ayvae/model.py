"""AR11 residual velocity predictor with 48-channel AyVAE inputs and droppable HFF."""

import torch
import torch.nn as nn

from stdev.pipelines.flux2.model import FluxUpscalerTransformer, ModelConfig, SourceEncoder

CHANNELS = 48


class AyUpscaler(FluxUpscalerTransformer):
    """Operate on standardized 32 RGB and 16 opacity channels at twice the source resolution."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        if len(config.residual_std) != CHANNELS:
            raise ValueError("Expected 48 residual scales")
        self.input_conv = nn.Conv2d(2 * CHANNELS, config.width, 3, padding=1)
        self.source_encoder = SourceEncoder(
            config.source_encoder_width, config.width, config.source_encoder_blocks, CHANNELS
        )
        self.output = nn.Linear(config.width, CHANNELS)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def compile_blocks(self, dynamic: bool = True) -> None:
        """Keep spatial convolution backwards outside the dynamic graphs."""
        torch.fx.experimental._config.use_duck_shape = False
        torch._inductor.config.fx_graph_cache = False
        torch._inductor.config.triton.mix_order_reduction = False
        torch._functorch.config.enable_autograd_cache = False
        for block in self.blocks:
            block.feed_forward_conv.forward = torch.compiler.disable(
                block.feed_forward_conv.forward
            )
            block.compile(dynamic=dynamic)
