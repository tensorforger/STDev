"""
Fast MiniMax-H3 video encoding (data producers): the released encode cut into independent pieces and batched.

The released `encode` runs the causal 3D CNN on 17-frame chunks one after another (each chunk on its own, zero causal
padding at its start) and every chunk on the released spatial tiles (256 px, >= 64 px blend overlap) one after another.
The encoder is causal (causal convolutions, group norm per frame), so for T = 5 + 17n frames the last chunk (5 real
frames + 12 repeated ones, of which only the first 2 latent frames are kept) equals the encode of its 5 real frames.
Here all (clip, chunk, tile) pieces of the same shape go through one encoder call (static shapes, compilable): full
chunks [N, 3, 17, h, w] and the 5-frame tails [N, 3, 5, h, w]; then the diffusers blend stitches the tiles.
Matches `MiniMaxH3VAE.encode` up to floating point error; bf16 is optional.
"""

import torch

from stdev.vaes.minimax_h3_vae import MiniMaxH3VAE

CHUNK_FRAMES = 17
TAIL_FRAMES = 5


class FastH3VideoEncoder:
    """
    Wraps a MiniMaxH3VAE; `encode` returns normalized H3 video latents like `MiniMaxH3VAE.encode`.
    """

    def __init__(self, vae: MiniMaxH3VAE, use_bfloat16: bool, compile_encoder: bool, pieces_per_call: int = 8) -> None:
        self.vae = vae
        self.model = vae.model
        self.use_bfloat16 = use_bfloat16
        self.pieces_per_call = pieces_per_call
        if use_bfloat16:
            self.model.encoder.to(torch.bfloat16)
            self.model.quant_conv.to(torch.bfloat16)
        self.piece_encoder = torch.compile(self._encode_pieces, dynamic=False) if compile_encoder else self._encode_pieces

    def _encode_pieces(self, pieces: torch.Tensor) -> torch.Tensor:
        """
        args:
            pieces: [N, 3, t, h, w], ImageNet normalized pixels, t = 17 or 5
        returns:
            latents: [N, 24, 5 or 2, h / 16, w / 16], raw (unnormalized) posterior mode
        """
        moments = self.model.quant_conv(self.model.encoder(pieces))
        return moments[:, : moments.shape[1] // 2]

    def _run(self, pieces: torch.Tensor) -> torch.Tensor:
        """
        Encodes in calls of `pieces_per_call` pieces; a smaller last call is padded with zero pieces (the encoder treats
        pieces independently), so the compiled encoder sees one batch size per piece shape.
        """
        dtype = torch.bfloat16 if self.use_bfloat16 else torch.float32
        encoded = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bfloat16):
            for chunk in pieces.split(self.pieces_per_call):
                count = chunk.shape[0]
                if count < self.pieces_per_call:
                    padding = chunk.new_zeros((self.pieces_per_call - count, *chunk.shape[1:]))
                    chunk = torch.cat([chunk, padding])
                encoded.append(self.piece_encoder(chunk.to(dtype)).float()[:count])
        return torch.cat(encoded)

    def _tile_layout(self, height: int, width: int) -> tuple[tuple, tuple]:
        model = self.model
        y_tiles = model._split_tiles(height, model.tile_sample_min_height, model.tile_sample_min_overlap_height)
        x_tiles = model._split_tiles(width, model.tile_sample_min_width, model.tile_sample_min_overlap_width)
        return y_tiles, x_tiles

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        args:
            pixels: [B, 3, T, H, W], channel_order: RGB, pixel_values: [0...1], T = 5 + 17n (n >= 1), H and W multiples of 16
        returns:
            latents: [B, 24, 2 + 5n, H / 16, W / 16], normalized H3 latents, dtype: torch.float32
        """
        batch_size, _, num_frames, height, width = pixels.shape
        if num_frames < CHUNK_FRAMES + TAIL_FRAMES or (num_frames - TAIL_FRAMES) % CHUNK_FRAMES != 0:
            raise ValueError(f"FastH3VideoEncoder: T must be 5 + 17n with n >= 1, got {num_frames}")
        num_chunks = (num_frames - TAIL_FRAMES) // CHUNK_FRAMES
        video = (pixels - self.vae.pixel_mean) / self.vae.pixel_std
        (y_indices, y_lengths, y_overlaps), (x_indices, x_lengths, x_overlaps) = self._tile_layout(height, width)
        tiles = [
            video[..., y : y + y_length, x : x + x_length]
            for y, y_length in zip(y_indices, y_lengths)
            for x, x_length in zip(x_indices, x_lengths)
        ]
        # piece order: tile major, then chunk, then clip
        full = torch.cat([tile[:, :, chunk * CHUNK_FRAMES : (chunk + 1) * CHUNK_FRAMES] for tile in tiles for chunk in range(num_chunks)])
        tail = torch.cat([tile[:, :, num_chunks * CHUNK_FRAMES :] for tile in tiles])
        encoded_full = self._run(full).unflatten(0, (len(tiles), num_chunks, batch_size))
        encoded_tail = self._run(tail).unflatten(0, (len(tiles), 1, batch_size))
        # per tile: [B, 24, 5 * chunks + 2, h, w]
        per_tile = [
            torch.cat([*encoded_full[index].unbind(0), encoded_tail[index, 0]], dim=2) for index in range(len(tiles))
        ]
        columns = len(x_indices)
        rows = [per_tile[row * columns : (row + 1) * columns] for row in range(len(y_indices))]
        ratio = self.model.spatial_compression_ratio
        latents = self.model._stitch_tiles(rows, [o // ratio for o in y_overlaps], [o // ratio for o in x_overlaps])
        return (latents - self.vae.mean) / self.vae.std
