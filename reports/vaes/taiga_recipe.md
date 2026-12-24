# Taiga · A training recipe for frozen image encoders

This is the recipe shared by the MiniMax-H3-Image and FLUX.2
experiments in AR12. Treat it as a starting point for other
clean image codes. The tests cover two encoders and one GPU family.
The [pipeline guide](../../docs/pipelines/taiga.md) gives loading,
training and export commands. The [experiment log](../../research/ar12_taiga/log.md)
has the comparisons behind each decision.

## Choose the starting weights

Keep the original encoder, its latent normalization and its exact
image geometry. Cache the **posterior mean** of each full frame.
At 1024² the H3 image grid has 24 × 64 × 64 values. The FLUX.2
grid has 32 × 128 × 128. They require different learned inputs and
different decoder weights. No part of the decoder training updates
either native encoder.

Use separate models at the three effort levels. Train and deploy
one effort at a time. They share preparation and the loss recipe.
A useful common representation for initialization is the Ay
32-channel RGB code at stride 8. Once RGB training begins, let
this intermediate representation change with the readout.

| Available starting point | First experiment | Rationale |
|---|---|---|
| Only a native encoder and AyVAE | Fit a 3×3 projection from native to Ay means and initialize direct Medium and Low | Establish a fast reference before paying for a flow |
| A Steppe translator for the native code | Put the pretrained predictor and Ay renderer in one trainable decoder | RGB supervision can improve both components together |
| Only a translator for another code | Refit the alignment and full-frame conditioner on matched training images, then adapt velocity and RGB | Tests how much of a pretrained high-quality predictor transfers |
| A trained Taiga decoder and its source encoder | Encode the same images with both native encoders and refit the inputs to the predictor and readout | A possible shortcut to RGB adaptation without the Ay encoder |

For projection fits, start with 512 paired training images and
check 64 additional training images in the same coordinate
systems. Use ridge regression with an unpenalized bias. Predict
four subpixel phases for a stride-16 to stride-8 conversion.
Measure transfer error before fine-tuning. A mismatch in scaling,
channel order or phase layout can survive a long adaptation.
For a trained Taiga predictor, regress the existing base and
context maps. If the WiT renderer also sees the original native
channels, fit a third, pointwise projection into both WiT inputs.
For a Low preview, fit the stem, context and the final gain and
bias of the pooled descriptor. These fits require only paired
means from the new and original native encoders. RGB training
follows the fit. See the [transfer study](taiga_transfer.md).

## Three architectures

**High.** A spatial convolution gives an aligned base at stride 8.
Another path packs the native codes at stride 16, processes the
whole frame with residual blocks and group normalization, and
upsamples this spatial context. Share it across calls. A transformer
predicts the velocity of a normalized residual over the base in
alternating shifted and unshifted 8 × 8 windows. Start with Gaussian
noise inside the decoder and integrate toward the image. Convert
the result to the original Ay coordinates and render using the
pretrained High RGB decoder. The smaller predictor has 16 blocks of
width 576 and the larger one has 24 blocks of width 1152. These
counts describe the predictor. The deployed file also contains the
alignment, conditioning and RGB layers.

**Medium.** A smaller WiT renderer uses four 384-channel window
blocks followed by progressive subpixel upsampling. Try it with the
two-call predictor if there is a latency margin. For a single
fixed-time call, fold the constant modulation into the predictor.
Give the renderer the predicted code, an extra 64 learned
features and a direct path from the native grid. A cheaper option
skips the flow, transferring WiT's input maps directly. Compare all
three against stock on the deployment hardware. Patch FID can
improve while full-image FID or PSNR worsens, particularly on
FLUX.2. With a slower stock VAE there is a fourth option.
Use the smaller iterative flow and High renderer at a shorter
sampling schedule. On FLUX.2 three calls can fit within the
stock latency budget.

**Low.** A shallow convolutional path projects to stride 8.
Pool a nonlinear projection over the full native image for per-frame
channel gain and bias. Use short residual blocks where needed,
then project directly to pixel phases with a 4× or 8× head.
There is no random input. First fit a larger preview. Then narrow
one stage, fit the following projection on training activations
and fine-tune. An inexpensive width reduction on one encoder can
destroy detail on another. Measure the graph, including input and
output copies, before choosing the final width.

[High sampler](../../src/stdev/pipelines/taiga/transport.py) ·
[One-call predictor](../../src/stdev/pipelines/taiga/bridge.py) ·
[Direct decoders](../../src/stdev/pipelines/taiga/direct.py) ·
[Context and sampling evidence](taiga_context.md)

## Common RGB training loop

1. **Sample full-frame means and a matching RGB region.** Give
   global layers the full latent grid. Supervise an aligned crop,
   commonly 256², or a larger rectangle at a smaller batch. Keep
   area per optimizer step bounded. Vary resolution, aspect ratio
   and source in longer runs. Record the source probabilities per
   draw and the actual number of images from each source. These
   differ when batch size depends on crop shape. On Low and
   one-call Medium, a useful starting split by update is 74%
   1024² base photos, 4.8% additional photo sizes, 12% ReLAION,
   6.4% Danbooru and 2.8% Prism. This supplies about 78% of the
   supervised pixels from the base source. See the
   [matched comparisons](taiga_objectives.md#2026-12-24-update--source-and-crop-probabilities).
2. **Use the inference trajectory during training.** In a flow,
   execute the early predictions without storing their backward
   graphs. Keep the base alignment fixed. Allow gradients through
   the final prediction, shared context and renderer. Backpropagating
   two calls reduced update count by 13–14% at the same clock.
   A direct or single-call decoder uses the full backward pass.
3. **Anchor reconstruction.** In signed RGB use mean L1 with
   coefficient 0.65 for the iterative flow and 1 for the direct
   and fixed-time paths. On compact models include a penalty for
   repeating color errors. Average the signed residual by position
   in the native encoder cell, remove the per-channel mean and
   penalize the remaining absolute bias. Compute this before any
   translation. Then shift the reconstructed and real crops
   together by a random integer from −8 to 7 pixels per axis,
   with reflected boundaries, for the feature objectives.
4. **Match perceptual structure and texture.** Use VGG LPIPS
   across five depths and add the sum of Frobenius distances
   between normalized feature Gram matrices at the first three
   depths, weighted by 0.6. Multiply the combined term by 0.25.
   The phase term above also receives 0.25 when enabled at 1.
5. **Match distributions of frozen DINOv2-S features.** Split
   RGB regions into 256² patches, resize each to 224² and take
   normalized patch tokens from layers 3, 6, 9 and 12. Track
   separate running means and second moments for real and
   generated features in channel groups. The starting settings
   are 64 channels, retention 0.97 and covariance ridge 0.05.
   On Low, try 128 channels per group. The [width comparison](taiga_objectives.md#2026-12-24-update--dinov2-covariance-group-width)
   found small Low gains and higher patch FID on High.
   Use the Gaussian transport map to define a detached target for
   each generated token. Penalize RMS displacement with a weight
   of 0.2. Gradients pass through the current prediction. This
   uses training images and frozen DINO features. No benchmark
   features or Inception statistics enter training.
6. **Train small discriminators on the same feature maps.**
   Use hinge losses on three VGG depths and a DINOv2 token
   discriminator. At full strength the usual generator weights
   are 0.01 for the average VGG term and 0.0035 for DINOv2.
   Warm up adversarial supervision. The frozen feature networks
   and trainable discriminators are discarded at deployment.
7. **Optimize and evaluate after decay.** Use BF16 autocast,
   AdamW with betas (0.9, 0.99) for the decoder and (0.5, 0.99)
   for the discriminators, weight decay 0.01 and gradient norm
   clipping at 1 separately. The critic peak rate is 2.5e−5.
   Warm up the decoder, hold through the first half of the
   training clock and decay linearly to 1% of peak. Score both
   current and averaged weights when choosing a long checkpoint.
   The weight average updates once per eight optimizer steps.
   It is distinct from the averages of DINOv2 features.

[Loss study](taiga_objectives.md) ·
[Optimizer and coefficients](../../research/ar12_taiga/reconstruction_v2.py) ·
[Feature statistics](../../research/ar12_taiga/moments_v1.py) ·
[Feature critics](../../research/ar12_taiga/token_v1.py) ·
[Long-run driver](../../research/ar12_taiga/long_v1.py)

## Sampling and tiling

To reduce a four-call trajectory with shift 1.25 and correction
0.55 to three calls, try shift 5/6. This keeps the last positive
time at 5/17. At two calls, use the training-set calibration of
shift 2/3 and correction 0.77 and tune for the shorter trajectory.
Retain unit noise as a starting point and vary the seed in the
last full-set comparison.

Use a single noise field and a single global context per frame.
Keep window origins aligned on the 64-pixel grid. Include enough
neighboring cells for each block and write only the center of
each output tile. For minimum GPU memory, keep latents, statistics,
solver state, intermediate grids and final image in host RAM.
For speed, try leaving the solver and coarse field on the GPU
and move just wide feature grids. The [large-image tests](../../research/ar12_taiga/log.md#tiled-transfers-and-memory-on-4k-photos)
compare 512-pixel cores with the corresponding full reconstructions.
See the [inference study](taiga_inference.md) for Low channel
widths, kernel comparisons and host transfers.


## 2026-12-24 update · Reconstructing the six selected decoders

Use the [six selected checkpoints](taiga.md) to reproduce the
published scores. To retrain, follow the rows below in order
within each path. Each stage starts its own optimizer and clock.
The architecture labels such as 103M describe a predictor.
The total parameter counts include the RGB renderer. Use the
[training path script](../../scripts/analysis/ar12_taiga/training_path.py)
to emit the required fits, preflights, launch and export commands.
Run `python -I scripts/analysis/ar12_taiga/training_path.py` from
the repository root. See the [training instructions](../../docs/pipelines/taiga.md)
for the data, weights, latent geometry and cache formats.

### Deployment settings

Minutes include every training ancestor once for each package. The stages common to several packages count once in the combined total below. The sampling column shows inference settings. The last RGB stage can use a different number of calls.

| Package | Run | Checkpoint | Minutes | Parameters | Sampling | Noise |
|---|---|---|---:|---:|---|---:|
| H3 Low | 0192 | ema | 323 | 1.01 M | direct | 0 |
| H3 Medium | 0194 | model | 175 | 82.51 M | fixed RF readout | 1 |
| H3 High | 0188 | ema | 355 | 152.75 M | 2 calls, shift 2/3, correction 0.66 | 1 |
| FLUX.2 Low | 0193 | model | 328 | 0.46 M | direct | 0 |
| FLUX.2 Medium | 0191 | model | 355 | 153.03 M | 3 calls, shift 5/6, correction 0.55 | 0.3 |
| FLUX.2 High | 0189 | model | 355 | 553.22 M | 3 calls, shift 5/6, correction 0.4 | 0.75 |

### Last RGB stage

Batch and crop refer to the 1024² photo stream. Other streams can use different shapes. The margin adds surrounding context outside the RGB loss. The photo column gives the probability of drawing the base stream on an update. Groups count DINOv2 channels per covariance block. The phase column is the coefficient inside the perceptual term. The token column is the ratio of the DINOv2 adversarial weight to the VGG adversarial weight.

| Run | Seed | Warmup updates | Batch × crop | Margin | Base photos | Pixel L1 | Phase | Groups | Token |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0192 | 30109 | 384 | 16 × 256² | 0 | 74.0% | 1 | 2 | 128 | 0.35 |
| 0194 | 30109 | 384 | 8 × 256² | 0 | 74.0% | 1 | 1 | 128 | 0.35 |
| 0188 | 30109 | 384 | 4 × 256² | 0 | 74.0% | 0.65 | 0 | 64 | 0.35 |
| 0193 | 30109 | 384 | 16 × 256² | 0 | 74.0% | 1 | 2 | 128 | 0.35 |
| 0191 | 30109 | 384 | 4 × 256² | 64 | 35.0% | 0.65 | 0 | 64 | 0.35 |
| 0189 | 30109 | 384 | 3 × 256² | 64 | 35.0% | 0.65 | 0 | 64 | 0.35 |

### Training stages

28 distinct training stages · 1891 scheduled GPU minutes.
Each stage runs to the end even when the selected weights come from an earlier snapshot.
The budget excludes external pretraining, data preparation, preflights, fits and evaluation.

| Run | Source | Configuration | Initialization | Trainer | Minutes | Peak LR | Base crop |
|---|---|---|---|---|---:|---:|---:|
| 0060 | h3 | Ay compact | Ay Preview + fitted inputs | distribution_v1 | 40 | 0.0002 | 16 × 256² |
| 0094 | h3 | 4× from Ay compact | weights 0060 model | distribution_v1 | 60 | 0.00016 | 4 × 512² |
| 0132 | h3 | Narrow branch to 64 | weights 0094 model | long_v1 | 30 | 0.00016 | 16 × 256² |
| 0174 | h3 | Low middle 32 from 0132 | weights 0132 model | long_v1 | 18 | 0.00016 | 16 × 256² |
| 0192 | h3 | Low · 64-channel branches · 32 before 4× | weights 0174 model | long_v2 | 175 | 7e-05 | 16 × 256² |
| 0032 | h3 | Folded medium · all | Steppe h3 one-step | bridge_v1 | 25 | 2e-05 | 8 × 256² |
| 0086 | h3 | Extended one-pass | weights 0032 model | distribution_v1 | 60 | 1.2e-05 | 4 × 512² |
| 0160 | h3 | One call · 74% photos | weights 0086 model | long_v1 | 30 | 6e-06 | 8 × 256² |
| 0194 | h3 | Medium · one-call WiT | weights 0160 model | long_v2 | 60 | 4e-06 | 8 × 256² |
| 0056 | h3 | Final call + RGB | Steppe h3 base | distribution_v1 | 60 | 6e-06 | 8 × 256² |
| 0078 | h3 | DINO token critic | weights 0056 model | token_v1 | 60 | 4e-06 | 8 × 256² |
| 0106 | h3 | High two-call tuning | weights 0078 model | long_v1 | 60 | 3e-06 | 4 × 256² |
| 0188 | h3 | High · two calls | weights 0106 model | long_v2 | 175 | 2.5e-06 | 4 × 256² |
| 0007 | flux | Preview 128 | fresh weights | reconstruction_v1 | 20 | 0.0003 | 16 × 256² |
| 0019 | flux | Preview + residual | weights 0007 model | reconstruction_v2 | 15 | 0.00015 | 16 × 256² |
| 0047 | flux | Preview extension | weights 0019 model | distribution_v1 | 30 | 0.0002 | 16 × 256² |
| 0065 | flux | Direct 4× RGB | weights 0047 model | distribution_v1 | 40 | 0.0002 | 16 × 256² |
| 0137 | flux | 0 residual · keep trunk | weights 0065 model | long_v1 | 30 | 0.00016 | 16 × 256² |
| 0175 | flux | Low middle 32 from 0137 | weights 0137 model | long_v1 | 18 | 0.00016 | 16 × 256² |
| 0193 | flux | Low · no residual blocks · 32 before 4× | weights 0175 model | long_v2 | 175 | 7e-05 | 16 × 256² |
| 0057 | flux | Final call + RGB | Steppe flux base | distribution_v1 | 60 | 6e-06 | 8 × 256² |
| 0079 | flux | DINO token critic | weights 0057 model | token_v1 | 60 | 4e-06 | 8 × 256² |
| 0105 | flux | High with true borders | weights 0079 model | long_v1 | 60 | 3e-06 | 4 × 256² |
| 0191 | flux | Medium · 103M · three calls | weights 0105 model | long_v2 | 175 | 2.5e-06 | 4 × 256² |
| 0059 | flux | Velocity · large | FLUX.2 quality | latent_v1 | 60 | 4e-05 | 8 × 256² |
| 0083 | flux | Large flow + RGB | weights 0059 model | distribution_v1 | 60 | 6e-06 | 6 × 256² |
| 0115 | flux | Large + token critic | weights 0083 model | long_v1 | 60 | 3e-06 | 4 × 256² |
| 0189 | flux | High · 502M · 64 px border | weights 0115 model | long_v2 | 175 | 2e-06 | 3 × 256² |

### Runtime checks after training

Keep a full-frame context and a shared noise field even for
small tiles. At sizes divisible by 16 but not 64, the predictor
can encounter a partial attention window. Exclude out-of-frame
keys and stop the depthwise convolutions at the real boundary.
Repeating the final latent rows increased error on the bottom
and right edges. The current [inference implementation](../../src/stdev/vaes/taiga.py)
handles this by default. The [edge and tiling study](taiga_inference.md)
includes reference measurements.

Keep a second validation pass on samples directly from the
denoiser. A clean encoder mean of the rendered image can hide
fine texture carried by a generator code. Compare to the native
decoder on the identical input and repeat with a second decoder
seed. The [generated images study](taiga_generated.md) includes
a case where the pattern follows the input across seeds.

## 2026-12-24 update · First hour on another encoder

With a compatible Steppe donor from another encoder, fit the
base and context on 512 paired means. For a first one-hour
trial, begin with 30 minutes of velocity training at peak
8e−5, then train the final prediction and the Ay High renderer
on RGB for 30 minutes at peak 2e−5. Use the minute-30 weights
from the hour-long velocity schedule. On Axis v1 1k, 1024²,
raw optimized BF16, four calls at shift 1.25, correction 0.55,
unit noise, seed 917 and no HFF, switching halfway gave
1.5397 vs 2.0840 patch FID on H3 and 0.5312 vs 0.6358 on
FLUX.2 compared with continuing velocity to minute 60.
This is a starting schedule. The best point to switch remains
open. Keep each predictor with its own RGB renderer. Swapping
the renderers between training routes raised LPIPS in all
eight comparisons on the same 37 training crops.

See [matched training budgets and renderer exchanges](taiga_transfer.md#2026-12-24-update--transfer-with-equal-training-budgets) for the controlled comparison.
