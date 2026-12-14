# AR09 high-error roundtrips

## Setup on 2026-12-12

Find examples that maximize mean square error between an RGB image and
its reconstruction. These are lower bounds on the worst attainable
error. Errors on deliberately selected images answer a different
question from the [Axis v1 1k leaderboard](ar09_vae.md), sensitivity to
[latent noise](ar09_noise.md) and [DiT generation](ar09_generation.md).

Use the frozen full FLUX.2 and KVAE-2D-3.0 references, 30-minute raw
AR09 checkpoints and Qwen-Image 2.1 as an extra control. FLUX.2, KVAE
and these AR09 models have 32 channels at stride 8. Qwen uses 64 channels
at stride 16 and receives a constant opaque alpha channel. Optimize only
RGB and score only RGB. All tests use fp32, posterior means, one decoder
pass, no sampler and no HFF.

- 0074 and 0093 are fully local conversions of FLUX.2 without a teacher
  term. 0093 doubles the Gram loss coefficient.
- 0075 uses a FLUX.2 mean target with weight 0.02. 0082 and 0089 use
  KVAE initialization and KVAE targets. 0089 uses zero padding.
- 0022 is a scratch model with a hard block DCT. 0031 is a scratch
  model with DINO supervision and no DCT. They differ in multiple ways.

### Searches

Use seed 7251. All models receive identical starting bytes at each
size. Take derivatives through both directions of the frozen autoencoder
and both appearances of the input in the error. Optimize by projected
Adam ascent with moment coefficients 0.9 and 0.99, bias correction and
cosine step decay to 2.5% of the initial rate. Quantize the input and
clipped output to 8 bits on each forward pass, using an identity
derivative for rounding. Save the best measured iterate for each search.
All MSEs average over RGB channels and spatial positions on [0,1].

| Search | Starting point | Constraints | Initial step |
|---|---|---|---:|
| Unrestricted | Uniform noise, bilinear low-resolution noise, Axis 0350 | Any RGB bytes, best of three independent paths | 0.065 |
| Repeating | One random 8×8 tile | Each phase shares its RGB values across all copies | 0.065 |
| Portrait | Axis 0350 with bounded uniform noise | At most 8 code values per channel from clean | 2/255 |
| Circuit board | Axis 0841 with bounded uniform noise | At most 8 code values per channel from clean | 2/255 |

The 256² crops start at (254, 97) for 0350 and (374, 32) for 0841.
The 128² experiment uses their central 128². Each crop is encoded on
its own. This changes boundary conditions relative to cropping the
full-frame reconstruction. The photo objective compares the changed
input with its own decode. Also measure output change between the clean
and modified roundtrips. The ±8 constraint can allow visible changes.

### Independent checks and files

Reload the PNGs on CPU, use the public evaluation path and recompute
all scores from saved bytes. Evaluate every optimized input on every
model. Include uniform and binary RGB noise, a random repeating pattern,
the two clean images and their initial noisy versions. For each free
winner, also roll diagonally by one or eight pixels and permute the
RGB triples. For repeating patterns, permute the triples inside a tile
and repeat it. For photos, shuffle the RGB perturbations as
three-component vectors among pixels with identical allowed step
ranges. This preserves the full distribution of color changes and
exact input RMS without clipping. Check every shuffled pair.

The fraction of variance explained by one repeating 8×8 tile is the
energy of the mean tile divided by input energy, after subtracting
the spatial mean separately in each color channel. Correlation uses
the dot product of similarly centered inputs and outputs divided by
the product of their norms. For a contrast reversal the correlation
is negative. This can raise MSE above the error of a flat gray
reconstruction. The center MSE uses the middle half of each axis.

The plots and original PNGs are under
`dev/ar09_vae/images/worst-case/<tag>/`. Open `free.png`, `repeat8.png`,
`portrait.png`, `circuit.png`, `transfer.png` and `spatial.png`.
`results.csv` includes all replayed cases. `maxima.csv` selects the largest
measured MSE per target over every input, including controls and images
optimized on other models. The corresponding pairs are
`<target>/max.png` and `<target>/max_decoded.png`.
Raw search trajectories and every replay output live in
`outputs/analysis/ar09_vae/worst_case/<tag>/`.

### Circuit traces

At the known frequency 253/2048 cycles per pixel, measure the complex
amplitude on each row after mean subtraction and a Hann taper. The
[phase test](../../scripts/analysis/ar09_vae/worst_phase.py) divides the
summed cross-spectrum by summed input power. The real part measures
recovered contrast in phase with the input. Phase near 180° indicates
a reversal of contrast. As a spatial check, compare columns 6…W−7
of the input with decoded columns offset by −5 through +5 pixels.
Use the same region at every offset. These comparisons do not affect
the main scores. The chart in `phase.png` shows the middle 64×64 pixels
of each crop and mean brightness by column over those 64 rows.

### Translation test

Use the 128² subset of 0074, 0075, 0022 and 0031 for this check.

Use the [shift sweep](../../scripts/analysis/ar09_vae/worst_shift.py) to
roll a fixed optimized image by 1 through 16 pixels horizontally,
vertically or along both axes. Undo the translation on the decode so
every comparison uses the same original points. Compute PSNR on the
central quarter of the area, subtract the unshifted score, then average
over three directions. For the portrait, subtract the change measured
on the clean version of that photo as well. A small gain means a failure
persists. A large gain means it depends on precise pixel placement.
Roll applies only to the test input. The windows inside the local
models never wrap. The center crop reduces border effects but does
not isolate them completely, especially with global reference models.

### Broader photo check

The [photo test](../../scripts/analysis/ar09_vae/worst_photos.py) uses 16 center
crops at 256². Choose the middle index of each of 16 equal intervals
of Axis v1 using floor((i + 0.5) × 1000 / 16). Neither of the two
illustrative images is in this panel. Test ±2 and ±8 code values per
channel. Use a single 32-step search per image and budget with its
own uniform start and initial step of a quarter of the budget. The
two limits use the same normalized noise direction. A separate CPU
process replays all images and their shuffled controls. Average PSNR
per image in dB. All trials use the same images and seeds for every
model. This small panel measures sensitivity, with no training on
these inputs.

### Reproduction

Run sequentially or split models across workers. Complete all searches
for a given tag before starting the [transfer test](../../scripts/analysis/ar09_vae/worst_transfer.py).
The [optimizer](../../scripts/analysis/ar09_vae/worst_case.py) checks
its differentiable forward against the public interface and the
[report generator](../../scripts/analysis/ar09_vae/worst_report.py)
checks saved scores and image tiles.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
folder=scripts/analysis/ar09_vae
models=(flux2 kvae 0074 0093 0075 0082 0089 0022 0031 qwen)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/worst_case.py" --device cpu --tag rgb128 --steps 96 --batch 3 --size 128 "${models[@]}"
.venv/bin/python -I "$folder/worst_case.py" --device cuda --tag rgb256 --steps 192 --batch 2 --size 256 "${models[@]}"
.venv/bin/python -I "$folder/worst_photos.py" search --device cuda "${models[@]}"
export CUDA_VISIBLE_DEVICES=""
for tag in rgb128 rgb256; do
    .venv/bin/python -I "$folder/worst_transfer.py" --tag "$tag" "${models[@]}"
    .venv/bin/python -I "$folder/worst_report.py" --tag "$tag"
    .venv/bin/python -I "$folder/worst_phase.py" --tag "$tag"
    .venv/bin/python -I "$folder/worst_curves.py" --tag "$tag"
done
.venv/bin/python -I "$folder/worst_shift.py" --tag rgb128 0074 0075 0022 0031
.venv/bin/python -I "$folder/worst_shift.py" --tag rgb128 --plot 0074 0075 0022 0031
.venv/bin/python -I "$folder/worst_photos.py" replay "${models[@]}"
.venv/bin/python -I "$folder/worst_photos.py" report "${models[@]}"
```

## 128² results on CPU

All ten optimizers ran for 96 steps. Replaying all 1,270 pairs
independently changes MSE on each saved optimum by at most 1.10e−6.
Free is the best of three independent starts on that VAE. Permuted,
+1 and +8 are the same free winner with its RGB pixels shuffled or
rolled diagonally by the indicated amount. All five scores are MSE.
The last two columns give PSNR before and after each model's own ±8
search. Raw posterior means, no HFF, 8-bit RGB.

| VAE | Free ↑ | Permuted | +1 px | +8 px | 8×8 tile | Portrait dB | Circuit dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 0.4242 | 0.2106 | 0.2053 | 0.3313 | 0.3728 | 36.68 → 14.27 | 27.28 → 10.83 |
| KVAE | 0.4103 | 0.2173 | 0.2366 | 0.3510 | 0.3197 | 36.75 → 18.57 | 30.08 → 6.76 |
| 0074 | 0.4566 | 0.2340 | 0.2413 | 0.3822 | 0.4426 | 40.14 → 21.77 | 27.30 → 13.64 |
| 0093 | 0.4664 | 0.2379 | 0.2395 | 0.3827 | 0.3126 | 39.88 → 19.85 | 27.37 → 13.36 |
| 0075 | 0.4560 | 0.2328 | 0.2378 | 0.3846 | 0.4052 | 39.48 → 19.06 | 27.92 → 13.67 |
| 0082 | 0.4947 | 0.2103 | 0.2194 | 0.4310 | 0.3388 | 39.31 → 21.71 | 32.68 → 7.91 |
| 0089 | 0.5156 | 0.2177 | 0.2361 | 0.4292 | 0.3320 | 39.02 → 22.08 | 31.48 → 11.26 |
| 0022 | 0.3052 | 0.1972 | 0.2114 | 0.2954 | 0.2746 | 36.64 → 23.98 | 39.21 → 23.01 |
| 0031 | 0.2863 | 0.2015 | 0.2271 | 0.2783 | 0.2502 | 33.97 → 20.77 | 33.29 → 26.37 |
| QI 2.1 | 0.4324 | 0.2075 | 0.2735 | 0.3404 | 0.3224 | 36.82 → 22.87 | 21.03 → 9.49 |

The largest measured MSE across all inputs matches the model's own
free winner for nine targets. On 0075 the tile optimized for 0074
scores even higher, at 0.4653. The 0074 and 0093 free images transfer
strongly to one another at MSE 0.451 in either direction. A single
8×8 tile explains just 0.66–3.03% of free-input variance across the
ten VAEs. An eight-pixel shift preserves much more of the failure
than a one-pixel shift. This points to grid alignment even for inputs
that look irregular.

On the circuit crop, the phase change between original and optimized
inputs is below 0.53 degrees for every search. The phase changes by
179.44° on decoding the KVAE example and −179.48° for 0082. Comparing
against the decode shifted horizontally by four pixels lowers MSE
from 0.2157 to 0.0125 on KVAE and from 0.1638 to 0.0033 on 0082.
These changes use the fixed interior, with six columns excluded at
each end. QI 2.1 fills most of the region with purple. Both scratch
models preserve the phase within 0.3°. Their weaker results on
natural reconstruction and DiT generation still stand.

For FLUX.2 on the portrait, the optimized image changes the RGB
decode by 48.96 levels RMS. Shuffling the same RGB displacements
reduces that to 6.89. For KVAE on the circuit, the corresponding
changes are 107.99 and 5.03 levels. Inspect `rgb128/phase.png`,
`rgb128/portrait.png` and `rgb128/transfer.png` under the folder above.

## 256² results on 2026-12-12

The same six searches per model, now at 192 steps on a GPU. All
values in the table are independent CPU replays using the same scoring
rules as the 128² table. The largest absolute change in MSE across
all 60 optimized cases is 0.000051. Each model sees 127 inputs.
Resolution, crop content and search length change together.

| VAE | Free ↑ | Permuted | +1 px | +8 px | 8×8 tile | Portrait dB | Circuit dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 0.4951 | 0.2040 | 0.1985 | 0.3323 | 0.3316 | 37.62 → 8.15 | 26.41 → 6.45 |
| KVAE | 0.5374 | 0.2067 | 0.1943 | 0.3090 | 0.2936 | 38.27 → 13.11 | 29.82 → 5.00 |
| 0074 | 0.4850 | 0.2384 | 0.2501 | 0.4218 | 0.2754 | 40.02 → 17.06 | 23.21 → 11.97 |
| 0093 | 0.4902 | 0.2485 | 0.2508 | 0.4394 | 0.2737 | 39.80 → 16.08 | 23.37 → 11.47 |
| 0075 | 0.4888 | 0.2440 | 0.2477 | 0.4453 | 0.3221 | 39.51 → 13.25 | 23.56 → 11.80 |
| 0082 | 0.5438 | 0.2233 | 0.2200 | 0.5019 | 0.2538 | 39.24 → 10.93 | 27.91 → 8.47 |
| 0089 | 0.5785 | 0.2260 | 0.2299 | 0.5142 | 0.2773 | 39.11 → 19.00 | 29.09 → 9.88 |
| 0022 | 0.3086 | 0.2000 | 0.2159 | 0.3031 | 0.2812 | 37.83 → 22.88 | 39.47 → 22.46 |
| 0031 | 0.3057 | 0.2054 | 0.2302 | 0.2999 | 0.2563 | 35.83 → 19.63 | 34.02 → 26.38 |
| QI 2.1 | 0.4375 | 0.2070 | 0.2688 | 0.3594 | 0.3708 | 36.98 → 19.16 | 22.93 → 9.30 |

For every model, the worst input found in this panel is its own
unrestricted winner. The free images transfer strongly between the
FLUX.2-derived local models (0074 scores 0.4771 on 0093) and between
the KVAE-derived models (0082 scores 0.5191 on 0089). The strongest
off-model free searches score 0.2635 and 0.2717 on the released FLUX.2
and KVAE respectively. Inspect `rgb256/transfer.png` and the
[search curves](../../scripts/analysis/ar09_vae/worst_curves.py) in
`rgb256/curves.png`.

The circuit test reproduces the contrast reversal on the real pattern.
For the KVAE input the perturbation moves the dominant component by
−0.36°, then the decode moves it by −178.57°. On the scratch models
the decoded phase stays within 0.23° of the input. This motivates
checking learned upsampling phases on actual images, noise and the
unchanged Axis benchmark. Keep the synthetic input search separate
from the training objective.

## Bounded photo check on 2026-12-12

The [photo check](../../scripts/analysis/ar09_vae/worst_photos.py) used
16 evenly spaced Axis v1 1k center crops at 256², 32 updates per image
and per bound, pixel values rounded to bytes. Model settings follow
the setup above. Each row gives the mean per-image PSNR in dB. Shuffling
permutes the optimized input changes spatially, with clipping where
needed. The clean and shuffled columns use the same frozen weights as
the optimized columns. Independent CPU replay of 320 optimized inputs
agreed with the GPU MSEs to within 0.000019.

| Model | Clean | ±2 shuffled | ±2 optimized | ±8 shuffled | ±8 optimized |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 34.26 | 33.02 | 25.68 | 27.94 | 16.42 |
| KVAE | 34.75 | 33.88 | 28.55 | 29.34 | 20.95 |
| 0074 | 36.25 | 34.89 | 31.23 | 29.46 | 23.38 |
| 0093 | 36.02 | 34.70 | 30.93 | 29.34 | 22.63 |
| 0075 | 35.80 | 34.53 | 30.54 | 29.37 | 22.60 |
| 0082 | 35.69 | 34.44 | 30.43 | 29.22 | 23.67 |
| 0089 | 35.53 | 34.32 | 30.69 | 29.17 | 23.62 |
| 0022 | 34.51 | 33.48 | 30.46 | 28.89 | 24.37 |
| 0031 | 33.10 | 32.36 | 27.35 | 28.61 | 21.53 |
| QI 2.1 | 33.21 | 32.25 | 28.16 | 28.22 | 23.36 |

At both budgets, optimized perturbations caused more error than shuffling
for every tested model and crop. The local FLUX.2 variants lost less than
the released model. In particular 0074 lost 3.66 dB relative to shuffling
at ±2/255, versus 7.34 dB for FLUX.2. The DCT model 0022 held up well
here despite its grid effect with latent noise. The input and latent
tests measure different failure modes. Keep these results descriptive.
The main search continues with the standard Axis objective.

Reproduce with the commands below. The PNG and CSV are in
`dev/ar09_vae/images/worst-case/photos256/`.

```bash
models=(flux2 kvae 0074 0093 0075 0082 0089 0022 0031 qwen)
program=scripts/analysis/ar09_vae/worst_photos.py
.venv/bin/python -I "$program" search --device cuda --count 16 --steps 32 --batch 2 "${models[@]}"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$program" replay "${models[@]}"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$program" report "${models[@]}"
```
