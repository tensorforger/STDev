# Did AR09 test a fixed KVAE encoder with a new local WiT decoder?

2026-12-13, requested by the project owner. The [follow-up](#follow-up-on-2026-12-13) tests both frozen encoders directly.

## Initial answer from rounds 1–35

No full AR09 run trained a fresh WiT decoder exclusively on codes from a frozen KVAE encoder.
The closest run, 0134, jointly trained a local FLUX.2 encoder and a fresh WiT decoder.
Its 6.51 ms decoder was about 13× faster than 0133's 87.29 ms local KVAE decoder.
The speed difference is well supported. The quality of the proposed pair remains open.
Freezing the encoder and preserving its exact preprocessing and scaling fixes the
latent learning problem for the AR09 DiT and Steppe. Decoded image quality can still
change substantially. The first comparison I would make is a decoder replacement on
0133, using the existing downstream weights.

## Evidence

[AR09 round 34](../ar09_vae/log.md#round-34--axis-v1-1k-120-minutes)
and [released controls](../../reports/vaes/ar09_generation.md#update-2026-12-12--released-kvae-and-local-flux2-controls).
Reconstruction uses Axis v1 1k 1024², raw VAE weights and posterior means, no HFF.
Decoder latency is batch one, bf16, RTX 5090. The generation column uses a separate
21.925M DiT per encoder, 15,136 updates, EMA 0.999, Imagenette 128², 3,925 generations,
24 uniform Euler steps, no guidance or HFF.

| Encoder and decoder | Decode ms | Roundtrip patch_fid | DiT FID |
|---|---:|---:|---:|
| FLUX.2 full released | 123.97 | 0.7150 | 116.52 |
| KVAE-2D-3.0 released | 204.21 | 1.7010 | 108.88 |
| 0129 local FLUX.2 pair | 80.76 | 0.2928 | 124.32 |
| 0133 local KVAE pair | 87.29 | 0.3076 | 122.35 |
| 0134 local FLUX.2 encoder and new WiT decoder | 6.51 | 0.6663 | 143.82 |

[0134](../ar09_vae/runs/run_0134.py) updates the 34.43M encoder at 5e−6 and
the 10.14M decoder at 3e−4. Only the FLUX.2 teacher is frozen.
[The comparison with 0129](../../reports/vaes/ar09_vae.md#what-changes-with-initialization)
also changes Gram weight, decoder initialization and training throughput. It cannot
assign a quality penalty to the decoder alone. Three timing replays on the same weights
give median batch-one decoder times of 90.03 ms for 0133 and 6.54 ms for 0134.
These are decoder timings. The sampler still incurs its own cost.

[Six CPU pilots](../../reports/vaes/ar09_generation.md#2026-12-13--training-a-small-decoder-with-teacher-codes)
did feed original KVAE or 0133 codes to a fresh WiT decoder, on at most one
example in four for 1,024 updates. The other three used the changing scratch encoder.
Full substitution on that quarter improved PSNR decoding 0133 codes
from 17.56 to 23.31 dB on 192 held-out 128² crops. This only tests early compatibility.

## Plan before the follow-up

The owner now permits global encoding and prioritizes decoder latency and locality.
A local decoder can tile a fixed latent grid even if the encoder was global.
A global encoder can still make the codes depend on distant pixels. Use the same
full-image encoding context in training and evaluation. [The crop comparison](../../reports/vaes/ar09_vae.md#2026-12-12--how-much-teacher-context-is-unavailable-to-a-local-student)
found a relative change of 17.97% in the central KVAE means between 512²
and 1024² inputs, compared with under 0.01% for local 0089.

For a controlled test, keep the 0133 encoder fixed and train a new local WiT decoder
on its codes for every example. KL on a frozen posterior is constant. Use the same
raw code convention and training-set normalization at inference. Decode identical
posterior means, identical DiT samples and identical [Steppe predictions](../../reports/vaes/ar09_steppe.md#2026-12-13--steppe-2-on-axis-v1-1k)
with each decoder. The raw Steppe reference is 1.9906 patch_fid at 120 minutes on
Axis v1 1k 512² → 1024², Euler 30, shift 2, temperature 1, seed zero, no HFF.
Compare noise sensitivity, fine detail and eight-pixel steps alongside the main
metrics. Changing to the released encoder requires its own compatible DiT and
Steppe. The released KVAE DiT already exists. The corresponding Steppe has
not been trained in AR09. No new training was launched for this answer.

## Follow-up on 2026-12-13

[Round 36](../../reports/vaes/ar09_frozen_decoders.md) tested the exact
construction. The 10M local WiT on the released encoder scored 3.1041
patch_fid on Axis v1 1k, versus 0.9312 on the local 0133 encoder. The
original pairs scored 1.7010 and 0.3076. Raw bf16 weights, posterior means,
1024² RGB and no HFF. The best small decoder takes 6.58 ms per image.

On identical 120-minute Steppe outputs from 0133, the swap increases
patch_fid from 1.9906 to 2.7678. The same five-minute DiT's FID increases
from 122.35 to 134.89. The latent learning task is unchanged in both tests.
Global encoder statistics shift the tone recovered by the local decoder.
Unfreezing the released encoder for 256 matched updates improved its
patch_fid to 3.0470, still far behind the fully local pair. Keep the
original 0133 for quality and 0141 for low latency. The report includes
the decoder margins, normalization intervention and downstream protocols.

## One-hour continuation on 2026-12-13

[Round 37](../../reports/vaes/ar09_responses.md) changes the speed
recommendation to 0144. Running 0141 for another hour with the 0133
encoder frozen and an auxiliary teacher target improved patch_fid
from 0.9312 to 0.7135 at 6.52 ms per decode, on the same Axis protocol.
Releasing the final encoder blocks after 20 minutes and the rest after
40 minutes gave 0.6596 with clean teaching and 0.6553 with Gaussian
inputs. The raw tuned checkpoints require posterior means. Sampling
revealed a large variance error, fixed in a diagnostic by restoring
only the 32 outputs that predict log variance.

On the same 0133 Steppe predictions the frozen continuation gives
2.5254, against 1.9906 with the original 0133 decoder. Its DiT FID
is 134.65 against 122.35. Preserving the encoder makes it possible
to share all downstream weights and codes exactly. It cannot guarantee
that the fast decoder renders plausible details from generated codes.
The report isolates this with swaps of low and high frequencies and
compares fresh DiTs for the three changed encoders.

Crossing all four encoders and five decoders on each Axis benchmark
shows that 0144 leads the fast decoders for every encoder. Using it
with 0146 gives 0.6335 reconstruction patch_fid, or 0.6352 with the
restored sampled posterior. For 2× with the existing 0133 Steppe,
encoder 0147 gives 2.4145 with 0144 or 1.9275 with the original 0133
decoder. Clean 0145 already gives 2.4207 and 1.9321. Under identical
0133 DiT outputs, replacing 0144's fine detail with the original
decoder's recovers 88% of the FID gap. Boosting the amount of detail
alone worsens FID. The [full comparison](../../reports/vaes/ar09_responses.md)
includes the fixed predictions, fresh DiTs and sampling caveat.
