# FLUX.2 to AyVAE transfer pilot

2026-12-18 · 8 × RTX 5090 · [Reproduction](../../docs/pipelines/ayvae.md#flux2-rgb-translator-pilot)

## Decision

The hour-long flow is useful for local detail. Retain native decoding for higher PSNR and lower whole-image FID. The three one-step transfers learned, but none reached native quality. Under this short budget the 103M student is close to the 503M one. Test a stronger initialization before committing to eight groups. The existing large student and flow have compatible shapes, so one candidate is to start the large RF transfer from the tuned translator and transplant just the guidance projection. This experiment used the existing one-step backbones throughout.

## Axis v1 1k

Same-resolution RGB 1024² posterior means, FLUX.2 small-decoder encoder, Ay RGB teacher decoder, null HFF, guidance 1. All learned translators use BF16 EMA exports, Gaussian seed 0 in eight recurring slots. Flow uses four corrected calls with shift 1.25 and correction 0.55. RF uses one Euler call. All rows use the same 1,000 images. One run per model.

| Model | Patch FID ↓ | FID ↓ | PSNR dB ↑ | Chroma ΔE00 ↓ |
|---|---:|---:|---:|---:|
| FLUX.2 small native | 0.6805 | 0.7821 | 36.53 | 1.123 |
| Ay RGB oracle | 0.2945 | 0.1853 | 38.44 | 0.837 |
| 3×3 ridge only | 16.2190 | 24.9947 | 22.88 | 6.007 |
| 502M flow at 35 min | 0.6775 | 1.5402 | 35.15 | 1.456 |
| 502M flow at 60 min | 0.5421 | 1.0621 | 35.94 | 1.247 |
| 503M RF | 1.0260 | 2.3766 | 34.27 | 1.546 |
| 103M RF | 1.0818 | 2.4683 | 34.15 | 1.521 |
| 20M RF | 1.6039 | 3.4232 | 33.06 | 1.723 |

## Cost

| Phase | Wall time | GPU allocation |
|---|---:|---|
| Encode training, validation and Axis inputs | 3m58s | 8 |
| Flow including startup and export | 60m21s | 8 |
| Shared guided teacher targets | 4m53s | 8 |
| Three simultaneous RF transfers | 12m20s | 4 + 3 + 1 |
| Full Axis including references and 35-minute flow | 14m44s | 8 independent jobs |

Ridge calibration ran during encoding. Total through student export was 81m32s per group or about 10h52m for eight. Full evaluation raised the pilot to 96m16s. This excludes setup, a failed 11m24s launch due to mismatched clock tensor types, and storage transfer. Final weights took about 29s to back up and can overlap the next phase. No fresh source downloads were needed beyond the FLUX.2 codec.

A 35-minute flow plus the measured overhead projects to 56m32s per group or 7h32m across eight. This leaves about 3m28s per group for additional work. Budget a small validation panel during training and full Axis separately. If the same full evaluation must fit, the base allowance falls below 24 minutes. The short schedule is a projection. We evaluated an intermediate checkpoint of the longer run before completing decay, and only generated student targets from the 60-minute model. FLUX.2 also has an unusually convenient matching spatial grid. Other encoders, data provisioning and model sizes may cost more.

## Transfer and curves

Training uses 8,192 matched crops from 5,069 cached files, with 3,041 crops from 4KLSDB, 2,588 Danbooru and 2,563 ReLAION. An additional 128 files serve as fixed validation, with no shared filename hashes. OpenCV emitted premature JPEG end warnings during encoding but completed the requested count. The RGB-only pilot has no transparent, multiresolution or generated-latent test.

The [translator](../../src/stdev/pipelines/ayvae/translator.py) packs 2×2 FLUX.2 neighborhoods and fits a 3×3 ridge skip on 512 training crops in standardized Ay RGB space. The base starts at raw pretrain step 165351. Existing RGB source weights are repeated over the four phases and divided by four. All layers train with AdamW (0.9, 0.95), weight decay 0.01, gradient clipping 1, EMA 0.98 and linear decay to 10% over the second half. Flow uses global batch 8, peak 0.0006, 300 warmup steps, logit-normal times with 15% pure noise and 10% measured HFF dropout. Stop after at least 25 minutes if the best held-out loss improved less than 0.3% over 15 minutes. It never triggered.

| Minutes | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flow EMA velocity MSE | 1.6422 | .4699 | .4107 | .3914 | .3811 | .3738 | .3686 | .3625 | .3570 | .3523 | .3484 | .3452 | .3430 |

Flow validation uses null HFF with fixed noise and times 0.125, 0.375, 0.625 and 1. RF validation measures error against teacher endpoints with fixed starts and mixed guidance. The objectives differ.

RF uses 2,048 training and 128 validation targets from the final flow. HFF is 45% measured, 45% random and 10% null in expectation. Half of non-null cases use uniform guidance from 1 to 2. All students start from pure noise matched to the teacher. Parents are the RF EMA and two double-DMD EMAs. Peak LR 0.0003, 50 warmup steps and global batches 4, 6 and 4 respectively.

| RF EMA MSE | Start | 2 min | 4 min | 6 min | 8 min | 10 min | 12 min | Updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 503M | 1.2802 | .4194 | .2631 | .1776 | .1253 | .0980 | .0853 | 1063 |
| 103M | 1.2875 | .3670 | .2503 | .1860 | .1504 | .1313 | .1223 | 2499 |
| 20M | 1.2449 | .4286 | .3387 | .2886 | .2554 | .2370 | .2280 | 3986 |

R2 size-verified inference weights are in `checkpoints/ayvae_flux_v1_{flow,rf,100,20}/final.safetensors` and `checkpoints/ayvae_flux_v1_flow/minute_035.safetensors`. Each contains its calibration. Per-run curves and TensorBoard events are in `outputs/training/ayvae_flux_v1_*/`. The [gallery](../../scripts/analysis/ayvae_scaling/translator_gallery.py) writes `outputs/analysis/ayvae_flux_v1/index.html` with 30 matched inspections and plots.

## 2026-12-18 · Quality refinement and paired raw / EMA sweep

Use **90-minute EMA, four corrected calls, zero initial residual** as the reconstruction default. Unit noise gives the best patch FID. The whole-image FID margin over native at zero is only 0.0103 on Axis v1 1k. This is a single benchmark used for selection, without an independent confirmation set.

Only EMA survived the pilot. The next 30 minutes started from that BF16 export with a fresh AdamW optimizer, the same pairs, reshuffled order, 100-step warmup to 0.0001 and linear decay over the final two thirds to 0.00001. Fixed validation MSE fell from 0.34299 to 0.33786 over 2,770 additional updates. Both exports are from that final step. R2 copies were size verified under `checkpoints/ayvae_flux_v1_quality/{final,raw}.safetensors` with EMA in final. [Reproduction](../../docs/pipelines/ayvae.md#quality-refinement).

Same RGB Axis benchmark, seed 0, null HFF, shift 1.25, correction 0.55. Noise multiplies only the Gaussian start, leaving the full time grid intact. At zero noise the added training reduced FID from 0.8562 to 0.7719. At fixed final EMA, reducing noise from one to zero improved PSNR by 0.735 dB and cost 0.0750 patch FID.

| Weights | Calls | Noise | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Native FLUX.2 | — | — | 0.6805 | 0.7821 | 36.5341 | 1.1227 |
| 60m EMA | 4 | 1 | 0.5421 | 1.0621 | 35.9357 | 1.2469 |
| 60m EMA | 4 | 0.0 | 0.6094 | 0.8562 | 36.6641 | 1.1293 |
| 90m EMA | 4 | 1.0 | 0.5141 | 0.9567 | 36.0842 | 1.2087 |
| 90m EMA | 4 | 0.0 | 0.5891 | 0.7719 | 36.8188 | 1.0931 |
| 90m EMA | 4 | 0.2 | 0.5831 | 0.7777 | 36.7896 | 1.0973 |
| 90m EMA | 6 | 0.2 | 0.5887 | 0.7862 | 36.7700 | 1.1014 |
| 90m EMA | 4 | 0.3 | 0.5767 | 0.7834 | 36.7532 | 1.1026 |
| 90m EMA | 4 | 0.4 | 0.5675 | 0.7943 | 36.7024 | 1.1101 |
| 90m EMA | 6 | 0.4 | 0.5702 | 0.8069 | 36.6695 | 1.1159 |
| 90m EMA | 4 | 0.6 | 0.5461 | 0.8276 | 36.5561 | 1.1323 |
| 90m EMA | 6 | 0.6 | 0.5447 | 0.8444 | 36.5017 | 1.1410 |
| 90m EMA | 4 | 0.8 | 0.5250 | 0.8792 | 36.3499 | 1.1648 |
| 90m EMA | 6 | 0.0 | 0.5956 | 0.7796 | 36.8036 | 1.0967 |
| 90m EMA | 6 | 1.0 | 0.5153 | 0.9962 | 35.9648 | 1.2272 |
| 90m raw | 4 | 0.0 | 0.5917 | 0.7764 | 36.8261 | 1.0926 |
| 90m raw | 4 | 0.2 | 0.5858 | 0.7820 | 36.7960 | 1.0970 |
| 90m raw | 4 | 0.4 | 0.5697 | 0.7997 | 36.7078 | 1.1099 |
| 90m raw | 4 | 0.6 | 0.5491 | 0.8316 | 36.5604 | 1.1319 |
| 90m raw | 4 | 0.8 | 0.5295 | 0.8828 | 36.3530 | 1.1643 |
| 90m raw | 4 | 1.0 | 0.5180 | 0.9596 | 36.0869 | 1.2078 |

The [ridge diagnostic](../../scripts/analysis/ayvae_scaling/translator_ridge.py) fit one 3×3 kernel per 2×2 phase versus a shared kernel on 512 training crops. On the 128 holdouts, sampling every third site as in calibration, standardized Ay latent MSE decreased from 0.234347 to 0.234023 (0.14%). No downstream model was trained with the four kernels. Keep the shared base. The learned branch independently packs 2×2 inputs. [Selectable visual comparison](../../scripts/analysis/ayvae_scaling/translator_quality.py) covers 30 fixed crops.

## 2026-12-18 · Decode latency

[Timing script](../../scripts/analysis/ayvae_scaling/translator_speed.py) on one RTX 5090, batch one, 1024², eager BF16, channels-last translator weights. Median of ten synchronized warm calls after five warmups per path. Inputs are normalized FLUX.2 latents resident on GPU. Model loading, encoding, disk, host transfers and preparation of the reusable opaque alpha code are excluded. Each full path was timed independently. Native small and full took 90.5 and 127.4 ms respectively. Medium WiT alone took 6.9 ms and high RGB alone 84.9 ms.

| EMA translator | Translation ms | With Ay medium ms |
|---|---:|---:|
| 90m base, 4 calls | 594.8 | 603.1 |
| 90m base, forced 1 call | 149.2 | 156.6 |
| 503M RF, 1 call | 149.5 | 156.9 |
| 103M RF, 1 call | 35.4 | 43.1 |
| 20M RF, 1 call | 11.5 | 19.2 |

Base starts from zero, shift 1.25, correction 0.55. RF uses unit Gaussian noise and guidance 1. All use null HFF. Four calls plus high RGB, the path used for the preceding quality results, took 678.2 ms. No quality evaluation was run for the medium path or forced one-call base. Raw timings are in `outputs/analysis/ayvae_flux_v1/speed.json`.

## 2026-12-18 · Direct 102M training, q012

One matched round, four independent 45-minute runs on two 5090s each. The 102,217,072 parameter architecture has 16 blocks of width 576, a 320-channel packed source encoder and the pilot ridge skip. Warm runs initialize from raw pre-DMD `ayvae_s100m_v1` with its guidance embedding at CFG 1 folded into the time projection bias. Random runs share the same architecture and ridge calibration. No translator teacher targets. Each model used 16,384 aligned examples including 8,192 new mirrored crops of the same training sources. Some cached JPEGs triggered premature end warnings, and all requested crops encoded. Validation kept the pilot's 128 separate sources. Additional encoding took 3m30s, training 45m20s, and full concurrent Axis evaluation 5m34s.

Global batch four, LR 0.0006 after 300 warmup steps, linear decay to 0.00006 during the second half, AdamW and EMA as in the pilot. Both objectives use measured HFF with 10% dropout. Flow uses the pilot time distribution. Regression minimizes standardized residual MSE with a zero input and unit time. Checkpoints predict negative residual for compatibility with one Euler call. Fixed wall time produced 9,650 / 9,545 updates with warm flow / regression and 9,527 / 9,565 from random initialization. Validation MSE was still improving in all four at the cutoff.

Axis v1 1k RGB 1024² with Ay High RGB, EMA, null HFF, zero initial noise, corrected flow shift 1.25 and correction 0.55. RF reference uses unit noise and its original 12-minute budget. Native uses the FLUX.2 small decoder.

| Model | Calls | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|
| Native | — | .6805 | .7821 | 36.534 | 1.123 |
| 502M refined | 4 | .5891 | .7719 | 36.819 | 1.093 |
| 103M RF | 1 | 1.0818 | 2.4683 | 34.152 | 1.521 |
| Warm flow | 1 | .8424 | 1.3914 | 35.974 | 1.241 |
| Warm flow | 2 | .7860 | 1.2422 | 36.129 | 1.210 |
| Warm flow | 4 | .7820 | 1.2085 | 36.134 | 1.208 |
| Warm regression | 1 | .8445 | 1.2840 | 35.968 | 1.203 |
| Random flow | 1 | .9726 | 2.0130 | 34.729 | 1.502 |
| Random flow | 2 | .9072 | 1.6229 | 35.020 | 1.462 |
| Random flow | 4 | .8982 | 1.5574 | 34.982 | 1.472 |
| Random regression | 1 | 1.0146 | 1.7650 | 35.344 | 1.309 |

**Decision.** Continue with warm flow at two calls for speed, warm regression for a one-call baseline. Neither meets the targets of .62 patch FID, .82 FID and 36.70 dB. The warm initialization advantage is consistent across objectives. This single seed and schedule cannot establish the compact capacity ceiling. The RF comparison also changes the data, compute and inference noise. Do not attribute its gap solely to teacher supervision.

[Launcher](../../scripts/pipelines/ayvae/translator_round.sh) and [instructions](../../docs/pipelines/ayvae.md#direct-compact-comparison-q012). R2 size-verified final EMA and raw files are in `checkpoints/ayvae_flux_v1_q012{warmflow,warmreg,randomflow,randomreg}/{final,raw}.safetensors`. Local curves and TensorBoard are in the corresponding training folders. Selectable gallery at `outputs/analysis/ayvae_flux_v1/compact.html`.

[Latency](../../scripts/analysis/ayvae_scaling/translator_speed.py) with `--compact`, same batch-one protocol as above. Median milliseconds, native small 90.6 and full 127.5. Medium quality is unmeasured here.

| Warm trial | Translation | With High RGB | With Medium |
|---|---:|---:|---:|
| Regression | 35.5 | 120.3 | 42.7 |
| Flow 1 | 35.5 | 120.5 | 42.8 |
| Flow 2 | 70.6 | 155.6 | 77.9 |
| Flow 4 | 140.8 | 226.1 | 148.4 |

## 2026-12-19 · One-hour production candidate

**Recommend the 102.22M EMA at two corrected steps, shift 1.25, correction 0.55, zero initial residual and null HFF, with Ay High RGB.** The 502M EMA remains ahead on all three primary metrics. The compact model gained 0.529 dB over its q012 parent and reduced patch FID by 16.5% and whole FID by 29.0%. It beats native small on patch FID and PSNR, while whole-image FID trails. A fourth step brings little benefit. The independently timed q012 network has the same inference architecture. See the timing table above for estimates.

### Full Axis v1 1k

Same 1024² RGB protocol as q012, zero initial noise throughout, null HFF except where specified. HFF rows use measured **target** image HFF and require privileged reference information. CFG 1.5 doubles network evaluations. WiT uses opaque alpha and a joint RGBA decoder. The rest of the translation rows use Ay High RGB.

| Model | Steps | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|
| FLUX.2 small native | — | .6805 | .7821 | 36.534 | 1.123 |
| 502M refined EMA | 4 | .5891 | .7719 | 36.819 | 1.093 |
| 102M q012 warm flow EMA | 2 | .7860 | 1.2422 | 36.129 | 1.210 |
| 102M production EMA | 1 | .7041 | .9352 | 36.546 | 1.111 |
| 102M production EMA | 2 | .6564 | .8817 | 36.658 | 1.094 |
| 102M production raw | 2 | .6532 | .8880 | 36.640 | 1.098 |
| 102M production EMA | 4 | .6573 | .8688 | 36.670 | 1.092 |
| EMA, target HFF, CFG 1 | 2 | .6595 | .8684 | 36.688 | 1.092 |
| EMA, target HFF, CFG 1.5 | 2 | .6633 | .8723 | 36.685 | 1.094 |
| EMA, WiT Medium | 2 | .7743 | 1.1086 | 35.885 | 1.186 |

### Resolution probe

[Shape probe](../../scripts/analysis/ayvae_scaling/translator_shapes.py) on 128 held-out source images, 16 per shape. Center crops resized to target dimensions, including enlargement of smaller sources. Unquantized clipped RGB PSNR, two corrected steps, EMA and null HFF. These files are also used for the fixed validation loss. Each size has different images, so compare models within a row. All eight groups improved over q012. This test and Axis use posterior means. Generated FLUX.2 latents remain untested.

| H × W | Native small | q012 | Production |
|---|---:|---:|---:|
| 512 × 512 | 34.60 | 34.22 | 34.70 |
| 384 × 1536 | 39.58 | 39.90 | 40.57 |
| 1280 × 704 | 39.04 | 38.94 | 39.56 |
| 896 × 1600 | 39.51 | 39.47 | 40.24 |
| 1536 × 1024 | 39.82 | 39.77 | 40.40 |
| 1280 × 2048 | 39.92 | 40.08 | 40.92 |
| 2048 × 1152 | 38.61 | 38.42 | 39.02 |
| 2048 × 2048 | 42.29 | 42.39 | 43.77 |
| Mean | 39.17 | 39.15 | 39.90 |

### Run and artifacts

[Training procedure](../../docs/pipelines/ayvae.md#one-hour-multiresolution-compact-refinement). The [trainer](../../scripts/pipelines/ayvae/translator_production.py) starts from the 45-minute q012 warm flow EMA and a fresh AdamW optimizer. All eight 5090s train the same network for 3,600 seconds including periodic validation and saves, following 6m35s of new encoding plus setup and smoke tests. The 27 size buckets include both orientations when rectangular. The new 23,552 paired crops come from 10,808 sources, with 9,269 Danbooru, 7,831 4KLSDB, 4,549 ReLAION and 1,903 PrismLayersPro whole-image presentations per epoch. No filename hash overlapped validation. Apply random framing, resize, flip and 20% JPEG at quality 75–98 to the common image before encoding. Some source JPEGs emitted premature end warnings. All shards passed finite checks. Add 4,096 clean pilot pairs at 1024² for 27,648 pairs total. RGB only.

Global batch 8–64 by area. AdamW (0.9, 0.95), weight decay .01, clip 1, BF16 autocast, EMA .99. Warm up 200 updates to .0002, hold through minute 24 and cosine decay to .00001. As in q012 use 15% pure noise, otherwise logit-normal, with 10% HFF dropout. Finished 12,939 updates and 184,640 presentations (6.68 epochs). Fixed validation MSE at 0/15/30/45/60 minutes was .43496/.42665/.42029/.41557/.41407. The smoke run exercised all buckets and resumed from its recovery file. This single run changes data, LR schedule and training time together.

Size-verified R2 keys under `checkpoints/ayvae_flux_v1_production/` are `final.safetensors` (EMA), `raw.safetensors` and `checkpoints/latest.pt` (optimizer recovery). Each inference export includes ridge and standardization statistics. Local TensorBoard and curves are in `outputs/training/ayvae_flux_v1_production/`. The interactive visual comparison is `outputs/analysis/ayvae_flux_v1/production.html`.
