# q003: Which Vast.ai machine and how long for the AyVAE family?

2026-12-16, user, answered. Assumes roughly eight independent RGB translators, a 501M parent and three one-call upscaler sizes. No rental made.

## Answer

Keep **eight 32 GB RTX 5090s on one host**. At the best qualifying price I found, plan **32 training hours for the base, 16 for the branches in parallel and 6 for setup, validation and recovery**, about **$247**. That buys a third more parent and branch time than 24 + 12. Use the original schedule at $200. Confidence is high that a single card fits the parent with checkpointing, medium on the cost ranking and lower on exact quality per hour. No matched AyVAE experiment establishes a unique optimal size or stopping point.

## Evidence

### What to rent

[Vast search](https://cloud.vast.ai/create), verified on-demand snapshot on December 15 UTC, December 16 Moscow. I used the [offer API](https://vast.ai/developers/api) directly. [Vast bills traffic separately](https://github.com/vast-ai/docs/blob/main/guides/reference/billing.mdx). Rates include 1,600 GB disk except where marked. The last column is **required aggregate throughput** relative to the first machine for equal compute per hourly dollar, before traffic. It is a break-even test, not a GPU benchmark.

| GPUs | Machine / offer | $/h | $/TB down / up | Required speed |
|---|---|---:|---:|---:|
| **8×5090, China** | **156209 / 65388352** | **4.284** | **4 / 4** | **1.00×** |
| 8×5090, Taiwan | 157200 / 65423882 | 5.476 | 1.33 / 1.33 | 1.28× |
| 8×5090, Wyoming | 158304 / 64283736 | 5.564 | 16 / 16 | 1.30× |
| 4×5090, Hong Kong | 150864 / 60419661 | 3.378 | 1.33 / 1.33 | 0.79× |
| 8×4090 24 GB | 49673 / 62312694 | 4.030 | 2.67 / 4 | 0.94× |
| 8×A100 SXM4 40 GB | 152356 / 58495254 | 5.304 | 2.67 / 4 | 1.24× |
| 4×RTX PRO 6000 WS 96 GB | 55069 / 63274462 | 5.325 | 2.67 / 4 | 1.24× |
| 8×A100 SXM4 80 GB | 49463 / 64949014 | 12.877 | 16 / 16 | 3.01× |
| 8×H100 SXM 80 GB, 800 GB disk | 160176 / 64498836 | 27.733 | 13.65 / 13.65 | 6.47× |

The four-card PRO box needs about 2.9× the throughput **per trainer** with three trainers against seven. Its memory advantage helps little at batch one. The cheap 4090 box reports 6.3 GB/s PCIe and cannot fit the measured paired distribution matching configuration. The A100 40 GB box is the interesting challenger if DDP scaling fails. At 13 units/s on the 5090 box it needs about 16.1 units/s. Measure the same mix including the producer before paying a premium. A single host keeps the encoded cache across branches.

The lead listing reported 525 W, 22.2 GB/s PCIe, 256 effective CPU threads, 516 GB host RAM, 2,311 GB disk available, 1,010 Mbps down and 99.68% reliability. **Test actual Hugging Face, ReLAION and R2 access immediately**, including write and restore of a test checkpoint. A speed test cannot establish reachability. Switch if blocked. Taiwan advertised 369 Mbps and 98.77% reliability. At that price use 28 + 16 + 6 h for ~$279, conditional on sustained data supply. Offers can disappear during the search.

| Plan | Base h | Parallel h | Other h | Billable h | Cost on 156209 | Base units at 12–14/s |
|---|---:|---:|---:|---:|---:|---:|
| User baseline | 24 | 12 | 6 | 42 | $196 | 1.04–1.21M |
| Recommended | 32 | 16 | 6 | 54 | $247 | 1.38–1.61M |
| More headroom for weaker sources | 36 | 20 | 6 | 62 | $282 | 1.56–1.81M |

Prices assume 3 TB in and 1 TB out at the API's per-TB rates, **an allowance**, with no taxes or discounts. Reprice from actual bytes after warmup. For 54 h the maximum disk-inclusive hourly rate is $4.33 at $250 or $5.26 at $300 with $16 traffic. Reserve the full branch and validation cost **before** choosing when to decay. Each additional TB on 156209 costs almost an hour. At the Wyoming price just 4 TB costs $64. At $300 that leaves 42.4 h.

Keep the 879 GB 4KLSDB train_x4 files once on local disk, start from the first shards, and refresh crops. The [old producer](../../src/stdev/pipelines/flux2/pretrain/producer.py) deletes files and streams again. Compared with 800 GB, the extra 800 costs $12 over 54 h here, worthwhile if it avoids >3 TB of repeated downloads or prevents stalls. Bound the rolling cache to ~200 GB, recycle space between stages, share Ay targets and prepare translator codes in waves. Keep room for pair caches, checkpoints and temporary files. Confirm actual free disk. If repeated reads are small, shrink the disk at rental time and stream. Preserve Axis overlap screening from the [production VAE](../../reports/vaes/production.md).

### Measured fit and speed

One local 600 W RTX 5090, torch 2.14.1+cu130, synthetic random tensors, 0029 network with AR11 candidate dimensions, no HFF. One unit is 16,384 target tokens or 1024² output pixels. BF16 autocast, FP32 weights, gradients, fused AdamW and rank-zero FP32 EMA updated each step. Static compiled transformer blocks, eager source, non-reentrant activation checkpointing. Three warm steps then eight timed updates (four for 2048). Peaks include warmup. No DDP, loader, dynamic graph, upload or evaluation.

| Parent | Target × batch | Checkpointed blocks | Peak allocated / reserved GiB | Units/s |
|---|---|---:|---:|---:|
| 191.76M control | 1024² × 1 | 0/18 | 14.13 / 14.48 | 5.57 |
| 501.47M | 1024² × 1 | 16/24 | 16.07 / 16.91 | 2.30 |
| 501.47M | 1024² × 1 | 12/24 | 19.54 / 20.29 | 2.40 |
| 501.47M | 1024² × 1 | 10/24 | 21.27 / 22.03 | 2.35 |
| 501.47M | 1024² × 2 | 18/24 | 20.66 / 22.11 | 2.25 |
| 501.47M | 2048² × 1 | 24/24 | 15.77 / 17.37 | 2.07 |
| 501.47M | 2048² × 1 | 23/24 | 16.60 / 18.50 | 2.08 |

The [state floor](../ar11_ayvae/log.md#production-memory-at-the-five-minute-dmd-stage) is 7.47 GiB plus 1.87 for EMA. The normal 1024² setting ran at 1.86 units/s and 23.25 GiB eager with 12 blocks checkpointed. Compilation paid more than increasing batch. Start at one image per rank, 12 checkpointed blocks at 1 MP and all 24 above it. Profile intermediate thresholds, extreme aspect ratios and each translator source encoder. Leave ≥3 GiB free beyond measured peak including NCCL. A 64-wide one-head tiny compile failed with a CUTLASS attention kernel error, so the smoke control uses two heads.

The actual AR11 RGB encoder alone did 25.3 / 25.1 units/s for both resolutions in each pair at 1024² / 2048², GPU-resident random pixels, batch one. A single producer looks feasible. The estimate of **12–14 aggregate units/s** discounts seven local trainers at ~2.1–2.4 for lower power, DDP, dynamic shapes and input overhead. Compare the [Wan 516M pilot](../../reports/wan2_1/pretrain.md) at 2.5 units/s per trainer and [H3 multires](../../reports/h3_translator/multires_finetune.md) at 33–36 on six smaller trainers. Require a real [compiled preflight](../../docs/compiled_training_preflight.md) on the host. Check 300 steady steps, ≥85% of same-host single-rank speed per GPU, no recompiles, and ≥5–7 fresh units/s including decoding and writes for roughly 2–3× reuse. Fix stalls or change hosts before committing. Do not move a second card to encoding unless supply or diversity needs it.

### Why spend more on the parent?

- [AR01 round 10](../ar01_flux2_unet/log.md#round-10-results-2-hour-scaling-round) and [AR02 round 9](../ar02_wan2_1/log.md#round-9-results-2-h-benchmark-sampler-14-steps--shift-4--t-09-07) show the crossover. Wider models learned faster per update but trailed early per hour. In AR02 the 192-wide and 384-wide losses were .419 and .426 at 900 s, then .378 and .360 at 3,500 s. The 501M choice is a bet on the shared parent at a long budget. The 192M control buys 2.32× as many 1024² units locally and is a credible choice if inference cost or sample count dominates. No equal-budget quality curve compares those two parents on AyVAE.
- [FLUX.2 pretrain](../../reports/flux2/pretrain.md) reached 4.18M units in 24 h on seven trainers at 192M. Matching that exposure here would take 83–97 h for pretraining alone. On AR03 Axis 1k, 30 Euler / shift 2, ground-truth HFF, patch FID was 2.15 and 2.18 EMA at 8.5 and 14 h, then 1.89 EMA and 1.69 raw after decay (bicubic 8.12, oracle .71). [Wan](../../reports/wan2_1/pretrain.md) saw little late image gain beyond ~3.5M units. Neither gives an AyVAE stopping threshold. A flat plateau alone is weak evidence.
- Use mixed sizes and aspect ratios through ~4 MP with targets encoded at training resolution throughout. Align shapes across ranks, weight by target tokens, accumulate roughly 8 → 16 → 32 units per update at 15% and 45%, cap LR at the ×2 level. Warm up, check stability and decay linearly for the last **40%** (hour 19.2 to 32). Pick duration before decay using observed throughput and bill. At the nominal 13/s this gives ~82k updates with the stated ramp. Keep raw and EMA. Save a pre-decay restart point. Preserve the historical corruption mix as a production hypothesis and compare clean, corrupted and generated examples. AR11 tested clean RGB only.

### How the 16 hours fit

Prepare matched source and Ay means from the same images, sizes and crops while pretraining. Reuse the Ay target across sources. For example, 20k 1024² FP16 Ay targets occupy ~20 GiB and eight equally dense sources ~156 GiB more. With [measured 5090 encode times](../../reports/vaes/image_vae_roundtrip.md), 20k H3 examples alone need ~1.7 GPU-hours, FLUX.2 ~0.36. Get the first wave ready before forking. Include Qwen 2.1 and FLUX.2 as controls and choose the other six by demand and available matched inputs.

| Hours after base | GPUs 0–3 | GPUs 4–7 |
|---|---|---|
| 0–1.5 | Three eight-call teacher generators, one full-size RF trainer | First four translators, one GPU each |
| 1.5–6.5 | Train pruned 102M + 20M together on shared targets, four ranks | Continue first wave |
| 6.5–8 | Short paired distribution matching on one GPU, other three for encoding and validation | Finish decay and save first wave |
| 8–16 | Second four translators, one GPU each | Calibrate outputs, validate, extend weak paths or compact regression, release early if finished |

The [AR11 recipe](../../reports/ayvae/ar11_recipe.md) and [run log](../ar11_ayvae/log.md) give exposure checks. All AR11 quality numbers below are Axis v1 1k, raw, T1, seed 0, no HFF, 47.6M parent, clean 1024². The timing estimates below use **production dimensions** and assume prepared data.

- **Full RF**. Eight Euler calls at shift 2 for labels. The synthetic 501M BF16 teacher generated 1.05 pairs/s at batch one and .95 at four. Three GPUs allow ~17k labels in 90 min before overhead. One trainer at 2 units/s consumes ~11k. Target ~8–12k units, consistent with the older [FLUX.2 RF run](../../reports/flux2/rf_distillation.md) at 9.4k samples. AR11 0009 one-call patch FID was 2.5107 at five minutes and 2.5051 at 30. Keep the original base available with **four corrected calls** (shift 1.25, correction .55), 2.3476 vs 2.3533 with 30 Euler calls at shift 2, decoded Ay plus bicubic 7.6734, oracle .2945.
- **Compact models**. Synthetic eager paired 0053 took .272 s per example for both students at 12.11 GiB allocated. Five hours on four ranks allows ~265k examples before overhead. Aim for 180–230k units, then reassess. The [FLUX small student](../../reports/flux2/small_student.md) still improved late over 3.79M samples from scratch. This shorter pruned schedule is a compromise. Use spare time for it if validation keeps improving.
- **Distribution matching**. With both BF16 teachers, both FP32 auxiliary models, all auxiliary blocks checkpointed, no FP32 export copy, no CUDA graphs, no EMA or DDP, synthetic batch one at 1024² took 1.71 s and peaked at **27.48 allocated / 28.30 reserved GiB**. Save regression weights first. Use one rank, test each shape and target ~2.4–3k examples in 90 min. AR11 used 592 × 4 and improved medium/tiny one-call patch FID from 3.0886/4.5393 to 2.7983/4.1085. Batch one changes optimizer dynamics. Do not assume 4 MP fits. If tight, train one student and its own score at a time, or omit this phase if multiresolution fidelity degrades.
- **Translators**. Tune all layers independently from the original multistep base, with a fitted source-specific linear residual and recalibrated statistics. At 1.6–2.0 units/s eight hours gives 46–58k units per source, ~11.5–14.4k updates at four units per update. AR11 Qwen / FLUX.2 used 42,768 / 35,120 examples (10,692 / 8,780 updates). Five vs 30 minutes hurt four-call patch FID from .7774 to 1.4875 and .7009 to 1.6797. Preserve tuning before spending on translator RF. Fit two-call readouts separately, .8381 / .7261 vs native 2.4406 / .6808. Fall back to corrected four calls if fits fail. FLUX.2 is especially worth checking against native fidelity. The older [H3 transfer](../../reports/h3_translator/pretrain.md) used 961k units plus [250k multires](../../reports/h3_translator/multires_finetune.md). Budgeted tunes are first passes, with no guarantee of parity on the other six. Schedule difficult sources first so they can use spare time.
- **Selection**. Compare to native decode and the parent at matched settings on Axis 1k, then test generated latents, text, faces, color, off-square and non-64-aligned resolutions. Track patch FID, PSNR, low-frequency ΔE and artifacts. Fit projections on training data and select on separate validation images. Avoid extrapolating square scores or assuming a single readout works on every source. At $200 shorten both waves to six hours, overlap validation, cut optional matching first. At $300 extend to ten hours per wave where justified.

### Reproduction and limits

Run from the repository root. The read-only [price search](../../scripts/analysis/ar11_ayvae/offers.py) shows current offers. Change the GPU, count, traffic or thresholds to compare other hosts. Run each [synthetic probe](../../scripts/analysis/ar11_ayvae/production_probe.py) on an otherwise idle GPU. Only the encoder test requires local weights.

```bash
analysis=scripts/analysis/ar11_ayvae
.venv/bin/python -I "$analysis/offers.py"
.venv/bin/python -I "$analysis/offers.py" --gpu "A100 SXM4" --mbps 250
function measure_ayvae_stage() {
    OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=5 .venv/bin/python -I "$analysis/production_probe.py" "$@"
}
measure_ayvae_stage pretrain --compile --size tiny --blocks 2 0 --steps 15
measure_ayvae_stage pretrain --compile --blocks 16 12 10
measure_ayvae_stage pretrain --compile --shape 2048 --blocks 24 23 --steps 4
measure_ayvae_stage pretrain --compile --batch 2 --blocks 20 18
measure_ayvae_stage pretrain --compile --size 192 --blocks 0
measure_ayvae_stage encoder
measure_ayvae_stage rf
measure_ayvae_stage students
```

The pretrain and branch tests measure compute and allocations with synthetic inputs. They do not test convergence. The production AyVAE upscaler launcher, eight source adapters and multi-rank training path were absent in this checkout at `c528697`. Prepare those before starting a paid rental. The six-hour allowance covers bring-up and verification, excluding pipeline development. No alternate hardware, remote throughput, generated-input quality, native alpha, production-scale sampler, or full-size quality comparison was tested.
