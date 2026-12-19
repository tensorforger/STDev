# q009: How long to distill two compact one-call AyVAE students together?

2026-12-18 · Asked by the user · Answered by calculation only

## Answer

Plan five hours of parallel regression from structured pruned RF weights, with a four-to-six-hour range and separate setup and validation time. Use four GPUs for the 102.56M student, one for 20.28M, and three generating common targets online. Confidence is moderate for capacity and low for the quality plateau. No student training, target generation or new speed benchmark was launched.

## Evidence

The [AR11 candidate dimensions](../ar11_ayvae/log.md#production-memory-at-the-five-minute-dmd-stage) give 102,556,032 and 20,277,160 parameters when counted with the current guided RGBA architecture on the meta device. Width, depth, source width and condition width are (576, 16, 320, 512) and (256, 14, 192, 256). Both use 64-dimensional heads, pure-noise starts and one call.

A 1024² equivalent is 16,384 output tokens. Log interpolation of the [one-hour trials](../../reports/ayvae/scaling.md) between 83.15M and 152.04M, and between 17.63M and 48.13M, gives 158k and 354k tokens/s per GPU. Allow 70–85% of projected throughput for the four-rank run and 80–95% for the single GPU. This gives about 487–591k and 311–369k equivalents in five hours. These utilization factors are planning assumptions. The [earlier joint proxy](q003_ayvae.md) included on-device teacher work and used a different implementation. Slow-path timings should be checked before committing to decay.

[RF timing](../../reports/ayvae/rf.md) gives 0.1362 seconds per one-call label, 0.8133 s per plain Edge label and 1.6335 s per guided Edge label. For 80% RF and 20% Edge, guided fraction within Edge from 45% to 100%, the weighted cost is 0.345–0.436 GPU seconds per equivalent. Three generators over five hours at 85% utilization supply 105–133k fresh equivalents, or 134–169k individual pairs at the scaling pool mean of 12,894 tokens. Both students can read each target. Expect about 4–6 uses for the larger student and 2–4 for the smaller. Preserve the total 45/45/10 measured/random/null HFF mix and 45% guided fraction while prioritizing guided Prism and Danbooru for Edge. Use a rolling memory cache because 8.2 GiB disk was free and the full set of FP16 endpoints alone would require about 154–195 GiB. The 216,200 scaling training candidates exclude the designated validation/test sets.

Check matched null and measured HFF, with and without guidance, on Axis and transparent examples. Use 1,000 warmup updates and decay over the final 30%, saving a pre-decay copy. These estimates assume pruned initialization, exclude adversarial or distribution matching stages and do not project a final FID. [Wan](../../reports/wan2_1/small_students.md) and [FLUX.2](../../reports/flux2/small_student.md) show continuing gains at much larger exposures from scratch.
