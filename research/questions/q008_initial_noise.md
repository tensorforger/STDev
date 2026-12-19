# q008: Can changing initial noise protect letter boundaries and facial details?

2026-12-18 · Asked by the user · Answered

## Answer

Keep standard Gaussian sampling by default. On Steppe–AyVAE endpoint raw weights, full Axis v1 1k, null HFF and four corrected calls, clipping to ±2 raised patch FID from 1.4180 to 1.4612. Matching its variance with Gaussian noise yielded 1.4586. Unit-variance clipping restored 1.4189 and erased the edge improvement. Confidence is high that clipping offers little independent benefit here. Seed selection looks promising on the 30 crops, with a 5.39% edge MSE reduction from choosing the closest of eight candidates to their mean. Transfer to whole images, OCR and other models remains untested.

## Evidence

See the [study](../../reports/ayvae/initial_noise.md) for the paired experiment, Jacobian energy approximation and gallery locations.
