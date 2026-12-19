# AyVAE initial noise and boundary errors

2026-12-18 · Raw [endpoint fine-tune](noise_sampling.md) step 565, teacher decoder, null HFF, four corrected Euler calls, shift 1.25 and correction 0.55. No training.

## Full Axis v1 1k

[Initial fields](../../scripts/analysis/ayvae_scaling/initial_noise.py) used the production seed 0 and eight noise slots, identical across methods. Patch FID, FID and PSNR measure 512→1024 opaque RGB. One seed cannot resolve small differences. Sphere normalizes the RMS of the 48 channels per spatial location. Uniform uses the Gaussian CDF to preserve ranks.

| Field | Patch FID | FID | PSNR |
|---|---:|---:|---:|
| Gaussian | 1.4180 | 0.9561 | 31.390 |
| Clip ±2 | 1.4612 | 0.9468 | 31.512 |
| Clip ±2, restore variance | 1.4189 | 0.9553 | 31.390 |
| Gaussian, match clipped variance | 1.4586 | 0.9476 | 31.513 |
| Gaussian ×0.85 | 1.7483 | 0.9442 | 31.805 |
| Sphere | 1.4159 | 0.9563 | 31.386 |
| Unit-variance uniform | 1.4177 | 0.9539 | 31.387 |
| Zero | 6.3168 | 1.0979 | 32.662 |

## Eight draws per inspection crop

The [local experiment](../../scripts/analysis/ayvae_scaling/noise_local.py) used 30 predefined 256×256 crops. Edge MSE averages RGB squared errors at the strongest 20% of ground-truth grayscale gradients. Average over eight paired seeds within each crop before computing percent change, then weight crops equally. For selectors compare one chosen prediction with the same eight-draw mean error. Ground truth is excluded from selection. Negative changes are improvements.

| Method | 11 text / plate | 6 face / portrait | 13 other | All |
|---|---:|---:|---:|---:|
| Clip ±2 | −2.83% | −3.25% | −2.63% | −2.83% |
| Clip, restore variance | +0.04% | +0.05% | +0.09% | +0.06% |
| Matched Gaussian | −2.89% | −3.30% | −2.78% | −2.92% |
| Gaussian ×0.85 | −9.54% | −10.94% | −9.74% | −9.91% |
| Lowest sensitivity | −2.79% | −6.75% | −5.95% | −4.95% |
| Closest to mean | −4.28% | −6.11% | −6.00% | −5.39% |
| Oracle lowest edge MSE | −4.87% | −7.40% | −7.20% | −6.39% |

Holding each edge pixel fixed and taking the seed with the largest absolute channel in its corresponding 8×8 latent cell raised error 2.68% versus a random draw. Ranking by local mean square raised it 3.96%. This diagnostic does not construct a coherent output. The 95th percentile of 8×8 patch MSE decreased 2.95% with clipping, 3.06% with matched Gaussian, and increased 0.04% after restoring variance.

Inspired by [Preechakul et al., section 3](https://jedeficit.konpat.me/paper.pdf), rank eight draws by mean squared central differences in decoded crop RGB using two Gaussian directions, step 0.05. This finite perturbation proxy in BF16 costs 40 four-call evaluations including the candidates. It improved 28/30 cases. An exploratory alternative after seeing these results selects the actual candidate closest by squared RGB distance to the eight-candidate mean, using saved 8-bit crops. It costs eight evaluations and improved 29/30. Neither selector has full Axis FID here. Testing a single choice across multiple regions, explicit letter accuracy and identity preservation remains open. These results cover AyVAE only.

An earlier local pass reused an input modified in place by the solver. It was discarded. The corrected experiment cloned each solver input, asserted immutability and independently reproduced all 240 stored energy maps exactly. Full Axis used independent fields per invocation.

## Reproduction

From the repository root run the following with the endpoint snapshot and Axis cache available. Use separate GPUs to parallelize. Existing full scores are protected.

```bash
for mode in normal clip unitclip matched cool sphere uniform zero; do
  .venv/bin/python -I scripts/analysis/ayvae_scaling/initial_noise.py --mode "$mode" --weights raw --calls 4 --shift 1.25 --correction 0.55 --visual
done
for seed in {0..7}; do
  .venv/bin/python -I scripts/analysis/ayvae_scaling/noise_local.py "$seed"
done
.venv/bin/python -I scripts/analysis/ayvae_scaling/noise_summary.py
```

The [summary script](../../scripts/analysis/ayvae_scaling/noise_summary.py) writes paired.json and the interactive index.html and seeds.html under `outputs/analysis/q008/`.
