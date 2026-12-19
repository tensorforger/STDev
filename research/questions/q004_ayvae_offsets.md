# q004: What do the 2×2 attention patterns do in Steppe–AyVAE?

2026-12-17 · Asked by the user · Status answered for the frozen model. Training comparisons remain open.

## Answer

The seven strongest heads **mix image features between the same output positions of different source cells**. The most useful part is how the four positions differ from cell to cell. A single repeated position signal plus the image mean retained only 2.6% of their contribution to velocity prediction. A fixed matching average retained 74.6%, and preserving the adaptive weights just among matches retained 96.8%. These are fractions of the seven heads' measured benefit, about 0.50% of the intact total loss. Confidence is high about the routing in this checkpoint, lower about its visual purpose and low about the effect of a new layer on training. Test a mild **+0.75 initial bias** in the existing table first. The frozen tests favor keeping the learned flexibility.

## Evidence

[AR03](../ar03_flux2/log.md#round-2-source-path-ablation-seed-noise-data-key-questions-3-and-4) tested dropping the learned source path on FLUX.2. [AR11](../ar11_ayvae/log.md#final-recipe) kept the two-resolution input. Neither experiment isolated mixing among the four pixel-shuffle offsets. No change to the production recipe has been made.

The [source encoder](../../src/stdev/pipelines/flux2/model.py) does two residual blocks at the lower resolution. A convolution and 2× pixel shuffle produce four vectors for each source-grid location. The full-resolution stem independently reads the noisy residual and the bilinear upsampled source. The two paths add. The stem adds no separate offset embedding. Both window origins, shifted by zero or four tokens, align with the four-vector cells.

### Which positions communicate?

Write a target location as (2i+a, 2j+b). The two binary offsets a and b select the top left, top right, bottom left or bottom right of the cell. Each 8×8 interior window contains 16 source cells. Asking for keys with even relative displacement along **both** axes selects the same slot in every cell. Unshuffling these into four 4×4 grids and mixing within each grid is an equivalent way to implement a strict matching mask. It need not change how the learned value projections work.

The [internals study](../../reports/ayvae/internals.md) fixes the weights at hour 20 of the 502M RGBA base, step 95,608. Seven heads exceed 90% matching mass on a source-balanced sample of 96 held-out images and 192 paired flow draws, using the validation corruptions and HFF dropout. They are B05.H17, B06.H10, B07.H03, B08.H14, B09.H09, B11.H09 and B12.H06. Per-head statistics are in [heads.csv](../../reports/ayvae/internals/heads.csv). Aggregate over complete windows, queries, images and these seven heads, with no sampler.

| Where the key is | Uniform over 64 | Learned EMA |
|---|---:|---:|
| Query itself | 1.56% | 9.90% |
| Matching slot, adjacent source cell including diagonals | 8.20% | 39.55% |
| Matching slot, more distant source cell | 15.23% | 42.70% |
| Other three slots in the query cell | 4.69% | 0.64% |
| Other slots in other cells | 70.31% | 7.21% |

The same seven identities send 28.74% to matching slots including self at hour 1, 82.75% at hour 12, 92.15% at hour 20 and 90.85% for the unaveraged weights at hour 20. Selection used the hour-20 EMA. On 32 clean Axis images, using all four corrected Euler calls and null HFF, the mean is 91.20%.

**The arrangement of the source matters.** At the first sampler call on 64 clean opaque Axis controls, the target is pure noise. Identical within-cell flips everywhere preserve matching mass, 89.0% intact and 89.5% with a fixed flip. Different flips in different cells cut it to 67.4%. Averaging each cell cuts it to 65.5%. The query–key term alone falls from 59.1% to 26.5% after averaging. The relative bias alone gives 63.7%. These are separate softmax calls including masked boundaries. The result supports correspondence of the slots across space, without proving what visual feature a slot represents.

**The route affects performance.** The [first paired test](../../reports/ayvae/internals.md) used 64 separate validation images. Slicing out all seven outputs raised whole-image velocity MSE by 0.002288 from 0.443187. Retaining only matching keys with the actual relative probabilities raised it by 0.000076. Uniformly averaging the 16 matches raised it by 0.000539. Giving the same number of keys to the opposite slots instead raised it by 0.009578. On 30 fixed difficult Axis images the last two edits changed full-image PSNR by +0.002 and −0.073 dB from 25.915 dB. This is a small absolute image effect. These sampling checks use hour-20 EMA, four corrected Euler calls, shift 1.25, correction 0.55, seed 0 and null HFF.

### Can a fixed spatial operation substitute?

The [second test](../../scripts/analysis/ayvae_internals/offsets.py) holds the seven identities fixed and uses 64 new mixed test images, 16 per source, disjoint from the validation observations and the opacity test bank. The cached corruptions stay in place. HFF is active for 54 of the 64. Each image receives the same flow draw for every method. The score is per-image standardized velocity MSE, with no sampling. “Benefit retained” is 1 − Δ MSE / Δ MSE from removing the seven heads. A negative value means more damage than removal. The [full results](../../reports/ayvae/internals/offsets.csv) include 10,000 paired source-stratified bootstrap resamples and joint intervals.

| Joint intervention | Δ MSE | Paired 95% interval | Benefit retained |
|---|---:|---:|---:|
| Intact, MSE 0.429832 | 0 | — | 100% |
| Remove seven heads | +0.002150 | +0.001911 to +0.002408 | 0.0% |
| Use only the query’s projected value | +0.024030 | +0.021615 to +0.026423 | -1017.5% |
| Average the four siblings including self | +0.005330 | +0.004835 to +0.005836 | -147.9% |
| Average all valid keys | +0.001921 | +0.001705 to +0.002152 | 10.7% |
| Average opposite slots only | +0.008948 | +0.008027 to +0.009870 | -316.1% |
| Average matching slots only | +0.000547 | +0.000451 to +0.000660 | 74.6% |
| Matching slots, exclude self | +0.000743 | +0.000618 to +0.000884 | 65.5% |
| Learned weights, matching slots only | +0.000069 | +0.000058 to +0.000080 | 96.8% |
| Fixed mean attention | +0.000321 | +0.000257 to +0.000400 | 85.1% |
| Fixed mean attention, matching only | +0.000374 | +0.000311 to +0.000450 | 82.6% |
| 3×3 dense average | +0.004804 | +0.004303 to +0.005321 | -123.4% |
| 5×5 dense average | +0.001581 | +0.001407 to +0.001770 | 26.5% |
| 3×3 average with dilation 2 | +0.001478 | +0.001311 to +0.001656 | 31.3% |
| 5×5 average with dilation 2 | +0.000657 | +0.000559 to +0.000778 | 69.4% |

Fixed attention uses each head’s mean 64×64 map from the 96 validation images, renormalized on valid keys. It still mixes the current image’s values. The dense and dilated averages operate on the original grid across window borders, excluding padded positions. A 3×3 average with dilation 2 has the spatial reach of a dense 5×5 average. The window comparisons keep the shifted mask intact.

The fixed matching average recovered 74.6% of the benefit, with a paired 95% interval of 70.2–78.0%. Even **excluding the query** recovered 65.5%. The mean attention matrix captured 85.1%, but its loss remained 0.000252 above adaptive weights restricted to matching positions (0.000186 to 0.000336). The latter retained 96.8% (96.1–97.4%). Unequal, input-dependent weights matter within these groups.

Dilation is a plausible implementation, but reach matters. The 3×3 average at dilation 2 beats dense 3×3. At the same physical span its advantage over dense 5×5 is small and uncertain (Δ −0.000104, interval −0.000276 to +0.000069). Increasing the dilated average to 5×5 helps but still loses 0.000111 against the much simpler window mean over matching slots. These are frozen uniform filters. A trained convolution can behave differently.

### Separating a slot label from spatial variation

For each image and head, split its output before projection into four orthogonal terms. The image mean is shared by all locations. The slot term gives each of four positions one deviation repeated across the image. The cell term is the deviation common to the four slots of a particular cell. The interaction is what remains. We average shares across images and heads after centering each one. The slot, cell and interaction terms account for **3.3%, 49.1% and 47.6%** of spatial variation. That split describes energy. The [interventions](../../reports/ayvae/internals/offset_components.csv) establish sensitivity. The fixed slot template uses the first draw from each of the 96 calibration images, with no test images used for fitting.

| Joint intervention | Δ MSE | Paired 95% interval | Benefit retained |
|---|---:|---:|---:|
| Intact, MSE 0.429832 | 0 | — | 100% |
| Keep image mean | +0.002102 | +0.001867 to +0.002355 | 2.3% |
| Keep mean and slot | +0.001928 | +0.001705 to +0.002167 | 10.3% |
| Keep mean and cell | +0.001805 | +0.001601 to +0.002024 | 16.0% |
| Keep mean, cell and slot | +0.001636 | +0.001443 to +0.001845 | 23.9% |
| Remove the slot term | +0.000193 | +0.000164 to +0.000226 | 91.0% |
| Remove the cell term | +0.000101 | +0.000072 to +0.000133 | 95.3% |
| Keep mean and fixed slot template | +0.002095 | +0.001862 to +0.002347 | 2.6% |
| Replace slot term with fixed template | +0.000185 | +0.000157 to +0.000217 | 91.4% |

Keeping both the overall cell variation and the image's global slot pattern retains only 23.9%. What is missing is **how the four slot values vary differently from one cell to the next**. Removing only the global slot component retains 91.0%. The calibrated slot template with the image mean retains just 2.6%. That makes a constant four-position embedding a poor explanation for the output of these heads. It remains possible that position information would help an earlier layer learn the routing more quickly.

### How much of the learned position bias matters?

A [separate set of edits](../../scripts/analysis/ayvae_internals/relative.py) reuses exactly the same 64 test images and draws. Each edit replaces only the seven position tables. Queries and keys still come from the current activations. Later layers respond to each earlier change. Matching mass below uses only the indicated bias in complete windows. The loss test includes content and boundary masks. The [table](../../reports/ayvae/internals/relative.csv) also reports how closely each rule fits the full position distributions.

| Relative logits, seven heads | Match without QK | Δ MSE | Paired 95% interval | Benefit retained |
|---|---:|---:|---:|---:|
| Learned, MSE 0.429832 | 63.6% | 0 | — | 100% |
| Zero positional bias | 25.0% | +0.000477 | +0.000417 to +0.000537 | 77.8% |
| Even/even +0.75 | 41.4% | +0.000414 | +0.000349 to +0.000480 | 80.7% |
| Even/even +1.5 | 59.9% | +0.000489 | +0.000408 to +0.000571 | 77.2% |
| Even/even +3.0 | 87.0% | +0.000631 | +0.000536 to +0.000727 | 70.6% |
| Odd/odd +1.5 | 13.4% | +0.001439 | +0.001259 to +0.001629 | 33.1% |
| Each even axis +1.25 | 60.4% | +0.000519 | +0.000434 to +0.000604 | 75.9% |
| Subtract 1.5 from learned matches | 28.7% | +0.000064 | +0.000044 to +0.000088 | 97.0% |

A constant bonus of 1.655 would match the 63.57% mean bias-only routing mass. This makes +1.5 a tempting first approximation. It did no better than zero bias here. The paired difference in Δ MSE for zero minus +1.5 was −0.000013 (95% interval −0.000066 to +0.000041). The smaller +0.75 bonus was better than zero by 0.000062 (0.000027 to 0.000098), a modest exploratory advantage.

The strongest control goes the other way. Subtracting 1.5 **from** the learned matching entries reduces the position-only match to 28.7%, while still retaining 97.0% of the seven heads’ benefit. The trained query and key projections and the remaining structure in the learned bias carry much of the useful information. A plausible explanation is that the bias and content terms cooperate or partly compensate for one another. A rigid preference for matching positions would discard useful variation in distance or direction.

## Proposed next autoresearch comparison

Start with **initialization**. Matching parity is a function of the difference between two locations. The [existing relative bias table](../../src/stdev/pipelines/flux2/model.py) already contains exactly those differences. A preference there costs no extra parameters, masks or inference kernels. The 8×8 windows use a 15×15 table with zero displacement at index (7,7). Favor entries where **both signed displacements** are even. Testing whether the array indices are even would accidentally favor the opposite slots.

Use one preselected head per selected middle block, with a fixed allocation before seeing results. In the 24×18 base that could be head 1 in B05–B12 excluding B10, seven of 432 heads. For a smaller width and depth keep a similar fraction of all heads, round to at least one, and space those heads across the same relative depths. Random head numbers are exchangeable before training. Do not assume the current seven learned IDs will recur.

| Arm | Change from the same initialization | Question |
|---|---|---|
| A | Existing zero-initialized relative biases | Baseline |
| B | Start chosen heads at +0.75 logits on even/even displacements, leave every entry trainable | Does the shortcut help the network learn earlier? |
| C | Same +0.75 bonus on odd/odd displacements | Does the correct correspondence matter beyond breaking symmetry? |
| D | Use an equal average of the matching slots instead of QK softmax for each designated head. Keep its value projection, output projection and gate | Does hard-wiring the cheap operation help enough to give up flexibility? |

With equal content logits the matching share is exp(b) / (exp(b) + 3), so b = 0.75 starts at 41.4%, b = 1.5 at 59.9% and b = 0 at 25%. These fractions assume zero or constant content logits. Actual QK initialization adds content variation. Arm C has equal cardinality but excludes the query. A further control for self-inclusion is to give the bonus when the sum of the two displacements is divisible by four. This selects 16 keys including self in a full window.

For B, this is all the initialization code needed for each selected head. Pass a zero-based head index before the optimizer is created.

```python
@torch.no_grad()
def initialize_matching_offsets(block: TransformerBlock, head_index: int) -> None:
    """Favor even row and column displacements in one existing 8×8 attention head."""
    table = block.relative_bias[head_index].view(15, 15)
    table[1::2, 1::2].add_(0.75)
```

For D, reshape a full window into four 4×4 grids and broadcast the four means back to their respective locations. Preserve the separate valid regions for shifted boundary windows. An implementation that computes every dense attention score before masking it gives no reason to expect a speedup.

Use paired seeds, the same four-source mixed RGBA schedule, HFF dropout, corruption and matched image order. Compare early loss at equal tokens and final results at equal GPU time. Report actual tokens/s, peak memory and inference latency with the same compiler settings. Track matching mass, reliance on the biased head, and whether other heads start doing the same job. A change in heatmaps alone is insufficient. Confirm the best candidate against A with fresh seeds and longer training time if its advantage is near seed variation.

Use full Axis v1 1k with the same EMA/raw choice throughout, four corrected Euler calls, shift 1.25, correction 0.55, null HFF and seed 0. Include patch FID, PSNR, LPIPS, small text and textures, repeating errors at 8 and 16 px and a separate native-size Prism mask score. Check whether the same mechanism arises under a short training budget before generalizing a negative result. The existing run took multiple hours to develop strong offset selectivity.

### Limits

This is a diagnosis of one frozen checkpoint. Edits run together on seven selected heads and can interact with later layers. No new architecture or training trajectory was measured. No claim about speed, generalization to translators at other scale factors or safely pruning trained heads follows from these tests. The 16 px period of two target tokens is distinct from the 8 px error that emerges on skipping B01.
