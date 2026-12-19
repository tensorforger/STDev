# q012: Can a directly trained 100M FLUX.2 translator replace the large flow and its RF student?

2026-12-18 · Asked by the user · Answered

## Answer

Under the matched 45-minute budget, warm two-call flow reached 0.7860 patch FID, 1.2422 whole FID and 36.13 dB. Warm one-call regression reached 0.8445, 1.2840 and 35.97. Both improved on the short RF pilot but missed the 502M targets. Confidence is moderate for this budget and low for longer training. See the [matched round](../../reports/ayvae/flux_translator.md#2026-12-18--direct-102m-training-q012).

## Evidence

[AR11 round 15](../../reports/ayvae/ar11_pipeline.md) tested smaller proxies on Axis v1 1k, raw weights, null HFF. FLUX.2 run 0058 direct zero-start regression achieved 0.8186 patch FID, 1.128 whole FID and 35.93 dB, versus 0.7553, 1.471 and 35.19 for final zero-start RF. Covariance correction improved direct patch FID at a fidelity cost. Qwen behaved differently.

The [production pilot](../../reports/ayvae/flux_translator.md) on Axis v1 1k, null HFF, Ay high RGB, gave 0.5891 / 0.7719 / 36.82 with 90-minute 502M EMA at four corrected zero-start calls. Native FLUX.2 small scored 0.6805 / 0.7821 / 36.53. The one-call 103M EMA scored 1.0818 / 2.4683 / 34.15 after only 12 minutes on 2,048 teacher targets, unit noise. That comparison does not isolate capacity.

## Deciding test

Cross deterministic residual MSE and the pilot flow objective with compact upscaler initialization and random initialization. Four two-card runs using identical real pairs, shared ridge, packed source and a fixed time budget. Evaluate zero-start one-call regression and one, two and four corrected calls on flow with the same decoder. Compare matched examples and time to quality. Only attempt self-distillation if extra calls earn a clear gain. One round completed. No self-distillation or hybrid objective tested.
