# q011: Can eight four-model translator groups fit into eight hours?

2026-12-18 · Asked by the user · Answered

Time the FLUX.2 to AyVAE pilot including pair encoding, full flow transfer, shared RF generation and three parallel student transfers. Check fixed held-out loss every five minutes. Stop the flow after at least 25 minutes if its best validation MSE has gained less than 0.3% over three intervals. Compare decoded quality with direct FLUX.2, ridge and Ay RGB on Axis. A group must average under 60 minutes on eight cards including overhead.

## Answer

The [FLUX.2 pilot](../../reports/ayvae/flux_translator.md) projects to 10h52m for eight at full duration before Axis. A 35-minute base would project to 7h32m before Axis, with lower quality and limited margin. Confidence is high for measured FLUX.2 time and low for other sources or students from the short teacher. Test the shorter schedule on a second, different-grid source before scaling out.
