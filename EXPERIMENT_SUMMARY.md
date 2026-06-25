# SAE Feature Grafting — Experiment Summary

**Goal:** Test whether we can causally transfer Gemma-2-9B's reasoning into Gemma-2-2B by grafting 9B's SAE features into 2B (layer 20 ← layer 30, via a trained "stitch"), measured on GSM8K.

**Baselines (1000 GSM8K, greedy):**
- 2B base: **25.6%**
- 2B-IT: **52.2%**  ← the oracle direction is built from this
- 9B: **56.9%**  (ceiling)

## Experiments (what / why / result)

1. **Reproduce the oracle-stitch eval.** Best grafted ≈ 27.7% (≈ base). While reviewing the code, found a bug: the grafted activation was layer-normed down to ~1/7th the real residual scale, so the "oracle projection" was *subtracting* the original activation rather than *adding* the 9B signal (confirmed: cos(Δ, −orig) = 0.99). The earlier "oracle helps" signal was an artifact.

2. **Fix the scale mismatch** (match graft to the residual's per-token norm). Mechanism now behaves correctly — higher projection rank now *helps* instead of hurting. But the genuine gain is tiny: best ≈ 30% vs 28% base.

3. **Train the stitch on GSM8K math** (instead of OpenWebText). Why: the stitch never saw reasoning text. Result: a much better, more robust translator (distill KL 0.34, survives full replacement) — but accuracy still ≈ 29%.

4. **Answer-span objective** (graft the question only; train to predict the solution). Why: the prior loss was on teacher-forced text that already contained the answer, so it never actually rewarded reasoning. Result: still ≈ 28%, flat with base.

5. **Multi-layer grafting** (3 layer pairs at once). Why: reasoning is distributed across layers, so one layer may be insufficient. Result: *worse* — collapses to ~4% by strength 0.5, because errors compound across simultaneously-grafted layers.

## Conclusion

- Across every variant, the grafted 2B stays at its **baseline (~28%)** — far below IT-2B (52%) and 9B (57%). **Single-layer SAE-feature grafting does not transfer GSM8K reasoning, and stacking layers makes it worse.**
- The 2B *can* be improved (instruction-tuning → 52%), so the capability is addable — just not through this cross-model feature graft.
- Takeaways worth keeping: (1) the original positive result was a **normalization artifact** (a caution for any activation-grafting study); (2) **low distillation KL ≠ capability transfer** when training on teacher-forced solutions; (3) the stitch learns a **behavior-preserving** map, not a capability-importing one.

*Next options:* write this up as a negative result (the scale-artifact + answer-span test + compounding-multi-layer findings are the contributions), or one last attempt with sequential/iterative multi-layer grafting (re-derive each layer's graft from the partially-grafted 2B so the grafts stop fighting each other).
