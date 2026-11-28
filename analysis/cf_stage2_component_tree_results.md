# Stage-2 counterfactual: component-tree + learned scoring + tree-DP (2026-11-28)

Question: does implementing the winner-style feature substrate (probability map -> component tree -> persistence features -> learned scoring -> exact tree-DP selection) close the selection gap on our own candidate data?

## Implementation (analysis/cf_stage2_build_tree_dataset.py, cf_stage2_eval.py)

- Noisy-or consensus probability surface over all v140 oof detector instances (prod/sptal/yolo26, orig+hflip views), full 2048x2048
- 9-level threshold scan {0.1..0.9}, connected components linked into trees by max-overlap nesting
- Node features: level, log_area, aspect, extent, cent_r, mass, peak, mean_p, persistence (subtree level span), n_children
- 36,433 nodes over 471 images (fold0 19,085 / fold2 17,348)
- LightGBM regression, same target design as stage 1 (mean-over-annotators best-IoU above 0.5), cross-fitted
- Exact tree-DP selection: dp(u) = max(score(u) if >= tau, sum dp(children)); tau tuned on train fold

## Results (official PQ, cross-fold)

| method | fold0 | fold2 |
|---|---|---|
| oracle on tree-node pool | 0.5471 | 0.5471 |
| rule: node peak >= 0.5 | 0.3933 | 0.4125 |
| **learned + tree-DP** | **0.4174** | **0.3926** |
| learned + greedy (same tau) | 0.4197 | 0.3940 |
| reference: detector consensus rule (stage 1) | 0.4485 | 0.4478 |
| reference: oracle on detector pool (stage 1) | 0.586 | 0.586 |

Cross-fold score/target correlation 0.527 (vs 0.467/0.449 in stage 1 detector-instance features — the tree features DO carry more signal).

## Interpretation

1. **Negative for the quick tree implementation**: learned+treeDP (0.417/0.393) does not beat the existing detector consensus rule (0.449/0.448). Within the tree pool learning helps (+0.02-0.03 over naive peak thresholding) but the pool itself is weaker: tree oracle 0.547 < detector-pool oracle 0.586.
2. **Why the pool is weaker**: noisy-or accumulation of instance masks is not a semantic probability map. Uniform conf x mask plateaus merge adjacent filaments at low levels and fragment them at high levels; the tree nodes do not align with individual filament instances. The winners used trained multi-head semantic maps (fg/spine/separation), a fundamentally richer surface.
3. **Directional signal confirmed**: correlation improved 0.467 -> 0.527 with tree/persistence features, consistent with the hypothesis that stability/extinction-type features carry real information — but a faithful test requires trained probability maps, not post-hoc mask accumulation.
4. **Decisive external fact** (verified 2026-11-28 from github.com/emualliug2705/kaggle_filament_2026): the best published solution is NOT tree-based. It scores detector candidates with 129 features (77% of them evidence blocks: cross-model agreement, 16-view stability, independent U-Net probability/spine maps) and selects by exact MILP maximum-weight independent set, sum(s - tau). OOF 0.4801 vs 0.4629 single-model fixed threshold. Full retrain 115 GPU-hours. The validated missing piece for us is therefore: evidence-feature scoring on our detector candidates + exact MWIS selection — both implementable on data we already had, no retraining required for a first test.

## Conclusion of the counterfactual campaign

- Detector generation was never the bottleneck (oracle 0.586 pool already existed).
- Naive learned selection on intrinsic features fails (stage 1: 0.427-0.429 < 0.448 rule).
- Quick component-tree implementation also fails (stage 2: 0.393-0.417), because post-hoc mask accumulation is not a probability map.
- The verified winner recipe points at the actual gap: evidence features (multi-view stability, independent model agreement) + exact selection. This was implementable with our existing multi-detector multi-view inference (we already ran orig+hflip x 3 detector families) — the failure was not knowing to measure and invest there, which traces back to never measuring the oracle.

## Stage-3 addendum: exact MWIS selection is NOT the bottleneck (2026-11-28)

Isolated test of Guillaume's selection mechanism (exact maximum-weight independent set via scipy MILP, sum(s - tau), conflict graph at overlap>0.5) on the stage-1 candidates with stage-1 learned scores, cross-fit: MWIS 0.4324/0.4278 vs greedy 0.4304/0.4288 at matched tau — difference within ±0.002. Both far below the consensus rule 0.4485. Conclusion: exact selection adds nothing when scores cannot separate good candidates from bad; Guillaume's MILP worked because his 129 evidence features made scores accurate. The bottleneck is scoring-feature quality alone, which requires a richer inference substrate (per-view inference records, independent model families) that we never cached. Trilogy complete: (1) intrinsic features insufficient, (2) post-hoc mask accumulation is not a probability map, (3) exact selection mechanism is not the differentiator.
