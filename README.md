# Humid dichloromethane adsorption in metal–organic frameworks

**submission-v1.0** accompanies “Prediction error and screening recall for dichloromethane adsorption in humid air”. This local review archive contains the inputs for the three figures and seven tables. The public source records have separate identifiers in data/README.md.

## Run from this directory

Use a fresh Python 3.13.12 environment. Reference platform Windows x86-64, CPU only. Install the first six packages in requirements.txt for the offline levels. For all levels install the CPU build of PyTorch 2.14.0 from its CPU index followed by the complete requirements. Keep the environment outside the bundle or in .venv. Use binary wheels. The required free-space reserve is 16 GiB on the working drive.

~~~text
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python reproduce.py --level 1
python reproduce.py --level 2
python reproduce.py --level 3
~~~

The input manifest is checked before and after execution. Generated files live in output/. A failed check exits with a nonzero status. Do not redistribute that directory. See [source data and changes](data/README.md) and [rights](LICENSE).

* Level 1 independently recomputes group loss, paired intervals, exact tests of discretized differences, multiplicity adjustments, sensitivity analyses, time ratios, decision counts and planning power. It checks all 31 models using results/z_predictions.csv, z_truth.csv, v_predictions.csv, z_groups.csv, development_D.csv, development_V.csv, diagnostics.csv, clock_ns.json and dev_clock_ns.json. Results go to output/statistics/ in comparison.csv, summary.json, domain.json, topology_diagnostics.csv and topology_blocks.csv. Statistical checks use relative tolerance 2e-10, absolute tolerance 2e-12, zero absolute tolerance for exact probabilities. Expect 323 groups, a gain of 14.98% [7.71, 23.41]%, four-comparison Holm p approximately 0.00006205 and a batch time ratio of 0.771.
* Level 2 uses the tables below in results/ to regenerate seven editable LaTeX tables in output/tables/ and three vector PDF, text SVG and 600 dpi PNG figures in output/figures/. It checks vector paths, embedded PDF fonts, labels within bounds, PNG resolution, reference pixels and table contents. Pixel-exact checks are platform sensitive. Use the pinned rendering environment before attributing a difference to the numerical inputs.
* Level 3 fetches and verifies the public ZIP or accepts the exact ZIP already in output/refit/. It fits the fixed models on D using seeds 17, 43 and 71. It reconstructs four-fold group predictions, validation and test predictions, and five perturbations. The saved predictions are compared with relative tolerance 1e-6 and absolute tolerance 1e-7. The statistical checks then use refitted predictions against the original outcomes, including the two test structures at 80% RH. Level 2 regenerates exhibits from the verified frozen results. Timing is repeated in output/refit/clock_ns.json and varies by hardware. All tabulated time ratios use the original clocks. No reselection occurs. This repeats a secondary analysis of processed simulations. It uses the existing response export and topology mapping and performs no new molecular simulation or independent validation.

## Exhibit map

| Exhibit | Source in results/ | Output stem | Interpretation |
|---|---|---|---|
| Figure 1 | metrics.csv, slices.csv | fig1_effects | Original predictions and descriptive subgroups. Bars show 95% paired group bootstrap intervals. Low loading is at most 0.01 mg/g. Remote means above the training 95th percentile for nearest other-group standardized distance. |
| Figure 2 | metrics.csv, decomposition.csv | fig2_drivers | Original timing and group MAE on the log scale. Contributions retain the full group weights. |
| Figure 3 | z_predictions.csv, z_truth.csv, rh_scores.csv | fig3_screening | Top 37 of 361, activity above 1 mg/g. All seeds agree on each displayed count. Lines join three simulated loadings relative to the dry value. |
| Table 1 | metrics.csv | tab1_baselines | Frozen original outputs. Gain relative to each named reference. Four planned comparisons with two-sided sign exchanges and Holm adjustment. |
| Table 2 | metrics.csv | tab2_ablation | Mean hits and exploratory 30-comparison Holm results. The classifier-only swap affects the 80-tree variant. |
| Table 3 | slices.csv | tab3_slices | Recompute group means inside each subset. Intervals are descriptive. |
| Table 4 | slices.csv, rh_scores.csv | tab4_stress | Swapped inputs affect both complete predictors. Two test structures repeat across humidity conditions. |
| Table 5 | by_seed.csv | tab5_seeds | Each seed has the same 323 test groups. |
| Table 6 | constraint_scores.csv | tab6_nonnegative | Apply max(0, prediction) before scoring V and Z. Negative counts use 1,083 row–seed pairs. Recompute grids and Holm adjustment. |
| Table 7 | topology_diagnostics.csv, data/topology.csv | tab7_topology | Exact label matches in D or V. Unknown groups form separate blocks. The unmatched subset contains 12 of 14 active rows. |

Training parameters and the reference environment appear in configs/recipe.json. The bootstrap uses 10,000 paired draws with seed 71. The planning simulation uses seed 6119. The primary interval spans the 10% target. Estimated power for that target was 7.56% at 0.0125. Group isolation leaves some shared topologies. Top-37 ties follow source order, which is sorted by loading. A constant predictor therefore gives an artefactual perfect hit count. The four planned references and ET20 have no tie at the cutoff. Use the evidence for the single simulated library and its 45% RH operating point.
