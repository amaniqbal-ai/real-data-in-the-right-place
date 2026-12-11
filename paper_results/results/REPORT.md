# Results report - plantdoc_collapse_v2

Generated Mon Dec  7 08:28:09 2026 by pipeline v2.1.1.

Main generator: **sd15**; also run: rv51, sd21b.
Replicates: 3 (new split + new generator seeds each); classifier seeds per replicate: 3; generations: 5; budget: 30 real images per target.

## Key numbers (PlantDoc, resnet50, test split, 95% bootstrap CI over test images)

| arm | generation | target recall | 95% CI | macro-F1 | diff vs B [95% CI] | diff vs baseline [95% CI] |
|---|---|---|---|---|---|---|
| A | 1 | 0.284 | [0.260, 0.309] | 0.580 | -0.458 [-0.489, -0.425] | -0.451 [-0.484, -0.418] |
| A | 5 | 0.000 | [0.000, 0.000] | 0.495 | -0.748 [-0.776, -0.718] | -0.735 [-0.764, -0.707] |
| ACC | 1 | 0.742 | [0.715, 0.770] | 0.670 | +0.000 [+0.000, +0.000] | +0.006 [-0.015, +0.028] |
| ACC | 5 | 0.758 | [0.731, 0.786] | 0.679 | +0.010 [-0.011, +0.031] | +0.022 [+0.004, +0.044] |
| B | 1 | 0.742 | [0.715, 0.770] | 0.670 |  | +0.006 [-0.015, +0.028] |
| B | 5 | 0.748 | [0.718, 0.776] | 0.676 |  | +0.012 [-0.008, +0.035] |
| C | 1 | 0.742 | [0.715, 0.770] | 0.670 | +0.000 [+0.000, +0.000] | +0.006 [-0.015, +0.028] |
| C | 5 | 0.744 | [0.716, 0.772] | 0.674 | -0.003 [-0.025, +0.018] | +0.009 [-0.013, +0.030] |
| D | 1 | 0.284 | [0.260, 0.309] | 0.580 | -0.458 [-0.489, -0.425] | -0.451 [-0.484, -0.418] |
| D | 5 | 0.010 | [0.004, 0.015] | 0.493 | -0.738 [-0.768, -0.708] | -0.726 [-0.756, -0.697] |
| NR | 1 | 0.284 | [0.260, 0.309] | 0.580 | -0.458 [-0.489, -0.425] | -0.451 [-0.484, -0.418] |
| NR | 5 | 0.304 | [0.277, 0.328] | 0.592 | -0.444 [-0.479, -0.411] | -0.431 [-0.466, -0.400] |
| RO10 | 0 | 0.481 | [0.449, 0.513] | 0.620 |  | -0.255 [-0.285, -0.224] |
| RO20 | 0 | 0.682 | [0.652, 0.712] | 0.671 |  | -0.053 [-0.074, -0.034] |
| RO5 | 0 | 0.301 | [0.274, 0.329] | 0.585 |  | -0.435 [-0.466, -0.403] |
| SW10 | 1 | 0.608 | [0.577, 0.641] | 0.661 | -0.133 [-0.162, -0.107] | -0.127 [-0.155, -0.099] |
| SW10 | 5 | 0.508 | [0.477, 0.538] | 0.633 | -0.240 [-0.272, -0.210] | -0.228 [-0.258, -0.198] |
| SW20 | 1 | 0.721 | [0.693, 0.751] | 0.667 | -0.020 [-0.042, +0.001] | -0.014 [-0.034, +0.007] |
| SW20 | 5 | 0.667 | [0.638, 0.698] | 0.672 | -0.081 [-0.104, -0.055] | -0.068 [-0.092, -0.042] |
| SW5 | 1 | 0.499 | [0.469, 0.531] | 0.640 | -0.243 [-0.275, -0.213] | -0.237 [-0.268, -0.205] |
| SW5 | 5 | 0.326 | [0.297, 0.358] | 0.594 | -0.422 [-0.458, -0.386] | -0.410 [-0.445, -0.374] |
| baseline | 0 | 0.735 | [0.707, 0.764] | 0.678 |  |  |
| realfull | 0 | 0.812 | [0.787, 0.839] | 0.680 |  | +0.076 [+0.055, +0.099] |

## Arms

- baseline: 30 real images per target, no synthetic data.
- realfull: all real training images (reference ceiling).
- A: generator trained on synthetic only; classifier gets 100 synthetic per target.
- B: generator gets 30 real + synthetic; classifier gets 30 real + 70 synthetic.
- C: generator synthetic only; classifier 30 real + 70 synthetic (classifier anchoring only).
- D: generator 30 real + synthetic; classifier 100 synthetic (generator anchoring only).
- NR: no recursion: every generation sampled again from the generation-0 generator.
- ACC: accumulate: generator trains on real + all earlier synthetic; classifier 30 real + 70 synthetic drawn from all generations.
- SWb: anchor sweep with b real images (b in [5, 10, 20]); b=0 is A and b=30 is B.
- ROb: control with only b real images per target and no synthetic images (b in [5, 10, 20]).
- Mixed model: fitted on generations 2-5; generation 1 is the shared start of the arms.

## Files

- tables/: all numbers (CSV), mixed_model.txt, generator_screening.csv
- figures/: PNG + PDF figures
- expert_packet/: blinded images + rating form for the plant pathologist (the answer key is in expert_packet_KEY/, do not send it)
- data_report/: dataset inspection (classes, counts, bad images, duplicates, text files)
- logs/: run log, GPU monitor, failed jobs