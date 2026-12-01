# table3_r1000_b0_mlp_TMLE

Truth E(Y^a=1) = 0.2876. Bias and SE are x 100; CP is % of 95% intervals covering the truth. Emp SE is the SD of the estimates across datasets.

## Scenario I, correct

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | Paper bias | Paper SE | Paper CP | ms/fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMLE-A | 1000 | 0.17 | 2.15 | 1.61 | 85.4 | 0.12 | 2.55 | 94.5 | 175.2 |

## Scenario I, misspecified outcome

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | Paper bias | Paper SE | Paper CP | ms/fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMLE-A | 1000 | -1.76 | 1.84 | 1.63 | 77.3 | 0.11 | 2.56 | 94.5 | 176.0 |

## Scenario I, misspecified exposure

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | Paper bias | Paper SE | Paper CP | ms/fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMLE-A | 1000 | 0.17 | 2.15 | 1.61 | 85.4 | 0.11 | 2.38 | 94.4 | 176.1 |

## Scenario II, correct

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | Paper bias | Paper SE | Paper CP | ms/fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMLE-A | 1000 | 0.04 | 1.82 | 2.47 | 99.2 | 0.06 | 1.87 | 94.2 | 285.7 |

## Scenario II, misspecified outcome

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | Paper bias | Paper SE | Paper CP | ms/fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMLE-A | 1000 | -0.44 | 1.79 | 2.53 | 99.4 | 0.04 | 1.87 | 94.7 | 284.6 |

## Scenario II, misspecified exposure

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | Paper bias | Paper SE | Paper CP | ms/fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMLE-A | 1000 | 0.04 | 1.82 | 2.47 | 99.2 | 0.06 | 1.84 | 94.2 | 285.1 |

## Scenario III, correct

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | Paper bias | Paper SE | Paper CP | ms/fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMLE-B | 1000 | -0.01 | 1.97 | 5.11 | 100.0 | 0.03 | 2.09 | 93.7 | 381.7 |

## Scenario III, misspecified outcome

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | Paper bias | Paper SE | Paper CP | ms/fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMLE-B | 1000 | -0.54 | 2.01 | 5.31 | 100.0 | 0.01 | 2.10 | 93.7 | 381.9 |

## Scenario III, misspecified exposure

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | Paper bias | Paper SE | Paper CP | ms/fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMLE-B | 1000 | -0.01 | 1.97 | 5.11 | 100.0 | 0.03 | 2.10 | 93.9 | 381.5 |
