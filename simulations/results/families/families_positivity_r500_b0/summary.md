# families_positivity_r500_b0

Truth E(Y^a=1) is shown per scenario. Bias and SE are x 100; CP is % of 95% intervals covering the truth. Emp SE is the SD of the estimates across datasets.

## Scenario D2-I, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -1.00 | 2.22 | 2.11 | 92.8 | 500 |
| TMLE-A (spline) | 500 | -0.22 | 2.12 | 1.97 | 93.0 | 500 |
| TMLE-A (spline_int2) | 500 | -0.03 | 2.25 | 2.22 | 95.2 | 500 |
| TMLE-A (spline_int3) | 500 | -0.01 | 2.24 | 2.21 | 95.0 | 500 |

## Scenario D2-I, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.03 | 2.15 | 2.11 | 94.0 | 500 |
| TMLE-A (spline) | 500 | 0.01 | 2.09 | 1.97 | 93.8 | 500 |
| TMLE-A (spline_int2) | 500 | -0.01 | 2.24 | 2.20 | 95.6 | 500 |
| TMLE-A (spline_int3) | 500 | -0.01 | 2.24 | 2.20 | 95.4 | 500 |

## Scenario D2-I-pos2, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -3.53 | 7.65 | 10.10 | 93.2 | 500 |
| TMLE-A (spline) | 500 | -0.89 | 3.03 | 2.17 | 81.2 | 500 |
| TMLE-A (spline_int2) | 500 | -0.54 | 3.64 | 2.45 | 80.8 | 500 |
| TMLE-A (spline_int3) | 500 | -0.47 | 3.61 | 2.45 | 81.2 | 500 |

## Scenario D2-I-pos2, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.16 | 7.16 | 10.14 | 89.8 | 500 |
| TMLE-A (spline) | 500 | -0.05 | 3.01 | 2.16 | 84.8 | 500 |
| TMLE-A (spline_int2) | 500 | -0.07 | 3.64 | 2.43 | 83.2 | 500 |
| TMLE-A (spline_int3) | 500 | -0.06 | 3.61 | 2.42 | 83.0 | 500 |

## Scenario D2-I-pos3, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.06 | 13.86 | 46.41 | 88.0 | 500 |
| TMLE-A (spline) | 500 | -1.38 | 3.42 | 1.93 | 67.8 | 500 |
| TMLE-A (spline_int2) | 500 | -1.11 | 3.56 | 1.92 | 69.2 | 500 |
| TMLE-A (spline_int3) | 500 | -1.08 | 3.55 | 1.93 | 68.8 | 500 |

## Scenario D2-I-pos3, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 4.75 | 13.20 | 46.64 | 86.6 | 500 |
| TMLE-A (spline) | 500 | 0.25 | 3.42 | 1.93 | 70.0 | 500 |
| TMLE-A (spline_int2) | 500 | 0.24 | 3.53 | 1.91 | 69.2 | 500 |
| TMLE-A (spline_int3) | 500 | 0.24 | 3.52 | 1.91 | 69.4 | 500 |
