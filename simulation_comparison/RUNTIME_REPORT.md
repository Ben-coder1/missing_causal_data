# TMLE runtime profiling and scaling

Complete Python fits of TMLE-A and TMLE-B were timed on Python-generated data with n = 2,500. Each reported median uses 5 unprofiled repeats on the same dataset. Both estimators and all model configurations receive identical data within each dimension setting.

## Baseline runtime medians

The baseline has 2 fully observed confounders, 2 partially observed confounders, and 2 exposure levels. Every exposure level is targeted.

| Estimator | Nuisance fits | Median seconds | Interquartile range | Repeats | Warnings |
| --- | --- | --- | --- | --- | --- |
| TMLE-A | Logistic | 0.0481 | 0.0399 to 0.0834 | 5 | 0 |
| TMLE-A | Neural probabilities | 0.6796 | 0.4306 to 0.7539 | 5 | 0 |
| TMLE-A | Neural probabilities and outcomes | 0.9099 | 0.8570 to 1.1946 | 5 | 0 |
| TMLE-B | Logistic | 0.0963 | 0.0841 to 0.1200 | 5 | 0 |
| TMLE-B | Neural probabilities | 0.6926 | 0.6579 to 1.9362 | 5 | 0 |
| TMLE-B | Neural probabilities and outcomes | 0.7751 | 0.7395 to 1.2616 | 5 | 0 |

![Median full fit runtimes](results/runtime_benchmark/baseline_runtime.png)

The logistic configuration uses the default unpenalized probability regressions and logistic outcome GLMs. Neural probabilities use a standardized, 16-unit MLP classifier (alpha 0.1, early stopping, maximum 500 iterations, random state 42). Neural outcomes use the existing fractional-response network with 8 hidden units, alpha 0.01, maximum 500 iterations, and random state 42. Targeting and link functions remain unchanged.

## Runtime as dimensions change

Each experiment varies one dimension while holding the other two at the baseline. The exposure experiment changes both the number of observed exposure classes and the number of requested targets, since every class is targeted. Its timing includes both multiclass probability fitting and the extra target-specific fits.

![Runtime scaling with confounders and exposure levels](results/runtime_benchmark/runtime_scaling.png)

Solid lines with filled squares show TMLE-B; dashed lines with hollow circles show TMLE-A. Lines show medians; shaded regions show the interquartile range. The vertical axis is logarithmic. All times are seconds per complete fit.

Each dimension setting uses a separately generated dataset and seed. A larger L_M setting is not a smaller table with extra columns appended. The curves therefore include data-dependent fitting and optimizer stopping behavior as well as dimension changes. Five repeats measure runtime variation on one dataset per setting; a dip at four columns does not establish that adding columns makes the algorithm faster.

### Partially observed confounders

| Partially observed confounders | A logistic | B logistic | A neural pi | B neural pi | A neural all | B neural all |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0569 | 0.0654 | 0.6993 | 0.7288 | 0.7954 | 1.0838 |
| 2 | 0.0481 | 0.0963 | 0.6796 | 0.6926 | 0.9099 | 0.7751 |
| 4 | 0.0310 | 0.1436 | 0.5539 | 1.0567 | 1.1667 | 1.6524 |
| 8 | 0.0475 | 0.2417 | 0.7271 | 3.1555 | 0.6492 | 2.9783 |

### Exposure levels and targets

| Exposure levels and targets | A logistic | B logistic | A neural pi | B neural pi | A neural all | B neural all |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.0481 | 0.0963 | 0.6796 | 0.6926 | 0.9099 | 0.7751 |
| 3 | 0.1032 | 0.1218 | 0.8344 | 1.0197 | 0.9951 | 1.6893 |
| 5 | 0.0488 | 0.1027 | 0.5028 | 0.6191 | 0.4644 | 1.1768 |
| 8 | 0.0717 | 0.1412 | 0.3668 | 0.6079 | 0.5675 | 0.9959 |

### Fully observed confounders

| Fully observed confounders | A logistic | B logistic | A neural pi | B neural pi | A neural all | B neural all |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0558 | 0.0718 | 0.5294 | 0.5385 | 0.6869 | 0.7211 |
| 2 | 0.0481 | 0.0963 | 0.6796 | 0.6926 | 0.9099 | 0.7751 |
| 5 | 0.0418 | 0.1048 | 0.5446 | 1.0707 | 0.8255 | 1.2187 |
| 10 | 0.0900 | 0.1496 | 1.2823 | 1.3632 | 1.8595 | 2.1853 |
| 20 | 0.0839 | 0.1564 | 1.2367 | 1.0748 | 1.8450 | 2.6313 |

## Flamegraphs and raw profiles

[Open the interactive flamegraphs](results/runtime_benchmark/flamegraphs.html). Choose an estimator and model configuration, hover for times, click a frame to zoom, and use Reset to return to the full fit. Six baseline profiles cover both estimators and all three model configurations.

The flamegraphs attribute wall time to Python stacks and C-call boundaries. Native numerical kernels are attributed to the calling boundary; they do not show native instruction stacks. Profiling adds overhead, so profiled durations are excluded from the median timing tables. Separate standard-library cProfile files and function tables are supplied for inspection with pstats or other viewers.

![Baseline flamegraph previews](results/runtime_benchmark/flamegraph_preview.png)

The largest self-time entry in each separate cProfile run is shown below. Self time excludes called functions, and these percentages describe the profiled fit rather than the repeated runtime medians. The top three entries per configuration are saved in profile_hotspots.csv.

| Estimator | Nuisance fits | Largest self-time entry | Share of profiled self time |
| --- | --- | --- | --- |
| TMLE-A | Logistic | `~:<method 'reduce' of 'numpy.ufunc' objects>` | 6.9% |
| TMLE-A | Neural probabilities and outcomes | `neural_regression.py:loss_and_gradient` | 17.5% |
| TMLE-A | Neural probabilities | `_stochastic_optimizers.py:_get_updates` | 8.6% |
| TMLE-B | Logistic | `~:<method 'reduce' of 'numpy.ufunc' objects>` | 7.2% |
| TMLE-B | Neural probabilities and outcomes | `neural_regression.py:loss_and_gradient` | 14.8% |
| TMLE-B | Neural probabilities | `_stochastic_optimizers.py:_get_updates` | 9.0% |

## Measurement and data generation

One warmup fit precedes measurements for every estimator and configuration. Timed fits run serially with native BLAS/OpenMP thread pools limited to one thread. Each repeat rotates the order of the six configurations. The clock is perf_counter_ns. The timed region contains the complete public estimator call, including estimator copying, nuisance fits, prediction, targeting, and final averaging. Data generation, imports, configuration construction, plotting, and profiling are outside that region.

The generator in [python_datagen.py](python_datagen.py) supplies normal covariates, a categorical softmax exposure, and a binary logistic outcome. Observation depends on fully observed confounders. The first L_O and L_M columns carry the exposure and outcome signals; additional columns are noise covariates. The target complete-confounder fraction is approximately 70 percent and exposure observation approximately 85 percent. Repeats reuse the same data and fixed neural seeds: the spread measures runtime variation, rather than variation over independent simulated datasets. Dataset hashes verify that estimator calls leave the common inputs unchanged.

Before masking, the L_M columns are independent N(0, 1) draws. For q L_M columns, the observation probability of each entry in row i is `expit(logit(0.7 ** (1/q)) + 0.15 * L_O[i, 0])`. Entries are masked independently conditional on L_O, with unobserved entries stored as NaN. The qth-root calibration approximately maintains the joint complete-confounder fraction as q changes.

Future simulations that do not compare with the original R code should use the Python generator. Original-paper comparisons continue to use the saved R-generated datasets.

Environment: 3.13.5 Python, Windows-11-10.0.26300-SP0; NumPy 2.1.3, SciPy 1.15.3, scikit-learn 1.6.1, statsmodels 0.14.4. These are measured runtimes on this machine, rather than complexity guarantees.

## Reproduce

From the repository root:

```powershell
& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/profile_runtime.py
& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/render_runtime_report.py
```

Raw timings: [timings.csv](results/runtime_benchmark/timings.csv). Summary statistics: [runtime_summary.csv](results/runtime_benchmark/runtime_summary.csv). Settings, input counts, versions, and source hashes: [metadata.json](results/runtime_benchmark/metadata.json).
