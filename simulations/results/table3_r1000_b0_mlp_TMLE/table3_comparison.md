# Table 3 replication: ours vs paper

1000 datasets per scenario. Each cell is **ours / paper**. Bias and SE x 100; our SE is the empirical SE (SD of the estimates across datasets). Our CP is from the influence-function interval (TMLE only; the other methods have no per-dataset interval without a bootstrap). The paper's CP is from a 1,000-resample bootstrap. Truth E(Y^1) = 0.2876.

| Scenario | Method | Bias (i) | SE (i) | CP (i) | Bias (ii) | SE (ii) | CP (ii) | Bias (iii) | SE (iii) | CP (iii) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I | TMLE-A | 0.17 / 0.12 | 2.15 / 2.55 | 85.4 / 94.5 | -1.76 / 0.11 | 1.84 / 2.56 | 77.3 / 94.5 | 0.17 / 0.11 | 2.15 / 2.38 | 85.4 / 94.4 |
| II | TMLE-A | 0.04 / 0.06 | 1.82 / 1.87 | 99.2 / 94.2 | -0.44 / 0.04 | 1.79 / 1.87 | 99.4 / 94.7 | 0.04 / 0.06 | 1.82 / 1.84 | 99.2 / 94.2 |
| III | TMLE-B | -0.01 / 0.03 | 1.97 / 2.09 | 100.0 / 93.7 | -0.54 / 0.01 | 2.01 / 2.10 | 100.0 / 93.7 | -0.01 / 0.03 | 1.97 / 2.10 | 100.0 / 93.9 |

(i) correctly specified; (ii) misspecified outcome model; (iii) misspecified exposure model.
