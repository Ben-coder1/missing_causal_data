## ADEMP Simulation Description

|  |  |
|---|---|
| **Aims** | Compare TMLE-A and TMLE-B with complete-case analysis, multiple imputation, iterated conditional expectation, and inverse probability weighting. Compare the results with Wen and McGee’s Table 3. |
| **DGM: Model structure** | Generate independent rows. In the equations below, a binary variable $X$ with predictor $\eta_X$ is drawn from $\mathrm{Bernoulli}(1/[1+\exp(-\eta_X)])$, conditional on the variables on the right. Draw the covariates first, then exposure, the observation indicators in the order shown, and finally the outcome.<br><br>Draw $U_1,U_2,U_3$ independently from $\mathrm{Bernoulli}(0.5)$. Draw $L_{M,1}$, $L_{M,2}$, and $L_O$, in that order, with predictors<br><br>$\eta_{L_{M,1}} = 1-4U_1+U_2,$<br>$\eta_{L_{M,2}} = 1+3U_1-2U_2,$<br>$\eta_{L_O} = U_1-U_3.$<br><br>In Scenarios II and III, next draw $U_4,U_5,U_6$ independently from the standard normal distribution, independently of the preceding variables. Generate exposure and the observation indicators as follows:<br><br>**Scenario I.** $\eta_A=-1+L_{M,1}-2L_{M,2}+2L_O$ and $\eta_R=2-2L_O$. Observe $A$ and both partially observed confounders when $R=1$.<br>**Scenario II.** $\eta_A=-1+L_{M,1}-2L_{M,2}+L_O+3U_4+U_6$. Draw $R_L$ with $\eta_{R_L}=1+U_5-U_6+3L_O$ and then $R_A$ with $\eta_{R_A}=0.5+2U_4-U_5+A+3L_O+L_{M,1}-L_{M,2}+R_L$. Observe both partially observed confounders when $R_L=1$.<br>**Scenario III.** Use the exposure law from Scenario II. Draw $R_{L,1}$ with predictor $1+U_5-U_6+3L_O$, then $R_{L,2}$ with predictor $2+U_5-U_6+3L_O-2L_{M,1}$, then $R_A$ with predictor $0.5+2U_4-U_5+A+3L_O+L_{M,1}-L_{M,2}+R_{L,1}-R_{L,2}$. Observe $L_{M,j}$ when $R_{L,j}=1$.<br><br>In all scenarios, draw $Y$ with predictor<br><br>$\eta_Y=-1+A-L_{M,1}-L_{M,2}+L_O-2L_{M,1}L_{M,2}-2L_{M,1}L_O.$<br><br>Keep $Y$ and $L_O$ for every row. In Scenarios II and III, observe $A$ when $R_A=1$. Set each unobserved value to missing after all the draws, and keep the $U$ variables out of the analysis. Compute the true mean by setting $A=1$ in the outcome probability and summing it over the exact covariate distribution. |
| **Estimand** | The population mean outcome if everyone received exposure 1, $\psi=\mathbb{E}[Y^1]$, and a nominal 95% confidence interval for $\psi$ when available. All three scenarios share the same true mean, approximately 0.288. |
| **Methods** | **I and II.** Complete-case TMLE, multiple imputation with complete-data TMLE, ICE-A, IPW-A, TMLE-A.<br>**III.** Complete-case TMLE, multiple imputation with complete-data TMLE, ICE-B, IPW-B, TMLE-B. |
| **Performance measures** | For point estimates $\widehat{\psi}_1,\ldots,\widehat{\psi}_m$, report bias as $100(m^{-1}\sum_{r=1}^{m}\widehat{\psi}_r-\psi)$. For the $k$ available intervals $[L_r,U_r]$, report coverage as $100k^{-1}\sum_{r=1}^{k}\mathbf{1}(L_r\leq\psi\leq U_r)$. Calculate coverage separately for each interval procedure. Also report empirical standard errors for the comparison with Table 3. |

## Design Table

| Run | Individuals per dataset | Datasets per scenario | Bootstrap resamples per dataset |
|---|---:|---:|---:|
| Full replication | 2,500 | 1,000 | 1,000 |
| Default replication | 2,500 | 1,000 | 0 |
| Smaller bootstrap run | 2,500 | 100 | 100 |
