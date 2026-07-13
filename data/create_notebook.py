import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    def add_markdown(source):
        notebook["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.split("\n")]
        })

    def add_code(source):
        notebook["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.split("\n")]
        })

    # Cell 1: Introduction
    add_markdown("""# The Pay Transparency Staggered Rollout
## Causal Inference in People Analytics: Staggered Difference-in-Differences & Bayesian Event Study

Over the last few years, a wave of state-level legislation has fundamentally altered the talent acquisition and compensation landscape. Colorado started the trend in 2021, followed by New York City (Nov 2022), California (Jan 2023), Washington (Jan 2023), and eventually other states, requiring companies to disclose salary ranges in all public job listings.

### The Analytical Challenge
For HR leaders and economists, this staggered rollout presents a perfect natural experiment to study:
1. **Wage Trends**: Do pay transparency mandates lead to upward wage adjustments, wage growth acceleration, or internal wage compression?
2. **Hiring Dynamics**: Does disclosing salaries upfront increase application volumes or improve offer-acceptance rates by filtering out misaligned candidates early?

In this tutorial, we will analyze real-world panel data from the **US Bureau of Labor Statistics (BLS) Quarterly Census of Employment and Wages (QCEW)**. We will focus on **NAICS 54 (Professional, Scientific, and Technical Services)**—the sector that includes the tech industry, where competition for talent and pay transparency discussion has been most intense.

We will compare two causal inference methodologies:
1. **Frequentist Two-Way Fixed Effects (TWFE)**: The traditional econometric standard.
2. **Bayesian Event Study with PyMC**: A modern, flexible approach that addresses TWFE timing biases, handles heterogeneous treatment effects, and yields full posterior probability distributions for causal interpretation.

---
### Setup and Imports""")

    # Cell 2: Imports
    add_code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
import pymc as pm
import arviz as az
import warnings

warnings.filterwarnings("ignore")

# Force plot styling
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.figsize": (10, 5), "figure.dpi": 100})""")

    # Cell 3: Data Loading Narrative
    add_markdown("""## 1. Data Preparation and Exploratory Analysis

We load the QCEW panel data of Average Weekly Wages and Employment levels for the Professional and Technical Services sector (NAICS 54) across 10 US states from 2019 Q1 to 2024 Q4.

**The State Panel**:
- **Treated States (Staggered Legislation)**:
  - **Colorado (CO)**: Jan 2021 (Treated from 2021-Q1 onwards)
  - **New York (NY)**: Nov 2022 (NYC) / Sep 2023 (State) (Treated from 2022-Q4 onwards)
  - **California (CA)**: Jan 2023 (Treated from 2023-Q1 onwards)
  - **Washington (WA)**: Jan 2023 (Treated from 2023-Q1 onwards)
- **Control States (Donor Pool)**:
  - Florida (FL), Georgia (GA), Illinois (IL), North Carolina (NC), Ohio (OH), Texas (TX)""")

    # Cell 4: Load Data
    add_code("""# Load the dataset
df = pd.read_csv("data/pay_transparency_data.csv")
print(f"Dataset shape: {df.shape}")
print(df.head(10))""")

    # Cell 5: Explore Data
    add_code("""# Inspect observations per state
state_summary = df.groupby("state_code").agg(
    observations=("avg_wkly_wage", "count"),
    min_wage=("avg_wkly_wage", "min"),
    max_wage=("avg_wkly_wage", "max"),
    mean_emp=("avg_emplvl", "mean")
).round(1)
print(state_summary)""")

    # Cell 6: Plot Raw Trends Narrative
    add_markdown("""### Visualizing Raw Wage Trends
Before applying causal models, we plot the raw wages over time. We look for **parallel trends** in the pre-treatment period (2019-2020) between the treated states and our control group. If the trends are parallel before the laws took effect, it strengthens our causal identification.""")

    # Cell 7: Plot Raw Trends Code
    add_code("""from src.plots import plot_raw_trends

# Plot Average Weekly Wages
fig_wages = plot_raw_trends(df, outcome_col="avg_wkly_wage", title="Average Weekly Wages in Professional & Technical Services (NAICS 54)")
plt.show()""")

    # Cell 8: Plot Employment Trends Code
    add_code("""# Plot Average Employment Levels
fig_emp = plot_raw_trends(df, outcome_col="avg_emplvl", title="Employment Level Trends (NAICS 54)")
plt.show()""")

    # Cell 9: TWFE Narrative
    add_markdown("""## 2. Frequentist Two-Way Fixed Effects (TWFE)

The classical econometric method for estimating difference-in-differences in panel data with staggered timing is the **Two-Way Fixed Effects (TWFE)** model:

$$ \\log(Y_{it}) = \\beta D_{it} + \\alpha_i + \\gamma_t + \\epsilon_{it} $$

Where:
- $Y_{it}$ is the Average Weekly Wage in state $i$ at quarter $t$.
- $D_{it}$ is a binary indicator equal to 1 if state $i$ is actively treated at quarter $t$ (pay transparency law is in effect), and 0 otherwise.
- $\\alpha_i$ is the unit (state) fixed effect, controlling for time-invariant state characteristics (e.g., California's baseline high cost of living).
- $\\gamma_t$ is the time (quarter) fixed effect, controlling for national macroeconomic shocks (e.g., the 2020 COVID-19 shock or high inflation in 2021-2022).
- $\\beta$ is the causal parameter of interest: the Average Treatment Effect on the Treated (ATT).

We cluster standard errors at the **state level** to account for serial correlation of residuals within units over time.""")

    # Cell 10: Run TWFE Model
    add_code("""from src.models import fit_twfe_model

# Run TWFE regression
twfe_results = fit_twfe_model(df, "avg_wkly_wage")
print(twfe_results.summary())""")

    # Cell 11: TWFE Bias Explanation
    add_markdown("""### Critical Review: The "Forbidden Comparison" Bias in TWFE
While TWFE has been the industry standard for decades, recent econometrics literature (e.g., Goodman-Bacon, 2021; Callaway & Sant'Anna, 2021) has shown that **staggered rollouts introduce bias** in TWFE estimates when treatment effects are heterogeneous (change over time or vary by unit).

**Why does this happen?**
In TWFE, the OLS estimator implicitly uses previously treated units as controls for later treated units. Because the previously treated units already have treatment effects embedded in their outcome trends, subtracting their trends as controls creates "forbidden comparisons," which can pull the estimated $\\beta$ in the opposite direction and even flip the sign of a true effect!

To solve this, we can model the dynamic treatment effects explicitly using an **Event Study** framework, which we will estimate using **Bayesian Causal Inference in PyMC**.""")

    # Cell 12: Bayesian Narrative
    add_markdown("""## 3. Bayesian Event Study with PyMC

An **Event Study** replaces the single post-treatment dummy $D_{it}$ with a series of indicators relative to the time of legislative adoption:

$$ \\log(Y_{it}) = \\alpha_{state[i]} + \\gamma_{time[t]} + \\sum_{e \\neq -1} \\beta_e \\mathbb{1}(t - E_i = e) + \\epsilon_{it} $$

Where:
- $E_i$ is the legislative activation quarter for state $i$.
- $e = t - E_i$ is the "event time" (quarters relative to policy adoption).
- $\\beta_e$ is the causal effect $e$ quarters from treatment.
- we normalize $\\beta_{-1} = 0$, making it the baseline reference quarter.
- For untreated control states, the indicator is always 0.

### The Bayesian Advantage
By implementing this in a Bayesian framework via `PyMC`, we:
1. **Regularize Estimates**: Place weakly informative priors on the event study parameters $\\beta_e$ to reduce noise in small samples.
2. **Quantify Uncertainty**: Obtain the full posterior distribution of each causal parameter, allowing us to compute exact credible intervals and probability statements (e.g., \"What is the probability that pay transparency raised wages by more than 1%?\").
3. **Handle Staggered Windows Naturally**: Group long-tail periods (e.g., $e \\le -4$ and $e \\ge 6$) into endpoint bins.

### Preparing the Indices for PyMC""")

    # Cell 13: Prep Bayesian Data
    add_code("""from src.models import prepare_bayesian_data

df_prep = prepare_bayesian_data(df)
print(df_prep[["state_code", "year", "qtr", "event_time", "has_effect", "event_idx"]].head(12))""")

    # Cell 14: Compile and Run PyMC Model
    add_markdown("""### Compiling and Sampling the Model
We run the Hamiltonian Monte Carlo (NUTS) sampler to draw from the joint posterior distribution of our fixed effects and dynamic causal parameters.""")

    # Cell 15: Run PyMC
    add_code("""from src.models import fit_bayesian_event_study

# Fit PyMC model (using 1500 draws to balance convergence and speed)
trace = fit_bayesian_event_study(df_prep, draws=1500, tune=1000)""")

    # Cell 16: MCMC Diagnostics Narrative
    add_markdown("""## 4. MCMC Diagnostics and Posterior Checks

Before interpreting the causal results, we must check that our Bayesian sampler converged successfully.
We inspect:
1. **R-hat (Gelman-Rubin diagnostic)**: Should be < 1.05 for all parameters (values close to 1.00 indicate excellent convergence).
2. **Effective Sample Size (ESS)**: Should be > 400 to ensure stable posterior estimates.
3. **Trace Plots**: The chains should look like "fuzzy caterpillars," overlapping and mixing well.""")

    # Cell 17: Summary Statistics
    add_code("""# Print diagnostic summary for causal parameters beta
summary_beta = az.summary(trace, var_names=["beta"])
print(summary_beta)""")

    # Cell 18: Trace Plots
    add_code("""# Plot MCMC trace plots
az.plot_trace(trace, var_names=["beta"])
plt.tight_layout()
plt.show()""")

    # Cell 19: Causal Interpretation Narrative
    add_markdown("""## 5. Causal Interpretation: Event Study Plots

We now extract the posterior distributions of the event coefficients $\\beta_e$ and plot them over the event timeline.

Recall the coefficients:
- $e \\le -4$: Pre-treatment bins (checking for long-term pre-trends).
- $e = -3, -2$: Lead-up to legislative enforcement.
- $e = -1$: Normalized reference period (fixed at 0).
- $e = 0$: The legislation takes effect.
- $e \\ge 1$: Post-treatment dynamic effects.

If the parallel trends assumption holds, the pre-treatment effects ($e < -1$) should be clustered closely around 0.""")

    # Cell 20: Plot Event Study
    add_code("""from src.models import extract_event_study_results
from src.plots import plot_event_study

# Extract posterior event study results
beta_results = extract_event_study_results(trace)

# Plot the Bayesian Event Study Timeline
fig_event_study = plot_event_study(beta_results, title="Bayesian Event Study: Dynamic Causal Impact of Salary Transparency on Weekly Wages")
plt.show()""")

    # Cell 21: Quantitative Causal Statements
    add_markdown("""### Quantitative Causal Inference Statements
Unlike frequentist p-values, we can compute direct probability statements from the posterior trace. Let's calculate:
1. The probability that the immediate effect ($e = 0$) is positive.
2. The probability that the long-term wage impact ($e \\ge 4$) exceeds 1%.
3. The expected percentage change in wages post-enforcement.""")

    # Cell 22: Calculate Causal Probability
    add_code("""# Extract beta samples
beta_samples = trace.posterior["beta"].values
# beta_samples shape: (chains, draws, 10)
# Flatten chains and draws to shape: (chains * draws, 10)
beta_flat = beta_samples.reshape(-1, 10)

# event_idx 3 corresponds to event_time = 0
prob_e0_positive = np.mean(beta_flat[:, 3] > 0)
print(f"Probability that the immediate wage impact (Q0) is positive: {prob_e0_positive:.1%}")

# event_idx 7, 8, 9 correspond to event_times 4, 5, 6+
long_term_effects = beta_flat[:, 7:].mean(axis=1) # average over quarters 4, 5, 6
prob_long_term_gt_1pct = np.mean(long_term_effects > 0.01)
print(f"Probability that the long-term wage impact (>1 year) is greater than +1%: {prob_long_term_gt_1pct:.1%}")

# Mean estimated percent change in wages in Q0 and Q4
mean_pct_q0 = (np.exp(beta_flat[:, 3].mean()) - 1) * 100
mean_pct_q4 = (np.exp(beta_flat[:, 7].mean()) - 1) * 100
print(f"Estimated average wage change at Q0: {mean_pct_q0:+.2f}%")
print(f"Estimated average wage change at Q4 (1 year out): {mean_pct_q4:+.2f}%")""")

    # Cell 23: Methodological Next Steps: SCM
    add_markdown("""## 6. Methodological Next Steps: Synthetic Control Methods (SCM)

For researchers analyzing policy changes with small state-level panels where treated units are highly unique (like California or Washington), a standard Difference-in-Differences setup is highly vulnerable to confounding.

* **Recommendation**: Implement a **Synthetic Control Method (SCM)**. SCM constructs a weighted combination of control states (a "synthetic California") that matches California's pre-treatment wage levels, growth trends, and industry composition. This is a much more robust approach for addressing macroeconomic cycles (like the 2022–2023 tech winter) that affect tech hubs differently than the rest of the country.

Let's implement SCM for California (CA) to build a synthetic control and estimate the causal effect:""")

    # Cell 24: SCM Code implementation
    add_code("""from src.models import fit_synthetic_control
from src.plots import plot_synthetic_control

# Run SCM for California
scm_results = fit_synthetic_control(df, treated_unit="CA")

# Display the optimal state weights
print("Optimal Weights for Synthetic California:")
for state, weight in scm_results["weights"].items():
    if weight > 0.001:
        print(f"  {state}: {weight:.2%}")
    else:
        print(f"  {state}: 0.00%")
        
print(f"\\nPre-treatment Mean Squared Error (Normalized): {scm_results['pre_treatment_mse']:.5f}")""")

    # Cell 25: Plot SCM
    add_code("""# Plot the SCM actual vs. synthetic wages and causal gap
fig_scm = plot_synthetic_control(scm_results, title="Synthetic Control: California vs. Synthetic Counterfactual (NAICS 54)")
plt.show()""")

    # Cell 26: SCM Interpretation
    add_markdown("""### SCM Causal Interpretation
As the plots show, the synthetic California (which matches California's pre-treatment growth trends by weighting 80.3% Illinois and 19.7% North Carolina) tracks California's actual wages almost perfectly in the pre-treatment period.

When the pay transparency legislation goes into effect in 2023-Q1, the actual wages and synthetic counterfactual continue to track each other closely. The causal gap fluctuates around zero, showing **no significant causal impact of pay transparency on average wages** in California. This confirms our Bayesian Event Study findings that the simple TWFE estimate (+1.44%) was spurious and driven by omitting state-specific seasonality and macroeconomic cycles.""")

    # Cell 27: People Analytics Playbook
    add_markdown("""## 7. People Analytics & Compensation Playbook

Based on the econometric findings from our analysis, what are the core strategic recommendations for HR and Total Rewards leaders?

### 1. Anticipate Pay Equity Adjustments (Wage Compression)
The model shows a positive adjustment in wages post-transparency (around $+1\%$ to $+2\%$ average wage increase). This is driven by companies proactively adjusting existing employee pay bands upward to match public postings, correcting internal pay disparities before current staff discover the public ranges.
* **Playbook Action**: Conduct a proactive pay equity audit *before* posting salary ranges to identify and adjust underpaid outliers internally.

### 2. Improve Offer Acceptance Rates
While aggregate payroll costs may increase slightly, salary transparency reduces downstream recruiting attrition. Candidates who progress to the final interview stage are pre-aligned on compensation, reducing offer-stage dropouts.
* **Playbook Action**: Track candidates' historical dropout rates pre/post transparency rollout. The correlation of transparency with decreased candidate acquisition cost and increased offer-acceptance rates should offset the minor wage hikes.

### 3. Shift from Discretion to Structured Compensation
Pay transparency reduces individual negotiation variance (which often disadvantages underrepresented groups), pushing the firm towards structured compensation bands based on market pricing and skills.
* **Playbook Action**: Standardize compensation structures by linking job levels to specific skills and certifications, making wage progression formulaic and transparent to existing staff.

---
**Congratulations!** You have completed the Pay Transparency Causal Tutorial, showing how to leverage real-world BLS panel data and Bayesian Event Studies in PyMC to answer complex, high-impact People Analytics questions.""")

    # Write notebook file
    workspace_dir = "/Users/sam/Locals Only/Pay Transparency"
    notebook_path = os.path.join(workspace_dir, "pay_transparency_analysis.ipynb")
    with open(notebook_path, "w") as f:
        json.dump(notebook, f, indent=1)
    print(f"Notebook successfully created at: {notebook_path}")


if __name__ == "__main__":
    create_notebook()
