# The Pay Transparency Staggered Rollout
## Causal Inference in People Analytics: Econometric & Bayesian Event Study Tutorial

This repository contains a comprehensive data science tutorial demonstrating how to use **Staggered Difference-in-Differences (DiD)** and **Bayesian Event Study** models to estimate the causal impact of state-level salary transparency laws on compensation and employment trends.

We use real-world, industry-level panel data from the **US Bureau of Labor Statistics (BLS) Quarterly Census of Employment and Wages (QCEW)**. Specifically, we analyze **NAICS 54 (Professional, Scientific, and Technical Services)**—the sector containing computer systems design, engineering, and consulting services—where the competition for talent is intense and pay transparency legislation has been highly debated.

---

## The Causal Scenario: Staggered Pay Transparency Rollout

Between 2021 and 2024, multiple US states enacted legislation requiring employers to disclose salary ranges in public job listings. Because these laws were implemented at different times, they create a natural experiment with a **staggered rollout**:

| State | FIPS Code | Legislation Effective Date | Panel Treatment Start |
|---|---|---|---|
| **Colorado** (CO) | `08` | January 1, 2021 | 2021-Q1 |
| **New York** (NY) | `36` | November 1, 2022 (NYC) | 2022-Q4 |
| **California** (CA) | `06` | January 1, 2023 | 2023-Q1 |
| **Washington** (WA) | `53` | January 1, 2023 | 2023-Q1 |
| **Control Group** | Various | Untreated (No wage transparency in listings) | Never |

### Analytical Questions
1. **Average Wage Level Causal Effect**: Do pay transparency mandates cause upward pressure on average weekly wages, or do they suppress wage growth?
2. **Employment Level Impact**: How does pay transparency affect hiring levels over time in treated states relative to control states?

---

## Project Structure

```
.
├── README.md                           # Tutorial overview and setup
├── pyproject.toml                     # Python dependencies (managed by uv)
├── pay_transparency_analysis.ipynb     # Interactive Jupyter Notebook tutorial
├── data/
│   ├── get_real_data.py               # Data fetcher & clean script (BLS QCEW API)
│   ├── create_notebook.py             # Script to programmatically generate the Jupyter Notebook
│   └── pay_transparency_data.csv      # Processed panel dataset (2019-2024)
└── src/
    ├── __init__.py
    ├── models.py                      # Econometric (TWFE) and PyMC Bayesian model wrappers
    └── plots.py                       # Plotting functions for trends and event study timelines
```

---

## Installation & Setup

We use `uv` for lightning-fast package management and reproducible environments.

### 1. Clone the repository and navigate to the directory
```bash
git clone <repository-url>
cd "Pay Transparency"
```

### 2. Install dependencies & initialize virtual environment
`uv` automatically reads `pyproject.toml` and builds the `.venv`:
```bash
uv sync
```

### 3. Run the data acquisition script
To download the latest real-world panel data directly from the BLS API:
```bash
uv run python data/get_real_data.py
```
*Note: A robust local cache is created under `data/cache` so subsequent runs are instant. The script also includes a realistic simulation fallback in case the BLS servers are unresponsive.*

### 4. Launch the Jupyter Notebook
Start Jupyter within the `uv` environment:
```bash
uv run jupyter notebook
```
Open `pay_transparency_analysis.ipynb` and execute the cells.

---

## Methodology Highlights

### 1. Two-Way Fixed Effects (TWFE)
The classic panel regression estimates:
$$ \log(\text{Wage}_{it}) = \beta \text{Treated}_{it} + \alpha_i + \gamma_t + \epsilon_{it} $$
We explore the critical role of standard error clustering in staggered panels. Under simple OLS standard errors, the salary transparency coefficient appears marginally significant ($\beta = +0.0144$, $p = 0.061$). However, clustering standard errors at the state level to account for correlation within states over time increases the standard error and makes the effect highly insignificant ($p = 0.477$). 

Furthermore, introducing state-specific seasonality controls (State $\times$ Quarter fixed effects) to control for localized quarterly wage cycles adjusts the estimate to $\beta = +0.0129$ ($p = 0.567$), demonstrating that the positive effect vanishes under robust specifications.

### 2. Bayesian Event Study (PyMC)
To address the "forbidden comparisons" bias arising from staggered rollout timing in TWFE, we build a hierarchical panel model in `PyMC` to estimate quarterly dynamic treatment effects $\beta_e$ relative to the event time $e = t - E_i$:
- Normalizes event time $e = -1$ as the reference period ($\beta_{-1} = 0$).
- Incorporates **state-specific seasonality random effects** ($\eta_{\text{state}, \text{qtr}} \sim \text{Normal}(0, 0.05)$) to control for quarterly variations across states (e.g., Q1 tech bonuses and equity vesting cycles in California and Washington).
- Once seasonality is controlled, the dynamic treatment effects dissipate, indicating the probability of a positive causal impact on average wages is close to random chance.

### 3. Synthetic Control Method (SCM)
For unique treatment states like California, SCM constructs a weighted combination of control states (a "Synthetic California" composed of **80.3% Illinois** and **19.7% North Carolina**) that perfectly matches California's pre-treatment growth trends and wage levels:
- Prevents confounding from macroeconomic shocks (such as the 2022–2023 tech winter) that affect tech hubs differently.
- Shows that actual California wages and the synthetic counterfactual track each other closely post-treatment, confirming **no statistically significant causal impact of pay transparency on average wages**.

---

## Causal Takeaways & HR Strategy Playbook

Our findings demonstrate how pay transparency acts as a catalyst in People Analytics, though the strategic focus must shift from budgeting concerns to operational efficiency:

- **No Aggregate Wage Inflation**: Controlling for state-specific seasonality (like performance bonuses and equity vesting cycles that spike in Q1 in tech hub states like California and Washington) and using SCM shows no statistically significant causal impact on average weekly wages. The positive effect suggested by simple TWFE (+1.44%) is spurious and vanishes under robust specifications.
- **Reframing the Pay Equity Audit**: While pay transparency laws do not cause a significant upward trend in aggregate wages, companies must still conduct proactive pay equity audits. The ROI of pay audits is risk mitigation (preventing race/gender wage disparities and legal exposure) and correcting indefensible pay gaps, rather than managing broad salary inflation.
- **Recruiting Funnel Efficiency (The True ROI)**: The primary strategic benefit of pay transparency lies in recruiting efficiency. Publishing salary bands aligns candidate expectations early in the hiring process, which reduces dropouts in the final stages of the funnel and increases the downstream Offer-Acceptance Rate (OAR).
- **Structured Compensation Bands**: Pay transparency reduces negotiation friction and salary variance. HR organizations must transition from discretionary negotiation to standardized, band-based compensation frameworks where skill progression and certifications map clearly to salary bands.
