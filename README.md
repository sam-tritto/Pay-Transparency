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
We cluster standard errors at the state level. We discuss how heterogeneous treatment effects combined with staggered rollout timing can bias $\beta$ due to "forbidden comparisons."

### 2. Bayesian Event Study (PyMC)
We build a hierarchical panel model in `PyMC` to estimate quarterly dynamic treatment effects $\beta_e$ relative to the event time $e = t - E_i$:
- Normalizes event time $e = -1$ as the reference period ($\beta_{-1} = 0$).
- Uses weakly informative priors to regularize estimates.
- Captures full posterior distributions, allowing us to compute exact credible intervals and probability statements.

---

## Causal Takeaways & HR Strategy Playbook

Our findings demonstrate how pay transparency acts as a catalyst in People Analytics:
- **Pay Equity Adjustments**: A minor positive jump in average weekly wages post-transparency indicates proactive internal compensation leveling (wage compression correction) to ensure equity.
- **Recruiting Efficiency**: Open wages align candidate expectations early, resulting in higher downstream offer-acceptance rates (OAR) and lower recruitment funnel dropouts.
- **Budgeting**: HR organizations in transparent states must shift from discretionary negotiating to standardized, band-based compensation frameworks.
