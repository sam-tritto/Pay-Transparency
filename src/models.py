import pymc as pm
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import arviz as az

def fit_twfe_model(df, outcome_col="avg_wkly_wage"):
    """
    Fits a frequentist Two-Way Fixed Effects (TWFE) model using Ordinary Least Squares (OLS)
    with entity (state) and time (quarter) fixed effects.
    Clusters standard errors at the state level.
    """
    df_fit = df.copy()
    
    # Create log outcome for interpretation as percentage changes
    df_fit["log_outcome"] = np.log(df_fit[outcome_col])
    
    # Create a string categorical time variable for time fixed effects
    df_fit["time_fe"] = df_fit["year"].astype(str) + "-Q" + df_fit["qtr"].astype(str)
    
    # Run OLS with state and time fixed effects
    # Clustered standard errors at the state level are critical in panel data
    model = smf.ols("log_outcome ~ treated + C(state_code) + C(time_fe)", data=df_fit)
    results = model.fit(cov_type="cluster", cov_kwds={"groups": df_fit["state_code"]})
    
    return results


def prepare_bayesian_data(df):
    """
    Preprocesses the panel data for PyMC Bayesian Event Study.
    Maps event times to discrete indices and creates indicator masks.
    """
    df_prep = df.copy()
    df_prep["log_wage"] = np.log(df_prep["avg_wkly_wage"])
    
    # Create categorical state and time codes
    df_prep["state_cat"] = df_prep["state_code"].astype("category")
    df_prep["state_idx"] = df_prep["state_cat"].cat.codes
    
    df_prep["time_str"] = df_prep["year"].astype(str) + "-Q" + df_prep["qtr"].astype(str)
    df_prep["time_cat"] = df_prep["time_str"].astype("category")
    df_prep["time_idx"] = df_prep["time_cat"].cat.codes
    
    # Map event time:
    # We want event time indices to map into a vector of parameters.
    # Bins: e <= -4, e=-3, e=-2, e=-1(ref), e=0, e=1, e=2, e=3, e=4, e=5, e>=6.
    # Let's map them to 0-9, and use a mask to exclude untreated states and e = -1.
    
    # Fill NaN event time with a dummy value (e.g. -99) that will be masked out
    df_prep["event_time_clean"] = df_prep["event_time"].fillna(-99)
    
    # Determine which observations actually contribute to event coefficients
    # (they are treated and NOT in the reference period e=-1)
    df_prep["has_effect"] = ((df_prep["event_time_clean"] != -99) & 
                             (df_prep["event_time_clean"] != -1)).astype(int)
    
    # Bin function
    def bin_event_time(e):
        if e == -99 or e == -1:
            return 0  # Dummy index, will be masked out
        elif e <= -4:
            return 0
        elif e == -3:
            return 1
        elif e == -2:
            return 2
        elif e == 0:
            return 3
        elif e == 1:
            return 4
        elif e == 2:
            return 5
        elif e == 3:
            return 6
        elif e == 4:
            return 7
        elif e == 5:
            return 8
        else:  # e >= 6
            return 9

    df_prep["event_idx"] = df_prep["event_time_clean"].apply(bin_event_time)
    
    return df_prep


def fit_bayesian_event_study(df_prep, draws=2000, tune=1000, random_seed=42):
    """
    Compiles and samples from the PyMC Bayesian Event Study model.
    """
    num_states = df_prep["state_idx"].nunique()
    num_times = df_prep["time_idx"].nunique()
    num_events = 10  # 10 event bins (excluding -1 reference)
    
    state_idx = df_prep["state_idx"].values
    time_idx = df_prep["time_idx"].values
    event_idx = df_prep["event_idx"].values
    has_effect = df_prep["has_effect"].values
    y_obs = df_prep["log_wage"].values
    
    mean_log_wage = np.mean(y_obs)
    
    with pm.Model() as model:
        # Standard deviation of observation noise
        sigma_y = pm.HalfNormal("sigma_y", sigma=0.05)
        
        # State (unit) random effects (prior centered around overall mean wage)
        alpha = pm.Normal("alpha", mu=mean_log_wage, sigma=0.5, shape=num_states)
        
        # Time (quarter) random effects (capturing seasonality and macro shocks)
        gamma = pm.Normal("gamma", mu=0.0, sigma=0.1, shape=num_times)
        
        # Event study coefficients (causal effects relative to baseline)
        # Prior is Normal(0, 0.05), which is weakly informative and represents
        # an expectation that salary transparency effects are within +/- 10%
        beta = pm.Normal("beta", mu=0.0, sigma=0.05, shape=num_events)
        
        # Linear predictor
        mu = alpha[state_idx] + gamma[time_idx] + beta[event_idx] * has_effect
        
        # Likelihood
        y_lik = pm.Normal("y_lik", mu=mu, sigma=sigma_y, observed=y_obs)
        
        # MCMC Sampling
        trace = pm.sample(
            draws=draws, 
            tune=tune, 
            random_seed=random_seed, 
            return_inferencedata=True, 
            target_accept=0.95
        )
        
    return trace


def extract_event_study_results(trace):
    """
    Extracts posterior estimates for the event study coefficients
    and formats them for plotting.
    """
    summary = az.summary(trace, var_names=["beta"], hdi_prob=0.94)
    
    # Event bin labels
    event_labels = [-4, -3, -2, 0, 1, 2, 3, 4, 5, 6]
    
    summary["event_time"] = event_labels
    
    # Add reference period (event_time = -1, which is exactly 0)
    ref_row = pd.DataFrame({
        "mean": [0.0],
        "sd": [0.0],
        "hdi_3%": [0.0],
        "hdi_97%": [0.0],
        "mcse_mean": [0.0],
        "mcse_sd": [0.0],
        "ess_bulk": [np.nan],
        "ess_tail": [np.nan],
        "r_hat": [np.nan],
        "event_time": [-1]
    }, index=["beta[ref]"])
    
    results = pd.concat([summary, ref_row]).sort_values("event_time").reset_index(drop=True)
    
    # Add 50% HDI for plotting inner credible intervals
    hdi_50 = az.summary(trace, var_names=["beta"], hdi_prob=0.50)
    hdi_50["event_time"] = event_labels
    hdi_50_ref = pd.DataFrame({"hdi_25%": [0.0], "hdi_75%": [0.0], "event_time": [-1]})
    hdi_50_clean = pd.concat([
        hdi_50[["hdi_25%", "hdi_75%", "event_time"]],
        hdi_50_ref
    ]).sort_values("event_time").reset_index(drop=True)
    
    results = results.merge(hdi_50_clean, on="event_time")
    
    return results
