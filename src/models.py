import pymc as pm
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import arviz as az

def fit_twfe_model(df, outcome_col="avg_wkly_wage", state_seasonality=False, cov_type="cluster"):
    """
    Fits a frequentist Two-Way Fixed Effects (TWFE) model using Ordinary Least Squares (OLS)
    with entity (state) and time (quarter) fixed effects.
    Optionally controls for state-specific seasonality.
    """
    df_fit = df.copy()
    
    # Create log outcome for interpretation as percentage changes
    df_fit["log_outcome"] = np.log(df_fit[outcome_col])
    
    # Create a string categorical time variable for time fixed effects
    df_fit["time_fe"] = df_fit["year"].astype(str) + "-Q" + df_fit["qtr"].astype(str)
    
    formula = "log_outcome ~ treated + C(state_code) + C(time_fe)"
    if state_seasonality:
        formula += " + C(state_code):C(qtr)"
        
    # Run OLS with state and time fixed effects
    model = smf.ols(formula, data=df_fit)
    
    if cov_type == "cluster":
        results = model.fit(cov_type="cluster", cov_kwds={"groups": df_fit["state_code"]})
    elif cov_type in ["HC0", "HC1", "HC2", "HC3"]:
        results = model.fit(cov_type=cov_type)
    else:
        results = model.fit()
    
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
    
    # Create quarter index (0-3) for state-specific seasonality
    df_prep["qtr_idx"] = df_prep["qtr"].values - 1
    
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
    qtr_idx = df_prep["qtr_idx"].values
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
        
        # State-specific seasonality random effects (C(state_code):C(qtr))
        # Prior with sigma=0.05 to regularize seasonal deviations around the global average.
        eta = pm.Normal("eta", mu=0.0, sigma=0.05, shape=(num_states, 4))
        
        # Event study coefficients (causal effects relative to baseline)
        # Prior is Normal(0, 0.05), which is weakly informative and represents
        # an expectation that salary transparency effects are within +/- 10%
        beta = pm.Normal("beta", mu=0.0, sigma=0.05, shape=num_events)
        
        # Linear predictor
        mu = alpha[state_idx] + gamma[time_idx] + eta[state_idx, qtr_idx] + beta[event_idx] * has_effect
        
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


def fit_synthetic_control(df, treated_unit="CA", control_units=None, outcome_col="avg_wkly_wage", treatment_start_time=2023.0):
    """
    Fits the Synthetic Control Method (SCM) for a treated unit using a donor pool of control units.
    Normalizes outcomes by scaling each unit's time series by its pre-treatment mean.
    
    Parameters:
    -----------
    df : pd.DataFrame
        The panel dataset.
    treated_unit : str
        The state code of the treated unit (e.g. 'CA').
    control_units : list of str
        The donor pool of control states.
    outcome_col : str
        The column name of the outcome variable (e.g. 'avg_wkly_wage').
    treatment_start_time : float
        The time (year + (qtr-1)/4.0) when treatment starts.
        
    Returns:
    --------
    dict
        A dictionary containing the optimal weights, raw actual/synthetic series, normalized series, and MSE.
    """
    from scipy.optimize import minimize
    
    if control_units is None:
        control_units = ["FL", "GA", "IL", "NC", "OH", "TX"]
        
    df_fit = df.copy()
    df_fit["time"] = df_fit["year"] + (df_fit["qtr"] - 1) / 4.0
    
    # Pivot to get time series matrix (Index: time, Columns: state_code)
    df_pivot = df_fit.pivot(index="time", columns="state_code", values=outcome_col)
    
    # Define pre-treatment periods
    pre_treatment_times = df_pivot.index[df_pivot.index < treatment_start_time]
    
    # Normalize by pre-treatment means to match growth trends regardless of baseline levels
    pre_means = df_pivot.loc[pre_treatment_times].mean()
    df_norm = df_pivot / pre_means
    
    # Extract pre-treatment vectors
    y_treated_pre = df_norm.loc[pre_treatment_times, treated_unit].values
    y_controls_pre = df_norm.loc[pre_treatment_times, control_units].values
    
    # Objective function: minimize sum of squared pre-treatment differences
    def loss_func(w):
        return np.sum((y_treated_pre - np.dot(y_controls_pre, w)) ** 2)
        
    # SCM constraints: weights non-negative, sum to 1
    num_controls = len(control_units)
    initial_weights = np.ones(num_controls) / num_controls
    bounds = [(0.0, 1.0) for _ in range(num_controls)]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    
    # Run optimization
    res = minimize(loss_func, initial_weights, method="SLSQP", bounds=bounds, constraints=constraints)
    best_weights = res.x
    
    # Calculate synthetic outcome (normalized)
    y_controls_all_norm = df_norm[control_units].values
    synthetic_norm = np.dot(y_controls_all_norm, best_weights)
    
    # Re-scale to raw units using the treated unit's pre-treatment mean
    synthetic_raw = synthetic_norm * pre_means[treated_unit]
    
    # Create output series
    times = df_pivot.index
    actual_raw = df_pivot[treated_unit]
    
    return {
        "weights": pd.Series(best_weights, index=control_units),
        "actual_raw": actual_raw,
        "synthetic_raw": pd.Series(synthetic_raw, index=times),
        "actual_norm": df_norm[treated_unit],
        "synthetic_norm": pd.Series(synthetic_norm, index=times),
        "pre_treatment_times": pre_treatment_times,
        "post_treatment_times": df_pivot.index[df_pivot.index >= treatment_start_time],
        "treatment_start_time": treatment_start_time,
        "pre_treatment_mse": res.fun
    }

