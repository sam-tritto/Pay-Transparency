import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Set visual style to a clean, premium modern look
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "font.family": "sans-serif"
})

TREATMENT_DATES = {
    "CO": "2021-Q1",
    "NY": "2022-Q4",
    "CA": "2023-Q1",
    "WA": "2023-Q1"
}


def plot_raw_trends(df, outcome_col="avg_wkly_wage", title="Average Weekly Wage Trends"):
    """
    Plots the raw outcome variable over time for each state.
    Highlights treated states with distinct colors and treatment start lines,
    while plotting donor states in light gray as reference.
    """
    fig, ax = plt.subplots(figsize=(12, 6.5))
    
    # Create a unique time variable for plotting (e.g., Year + Qtr/4)
    df = df.copy()
    df["time"] = df["year"] + (df["qtr"] - 1) / 4.0
    
    treated_codes = list(TREATMENT_DATES.keys())
    
    # Plot control states in light gray
    control_df = df[~df["state_code"].isin(treated_codes)]
    for state in control_df["state_code"].unique():
        state_data = control_df[control_df["state_code"] == state].sort_values("time")
        ax.plot(state_data["time"], state_data[outcome_col], color="#ccd1d9", alpha=0.6, linewidth=1.5, label="Control (Donor Pool)" if state == control_df["state_code"].unique()[0] else "")
        
    # Colors for treated states
    colors = {
        "CO": "#4a86e8",  # Royal Blue
        "NY": "#d94183",  # Vibrant Rose
        "CA": "#10b981",  # Emerald Green
        "WA": "#f59e0b"   # Warm Amber
    }
    
    # Plot treated states
    for state in treated_codes:
        state_data = df[df["state_code"] == state].sort_values("time")
        ax.plot(state_data["time"], state_data[outcome_col], color=colors[state], linewidth=3, label=f"{state} (Treated {TREATMENT_DATES[state]})")
        
        # Add a vertical line for treatment start
        t_start_y, t_start_q = TREATMENT_DATES[state].split("-Q")
        t_time = int(t_start_y) + (int(t_start_q) - 1) / 4.0
        ax.axvline(x=t_time, color=colors[state], linestyle="--", alpha=0.7, linewidth=1.5)
        ax.text(t_time + 0.05, ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.05, f"{state} Law", color=colors[state], rotation=90, fontsize=9, fontweight="bold")

    ax.set_title(title, pad=15, fontweight="semibold")
    ax.set_xlabel("Year / Quarter", labelpad=10)
    ax.set_ylabel(outcome_col.replace("_", " ").title(), labelpad=10)
    
    # Format X-axis ticks to show actual Years
    ticks = np.arange(df["year"].min(), df["year"].max() + 1.5, 0.5)
    tick_labels = [f"{int(t)}" if t.is_integer() else f"{int(t)} Q3" for t in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e6e9ed", framealpha=0.9)
    plt.tight_layout()
    return fig


def plot_event_study(beta_estimates, title="Dynamic Causal Impact (Bayesian Event Study)"):
    """
    Plots dynamic treatment effects from a Bayesian Event Study.
    
    Parameters:
    -----------
    beta_estimates : pd.DataFrame
        DataFrame with columns: 'event_time', 'mean', 'hdi_3%', 'hdi_97%', 'hdi_25%', 'hdi_75%'
    """
    # Sort by event time
    beta_estimates = beta_estimates.sort_values("event_time")
    
    fig, ax = plt.subplots(figsize=(10, 5.5))
    
    # Plot horizontal line at y=0 (no effect)
    ax.axhline(0, color="#656d78", linestyle="--", linewidth=1.2)
    
    # Plot vertical line at event_time = -1 (reference period)
    # Traditionally, event_time = -1 is the reference period and is normalized to 0.
    ax.axvline(-1, color="#e6e9ed", linestyle="-", linewidth=2, zorder=0)
    ax.text(-0.8, ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.85, "Legislation Effective", color="#434a54", fontsize=9, style="italic")
    
    # Plot 94% HDI (outer range)
    ax.fill_between(
        beta_estimates["event_time"],
        beta_estimates["hdi_3%"],
        beta_estimates["hdi_97%"],
        color="#3b82f6",
        alpha=0.15,
        label="94% Credible Interval (HDI)"
    )
    
    # Plot 50% HDI (inner range)
    ax.fill_between(
        beta_estimates["event_time"],
        beta_estimates["hdi_25%"],
        beta_estimates["hdi_75%"],
        color="#3b82f6",
        alpha=0.35,
        label="50% Credible Interval (HDI)"
    )
    
    # Plot posterior means
    ax.plot(
        beta_estimates["event_time"],
        beta_estimates["mean"],
        color="#1d4ed8",
        marker="o",
        linewidth=2.5,
        markersize=6,
        label="Posterior Mean Effect"
    )
    
    # Visual adjustments
    ax.set_title(title, pad=15, fontweight="semibold")
    ax.set_xlabel("Quarters Relative to Pay Transparency Legislation ($t - E_i$)", labelpad=10)
    ax.set_ylabel("Causal Effect (Relative to baseline)", labelpad=10)
    
    # Set x ticks to be integers
    ax.set_xticks(beta_estimates["event_time"].unique())
    
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e6e9ed")
    plt.tight_layout()
    return fig
