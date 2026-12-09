
# %% Setup
# Python standard library
import os

# Third-party libraries
from dotenv import load_dotenv
import numpy as np
import pandas as pd

# From src
#from src.equity_metrics import gini


# %% Project folder
load_dotenv()
PROJECT_ROOT = os.getenv("PROJECT_ROOT")
if not PROJECT_ROOT:
    raise EnvironmentError("PROJECT_ROOT is not set. Check your .env file.")
os.chdir(PROJECT_ROOT)


# %% Define Gini coefficient function
def gini(x):
    """
    Compute the Gini coefficient of a dataset using the sorting shortcut.
 
    G = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n + 1) / n
 
    where x_i are sorted ascending and i in {1, 2, ... , n}
 
    Parameters
    ----------
    x : array-like
        Non-negative values (e.g., incomes, wealth). Must contain at
        least one positive value.
 
    Returns
    -------
    float
        Gini coefficient, ranging from 0 (perfect equality) to
        just under 1 (maximal inequality).
    """
    x = np.asarray(x, dtype=np.float64).flatten()
 
    if np.any(x < 0):
        raise ValueError("Gini coefficient requires non-negative values.")
    if x.sum() == 0:
        raise ValueError("Gini coefficient is undefined when all values are zero.")
 
    n = len(x)
    x_sorted = np.sort(x)
    ranks = np.arange(1, n + 1)
 
    return (2 * np.sum(ranks * x_sorted)) / (n * np.sum(x_sorted)) - (n + 1) / n


# %% Read token count DataFrame
count_df = pd.read_csv("02_output_model_experiments/flores200_token_counts_langinfo.csv")

N_langs = len(count_df["iso_script"].unique().tolist())
model_list = count_df["model"].unique().tolist()


# %% Calculate equity metrics
equity_results = []
for model in model_list:    
    calc_data = count_df.loc[count_df["model"] == model,]

    for N in np.arange(2, N_langs + 1, step = 1):
        token_count_vector = calc_data.loc[calc_data["cc_spk_rank"] <= N, "token_count"]

        # Max/min ratio
        max_min_ratio = token_count_vector.max() / token_count_vector.min()
        max_min_ratio = max_min_ratio.round(1)

        # Gini coefficient
        g = gini(token_count_vector)
        g = g.round(2)
  
        equity_result_i = {"model": model, "N": N, "max_min_ratio": max_min_ratio, "gini": g}
        equity_results.append(equity_result_i)

equity_df = pd.DataFrame(data = equity_results)


# %% Reshape to Wide Format for Results Table
assert N_langs == 203
out_N_list = [20, 30, 203]
headline_metric = "max_min_ratio_203"

equity_df_long = equity_df.loc[equity_df["N"].isin(out_N_list),]
equity_df_wide = equity_df_long.pivot(index = "model", columns = "N", values = ["max_min_ratio", "gini"])
equity_df_wide.columns = [f"{metric}_{N}" for metric, N in equity_df_wide.columns]
equity_df_wide = equity_df_wide.reset_index(drop = False)
equity_df_wide = equity_df_wide.sort_values(by = headline_metric, ascending = True, ignore_index = True)


# %% Assign grades
equity_df_wide["grade"] = ""
equity_df_wide.loc[equity_df_wide[headline_metric] <= 3.0, "grade"] = "A"
equity_df_wide.loc[(equity_df_wide[headline_metric] > 3.0) & (equity_df_wide[headline_metric] <= 6.0), "grade"] = "B"
equity_df_wide.loc[(equity_df_wide[headline_metric] > 6.0) & (equity_df_wide[headline_metric] <= 9.0), "grade"] = "C"
equity_df_wide.loc[(equity_df_wide[headline_metric] > 9.0) & (equity_df_wide[headline_metric] <= 12.0), "grade"] = "D"
equity_df_wide.loc[equity_df_wide[headline_metric] > 12.0, "grade"] = "F"


# %% Add vocab size
vocab_size = pd.read_table('02_output_model_experiments/vocab_size.tsv')
equity_df_wide = pd.merge(left = equity_df_wide, right = vocab_size, how = "left", on = "model", indicator = True)
#assert all( equity_df_wide["_merge"] == "both" )
#equity_df_wide = equity_df_wide.drop(columns = "_merge")


# %% Write to CSV Files
equity_df_wide = equity_df_wide[["model", "vocab_size", "max_min_ratio_20", "max_min_ratio_30", "max_min_ratio_203", "gini_203", "grade"]]

equity_df.to_csv("03_output_analysis/equity_flores200.csv", index = False)
equity_df_wide.to_csv("03_output_analysis/table_equity_flores200.csv", index = False)

