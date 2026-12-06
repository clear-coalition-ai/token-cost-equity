
# %% Setup
# Python standard library
import os

# Third-party libraries
from dotenv import load_dotenv
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# %% Project folder
load_dotenv()
PROJECT_ROOT = os.getenv("PROJECT_ROOT")
if not PROJECT_ROOT:
    raise EnvironmentError("PROJECT_ROOT is not set. Check your .env file.")
os.chdir(PROJECT_ROOT)


# %% Clean results DataFrame for plotting and analysis
ratio_df = pd.read_csv("03_output_analysis/equity_flores200.csv")

model_list = ratio_df["model"].unique().tolist()
    # get list of models


# %% Finding where ratio jumps as number of languages increases
ratio_jump_results = []
for model in model_list:   
    calc_df = ratio_df.loc[ratio_df["model"] == model,]
    calc_df = calc_df.sort_values(by = "N", ascending = True, ignore_index = True)
    
    ratio_vector = calc_df["max_min_ratio"]
    
    ratio_jumps = ratio_vector.diff()   
    ratio_jump_max = ratio_jumps.max().round(1)
    ratio_jump_max_rank = ratio_jumps.idxmax() + 2
        # use to find language where bigger jump in ratio curve occurs
        # Ratio_Diff_0 = Missing value
        # Ratio_Diff_1 = | Ratio_3 - Ratio_2 |
        # ...
        # Ratio_Diff_19 = | Ratio_21 - Ratio_20 |
        # ...
        # Ratio_Diff_198 = | Ratio_200 - Ratio_199 |

    ratio_jump_result_i = {"model": model, 
                           "ratio_jump_max": ratio_jump_max, 
                           "ratio_jump_max_rank": ratio_jump_max_rank,
                           }
    ratio_jump_results.append(ratio_jump_result_i)

ratio_jump_df = pd.DataFrame(data = ratio_jump_results)


# %% Add language info to ratio jumps
flores200_langinfo = pd.read_table("01_data_processed/flores200_langinfo.tsv", keep_default_na = False, na_values = [""])
flores200_langinfo = flores200_langinfo[["cc_spk_rank", "name", "iso_script"]]
flores200_langinfo = flores200_langinfo.rename(columns = {"iso_script": "ratio_jump_max_iso_script",
                                                          "name": "ratio_jump_max_name",
                                                          "cc_spk_rank": "ratio_jump_max_rank",
                                                          })
assert flores200_langinfo["ratio_jump_max_rank"].is_unique

ratio_jump_df = pd.merge(left = ratio_jump_df, right = flores200_langinfo, how = "left", on = "ratio_jump_max_rank")
ratio_jump_df = ratio_jump_df[["model", "ratio_jump_max", "ratio_jump_max_iso_script", "ratio_jump_max_name", "ratio_jump_max_rank"]]


# %% Count language-script pairs where token ratio <= 2
count_df = pd.read_csv("02_output_model_experiments/flores200_token_counts_langinfo.csv")

N_langs = len(count_df["iso_script"].unique().tolist())
    # count all language-script pairs

# For each language-script pair, compute token ratio
model_min = count_df.groupby("model").agg(token_count_min = ("token_count", "min"))
model_min = model_min.reset_index(drop = False)
count_df = pd.merge(left = count_df, right = model_min, how = "outer", on = "model", indicator = True)
    # merge to add token_count_min
assert all( count_df["_merge"] == "both" )
count_df = count_df.drop(columns = "_merge")
count_df["token_ratio"] = count_df["token_count"] / count_df["token_count_min"]

# Calculate counts and percentages
sub2 = count_df.loc[count_df["token_ratio"] < 2]    
sub2 = sub2.groupby("model").agg(count_sub2 = ("iso_script", "count"))
sub2 = sub2.reset_index(drop = False)
sub2["pct_sub2"] = 100 * (sub2["count_sub2"] / N_langs)
sub2 = sub2.sort_values(by = "pct_sub2", ascending = False, ignore_index = True)
sub2["pct_sub2"] = sub2["pct_sub2"].round(0)


# %% Find highest resource language outside grade A
first_lang_B = ratio_df.loc[ratio_df["max_min_ratio"] <= 3,]
first_lang_B = first_lang_B.groupby("model").agg(last_lang_A_rank = ("N", "max"))
first_lang_B = first_lang_B.reset_index(drop = False)

first_lang_B["first_lang_B_rank"] = first_lang_B["last_lang_A_rank"] + 1
first_lang_B.loc[first_lang_B["first_lang_B_rank"] > N_langs, "first_lang_B_rank"] = pd.NA

flores200_langinfo = pd.read_table("01_data_processed/flores200_langinfo.tsv", keep_default_na = False, na_values = [""])
flores200_langinfo = flores200_langinfo[["cc_spk_rank", "name", "iso_script"]]
flores200_langinfo = flores200_langinfo.rename(columns = {"iso_script": "first_lang_B_iso_script",
                                                          "name": "first_lang_B_name",
                                                          "cc_spk_rank": "first_lang_B_rank"})
assert flores200_langinfo["first_lang_B_rank"].is_unique

first_lang_B = pd.merge(left = first_lang_B, right = flores200_langinfo, how = "left", on = "first_lang_B_rank", indicator = True)
assert all( first_lang_B["_merge"].isin(["both", "left_only"]) )
first_lang_B = first_lang_B.drop(columns = "_merge")
    # merge to add iso_script and name

first_lang_B = first_lang_B[["model", "first_lang_B_iso_script", "first_lang_B_name", "first_lang_B_rank" ]]


# %% Combine DataFrames
assert ratio_jump_df["model"].is_unique
assert first_lang_B["model"].is_unique
assert sub2["model"].is_unique

table = pd.merge(left = ratio_jump_df, right = first_lang_B, how = "outer", on = "model", indicator = True)
assert all( table["_merge"].isin(["left_only", "both"]))
    # left_only from models that are never in grade A
table = table.drop(columns = "_merge")

table = pd.merge(left = table, right = sub2, how = "outer", on = "model", indicator = True)
assert all( table["_merge"] == "both" )
table = table.drop(columns = "_merge")

table = table.sort_values(by = "ratio_jump_max", ascending = True, ignore_index = True)

table.to_csv('03_output_analysis/table_diagnostic.tsv', sep = "\t", index = False)

