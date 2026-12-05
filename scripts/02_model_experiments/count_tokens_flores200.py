
# %% Setup
# Python standard library
import os

# Third-party libraries
import anthropic
from dotenv import load_dotenv
import google.genai
import openai
import pandas as pd
import requests
from transformers import AutoTokenizer


# %% Project folder
load_dotenv()
PROJECT_ROOT = os.getenv("PROJECT_ROOT")
if not PROJECT_ROOT:
    raise EnvironmentError("PROJECT_ROOT is not set. Check your .env file.")
os.chdir(PROJECT_ROOT)


# %% Lists of tokenizers to use
hf_models = pd.read_table("01_data_processed/hf_models_by_tokenizer.tsv")
hf_model_list = hf_models["model_repo_id"].tolist()

hf_remote_code_list = ["moonshotai/Kimi-K3", "moonshotai/Kimi-K3.1-Pro"]
    # requires `trust_remote_code = True` to run

closed_models = pd.read_csv("00_data_raw/model_lists/closed_models.csv")

anthropic_model_list = closed_models.loc[closed_models["organization"] == "anthropic", "model_name"].to_list()
google_model_list =    closed_models.loc[closed_models["organization"] == "google",    "model_name"].to_list()
meta_model_list =      closed_models.loc[closed_models["organization"] == "meta",      "model_name"].to_list()
openai_model_list =    closed_models.loc[closed_models["organization"] == "openai",    "model_name"].to_list()
xai_model_list =       closed_models.loc[closed_models["organization"] == "xai",       "model_name"].to_list()


# %% Read FLORES-200 dev data
flores200_dev = pd.read_table("01_data_processed/flores200_dev.tsv")


# %% Check for existing token counts file - avoids full rerun when adding new models
if os.path.exists("02_output_model_experiments/flores200_token_counts.csv"):
    old_results_df = pd.read_csv("02_output_model_experiments/flores200_token_counts.csv")
    model_list = old_results_df["model"].unique().tolist()
        # get models for which token counts have already been collected

    models_to_drop = list(set(model_list) - set(hf_model_list + openai_model_list + anthropic_model_list + google_model_list))
        # find eliminated models
    if len(models_to_drop) > 0:
        old_results_df = old_results_df.loc[old_results_df["model"].isin(models_to_drop) == False,]
            # drop eliminated models from data

    hf_model_list = list(set(hf_model_list) - set(model_list))
    anthropic_model_list = list(set(anthropic_model_list) - set(model_list))
    google_model_list = list(set(google_model_list) - set(model_list))
    meta_model_list = list(set(meta_model_list) - set(model_list))
    openai_model_list = list(set(openai_model_list) - set(model_list))
    xai_model_list = list(set(xai_model_list) - set(model_list))
        # keep newly added models
else:
    old_results_df = pd.DataFrame()


# %% Loop through each model and get token counts
results = []

# Hugging Face open-source models
for model in hf_model_list:
    print(f"Working on model: {model}")
    if model in hf_remote_code_list:
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code = True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model)

    for row_index, row_data in flores200_dev.iterrows():
        file = row_data["file"]
        text = row_data["text"]
                
        # Tokenize data
        tokens = tokenizer.encode(text)
        token_count = len(tokens)
        
        # Append results for this iteration in results list
        result_i = {"model": model, "file": file, "token_count": token_count}
        results.append(result_i)

# Anthropic closed-source models
client = anthropic.Anthropic()
for model in anthropic_model_list:
    print(f"Working on model: {model}") 

    for row_index, row_data in flores200_dev.iterrows():
        file = row_data["file"]
        text = row_data["text"]
                
        # Tokenize data
        response = client.messages.count_tokens(model = model, messages = [{"role": "user", "content": text}])
        token_count = response.input_tokens
        
        # Append results for this iteration in results list
        result_i = {"model": model, "file": file, "token_count": token_count}
        results.append(result_i)

# Google closed-source models
client = google.genai.Client()
for model in google_model_list:
    print(f"Working on model: {model}") 

    for row_index, row_data in flores200_dev.iterrows():
        file = row_data["file"]
        text = row_data["text"]
                
        # Tokenize data
        response = client.models.count_tokens(model = model, contents = text)
        token_count = response.total_tokens
        
        # Append results for this iteration in results list
        result_i = {"model": model, "file": file, "token_count": token_count}
        results.append(result_i)

# Meta closed-source models
for model in meta_model_list:
    print(f"Working on model: {model}")

    for row_index, row_data in flores200_dev.iterrows():
        file = row_data["file"]
        text = row_data["text"]
            
        # Tokenize data
        response = requests.post("https://api.meta.ai/v1/responses/input_tokens",
                                 headers = {"Authorization": f"Bearer {os.environ["META_API_KEY"]}"},
                                 json = {"model": model, "input": text},
                                 )
        token_count = response.json()["input_tokens"]

        # Append results for this iteration in results list
        result_i = {"model": model, "file": file, "token_count": token_count}
        results.append(result_i)

# OpenAI closed-source models
client = openai.OpenAI()
for model in openai_model_list:
    print(f"Working on model: {model}") 

    for row_index, row_data in flores200_dev.iterrows():
        file = row_data["file"]
        text = row_data["text"]
                
        # Tokenize data
        response = client.responses.input_tokens.count(model = model, input = text)
        token_count = response.input_tokens
        
        # Append results for this iteration in results list
        result_i = {"model": model, "file": file, "token_count": token_count}
        results.append(result_i)

# xAI closed-source models
for model in xai_model_list:
    print(f"Working on model: {model}")

    for row_index, row_data in flores200_dev.iterrows():
        file = row_data["file"]
        text = row_data["text"]
            
        # Tokenize data
        response = requests.post("https://api.x.ai/v1/tokenize-text",
                                 headers = {"Authorization": f"Bearer {os.environ["XAI_API_KEY"]}"},
                                 json = {"model": model, "text": text},
                                 )
        token_count = len(response.json()["token_ids"])

        # Append results for this iteration in results list
        result_i = {"model": model, "file": file, "token_count": token_count}
        results.append(result_i)
    
# Create results DataFrame
new_results_df = pd.DataFrame(data = results)
flores200_token_counts = pd.concat(objs = [old_results_df, new_results_df], ignore_index = True)


# %% Write results to CSV file
flores200_token_counts.to_csv("02_output_model_experiments/flores200_token_counts.csv", index = False)


# %% Add language info
flores200_langinfo = pd.read_table("01_data_processed/flores200_langinfo.tsv", keep_default_na = False, na_values = [""])

flores200_token_counts_langinfo = pd.merge(left = flores200_token_counts, right = flores200_langinfo, how = "outer", on = "file", indicator = True)

assert all(flores200_token_counts_langinfo["_merge"] == "both")
    # confirming merge resulted in full match
flores200_token_counts_langinfo = flores200_token_counts_langinfo.drop(columns = "_merge")

assert flores200_token_counts_langinfo["speakers"].isna().sum() == 0
    # no more missing values in "speakers" column


# %% Write results to CSV file
assert all(flores200_token_counts_langinfo.dtypes.astype(str).isin(["str", "int64", "float64"]))
    # confirming all columns are either of type str, int64, or float64
for c in flores200_token_counts_langinfo.columns:
    if flores200_token_counts_langinfo[c].dtype == "str":
        assert flores200_token_counts_langinfo[c].str.contains(r",").sum() == 0
    # confirming there are no commas in string columns - safe to save as CSV

flores200_token_counts_langinfo.to_csv("02_output_model_experiments/flores200_token_counts_langinfo.csv", index = False)

