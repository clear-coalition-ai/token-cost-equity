"""
Plot the FLORES-200 max/min token-count ratio as languages are added.

For each model, the token ratio is the token count of the most expensive language divided
by that of the cheapest, for equivalent content (i.e. translated text). 

N is the number of languages included, added from highest to lowest resource.

Input:   03_output_analysis/equity_flores200.csv    (columns: model, N, max_min_ratio)
Output:  03_output_analysis/figures/fig_ratio_flores200     (.pdf .svg .png .csv .tex)

Figure appearance follows this style guide: https://github.com/ms0017/clear_figure_style_guide
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import clear_style as cs
import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv


load_dotenv()
PROJECT_ROOT = os.getenv("PROJECT_ROOT")
if not PROJECT_ROOT:
    raise EnvironmentError("PROJECT_ROOT is not set. Check your .env file.")
PROJECT_ROOT = Path(PROJECT_ROOT)

DEFAULT_INPUT = PROJECT_ROOT / "03_output_analysis" / "equity_flores200.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "03_output_analysis" / "figures" / "fig_tokenizer_tax"  # no extension


# =============================================================================
# TEXT ON THE FIGURE: edit the headline and other wording here.
# =============================================================================
HEADLINE = (
    "Cost equity degrades differently across tokenizers"
)
SUBTITLE = (
    "Max/min token ratio as a function of number of languages included"
)
X_LABEL = "Number of languages included (highest to lowest resource)"
Y_LABEL = "Max/min token ratio"

# =============================================================================
# COLORS: all from the style guide (hex values shown for reference).
# =============================================================================
NEAR_BLACK = cs.INK           # #191919
BLUE = cs.CATEGORICAL[0]      # #257de0
AQUA = cs.CATEGORICAL[2]      # #00b894
YELLOW = cs.CATEGORICAL[3]    # #f2a600
LIGHT_GREY = cs.CONTEXT       # #C9CDD3
MEDIUM_GREY = cs.MUTED        # #6B7280
DARK_GREY = cs.INK2           # #4B5563


# =============================================================================
# MODELS: to add, remove or swap a model, edit these tables.
# =============================================================================
# Model id in the CSV -> label on the figure. These are the models plotted by default.
MODEL_NAMES = {
    "facebook/nllb-200-3.3B": "NLLB-200",
    "google/gemma-4-31B-it": "Gemma 4",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "mistralai/Mistral-Large-4-1T-A52B": "Mistral Large 4",
    "claude-fable-5-2": "Claude Fable 5.2",
    "meta-models/Muse-Spark-Open-816B-A42B": "Muse Spark Open",
    "deepseek-ai/DeepSeek-V4.1-Flash": "DeepSeek V4.1 Flash",
    "moonshotai/Kimi-K3.1-Pro": "Kimi K3.1 Pro",
    "Qwen/Qwen3.8-27B": "Qwen 3.8",
    "zai-org/GLM-5.3": "GLM 5.3",
    "gpt-6-astra": "GPT-6 Astra",
    "CohereLabs/command-a-plus-05-2026-bf16": "Command A+",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4": "Nemotron 3.5 Lightning",
    "tiiuae/Falcon3-7B-Instruct": "Falcon 3",
}

# The models drawn in color (the style guide allows four). All others are light grey.
HIGHLIGHT_COLORS = {
    "facebook/nllb-200-3.3B": NEAR_BLACK,
    "gemini-4-carbon": AQUA,                    # the guide's color for this model
    "mistralai/Mistral-Large-4-1T-A52B": BLUE,  # the guide uses blue for Claude Fable 5.2
    "gpt-6-astra": YELLOW,
}

# Left out of "--models all": token counts for some scripts are implausibly low,
# which gives ratios near 840x. leaderboard_by_language.py excludes them too.
BROKEN_TOKENIZER_MODELS = {
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
}

# Highest ratio that still earns each CLEAR grade; anything above D is an F.
# Keep these the same as in table_equity_metrics.py.
GRADE_LIMITS = {"A": 3, "B": 6, "C": 9, "D": 12}


# =============================================================================
# LAYOUT: adjust these if labels collide.
# =============================================================================
FIGURE_HEIGHT = 4.4   # inches (the width, 7.2 in, comes from the style guide)
DEFAULT_Y_MAX = 18
LABEL_ROOM = 70       # empty x-axis units right of the lines, where model labels go
LABEL_GAP = 0.65      # smallest vertical distance between two labels, in y-axis units


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot FLORES-200 max/min token ratios.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Ratio CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output path without extension.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_NAMES),
        help='Model ids to plot, or "all". Only models in MODEL_NAMES get a label.',
    )
    parser.add_argument("--ylim", type=float, default=DEFAULT_Y_MAX, help="Top of the y-axis.")
    return parser.parse_args()


def load_ratios(path: Path, models: list[str]) -> pd.DataFrame:
    """Read the ratio CSV and keep the requested models."""
    df = pd.read_csv(path)

    if [model.lower() for model in models] == ["all"]:
        return df[~df["model"].isin(BROKEN_TOKENIZER_MODELS)]

    missing = [model for model in models if model not in set(df["model"])]
    if missing:
        raise ValueError(f"Model(s) not found in {path.name}: {', '.join(missing)}")
    return df[df["model"].isin(models)]


def draw_grade_limits(ax: plt.Axes, x_max: int) -> None:
    """Dotted line at each grade boundary, with the grade named at the left edge."""
    for limit in GRADE_LIMITS.values():
        ax.hlines(limit, 0, x_max, color=DARK_GREY, lw=0.5, linestyles=(0, (1, 3)), zorder=0)

    band_bottoms = [0, *GRADE_LIMITS.values()]
    for grade, bottom in zip([*GRADE_LIMITS, "F"], band_bottoms):
        ax.text(2, bottom + 0.2, f"Grade {grade}", fontsize=5.8, color=MEDIUM_GREY, va="bottom")


def draw_line_labels(ax: plt.Axes, final_ratios: pd.Series, x_max: int, y_max: float) -> None:
    """Write each model's name and final ratio to the right of where its line ends."""
    labelled = final_ratios[final_ratios.index.isin(MODEL_NAMES)].sort_values()
    # cs.spread (from the style guide) nudges label heights apart so they do not overlap.
    label_heights = cs.spread(list(labelled), gap=LABEL_GAP, lo=0.3, hi=y_max - 0.3)

    for (model, ratio), label_y in zip(labelled.items(), label_heights):
        highlight = HIGHLIGHT_COLORS.get(model)  # None for grey models
        # Short leader line from the end of the data to the label.
        ax.plot([x_max, x_max + 8], [ratio, label_y], color=highlight or LIGHT_GREY, lw=0.6)
        ax.text(
            x_max + 9,
            label_y,
            f"{MODEL_NAMES[model]}  {ratio:g}×",
            color=highlight or MEDIUM_GREY,  # darker grey than the line, to stay readable
            fontsize=6,
            va="center",
        )


def draw_plot(df: pd.DataFrame, y_max: float) -> plt.Figure:
    x_max = int(df["N"].max())  # all languages included
    final_ratios = df[df["N"] == x_max].set_index("model")["max_min_ratio"]

    fig, ax = plt.subplots(figsize=(cs.DOUBLE, FIGURE_HEIGHT))
    draw_grade_limits(ax, x_max)

    # One step line per model; highlighted models are thicker and drawn on top.
    for model, rows in df.groupby("model", sort=False):
        rows = rows.sort_values("N")
        is_highlighted = model in HIGHLIGHT_COLORS
        ax.step(
            rows["N"],
            rows["max_min_ratio"],
            where="post",
            color=HIGHLIGHT_COLORS.get(model, LIGHT_GREY),
            lw=1.6 if is_highlighted else 0.9,
            zorder=3 if is_highlighted else 2,
        )

    draw_line_labels(ax, final_ratios, x_max, y_max)

    # Axes. The x-axis extends past the data to make room for the labels.
    ax.set_xlim(0, x_max + LABEL_ROOM)
    ax.set_ylim(0, y_max)
    ax.spines["bottom"].set_bounds(0, x_max)  # axis line stops where the data stops
    ax.set_xticks(range(0, x_max + 1, 25))
    ax.set_yticks(range(0, int(y_max) + 1, 3))
    ax.grid(False)  # the dotted grade lines replace the gridlines
    ax.set_xlabel(X_LABEL, x=x_max / 2 / (x_max + LABEL_ROOM))  # centered under the data
    ax.set_ylabel(Y_LABEL)
    
    # Headline and subtitle. The style guide requires this to come last.
    f_limit = GRADE_LIMITS["D"]
    headline = HEADLINE.format(
        n_failing=int((final_ratios > f_limit).sum()),
        n_models=len(final_ratios),
        f_limit=f_limit,
    )
    cs.frame(fig, headline, SUBTITLE)
    return fig


def main() -> None:
    args = parse_args()
    cs.apply()  # style-guide fonts, sizes and axes; must run before any plotting

    df = load_ratios(args.input, args.models)
    fig = draw_plot(df, args.ylim)

    # cs.save writes .pdf, .svg, .png and a .csv of the plotted numbers.
    written = cs.save(fig, args.output, data=df[["model", "N", "max_min_ratio"]])
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
