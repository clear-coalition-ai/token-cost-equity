"""
Plot FLORES-200 token counts per language for six models, one panel per model.

Each bar is one language, and bars are sorted by token count within each model.
Panels run from the smallest max/min ratio (best CLEAR grade) to the largest.

In each panel, labels name the languages whose token-count rank differs most from
their resource rank (cc_spk_rank, where 1 is the highest-resource language):
    left side:  few tokens despite being low-resource  (cheaper than expected)
    right side: many tokens despite being high-resource (costlier than expected)

Inputs:  02_output_model_experiments/flores200_token_counts_langinfo.csv  (token counts)
         03_output_analysis/table_equity_flores200.csv                    (ratio, grade)
Output:  03_output_analysis/figures/fig_token_counts_flores200  (.pdf .svg .png .csv .tex)

Figure appearance follows this style guide: https://github.com/ms0017/clear_figure_style_guide
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from string import ascii_lowercase

import clear_style as cs
import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from matplotlib.patches import Patch


load_dotenv()
PROJECT_ROOT = os.getenv("PROJECT_ROOT")
if not PROJECT_ROOT:
    raise EnvironmentError("PROJECT_ROOT is not set. Check your .env file.")
PROJECT_ROOT = Path(PROJECT_ROOT)

DEFAULT_INPUT = (
    PROJECT_ROOT / "02_output_model_experiments" / "flores200_token_counts_langinfo.csv"
)
DEFAULT_TABLE_INPUT = PROJECT_ROOT / "03_output_analysis" / "table_equity_flores200.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "03_output_analysis" / "figures" / "fig_token_counts"  # no extension


# =============================================================================
# TEXT ON THE FIGURE: edit the headline and other wording here.
# =============================================================================
HEADLINE = (
    "Languages with uncommon scripts are consistently tokenized least efficiently"
)
SUBTITLE = (
    "FLORES-200 languages sorted by token count (lowest to highest) within each model"
)
PANEL_TITLE = "{model}: grade {grade}, {ratio}× gap"
X_LABEL = "Languages sorted by token count"
Y_LABEL = "Tokens (in thousands)"

# =============================================================================
# COLORS: all from the style guide (hex values shown for reference).
# =============================================================================
BLUE = cs.CATEGORICAL[0]      # #257de0
ORANGE = cs.CATEGORICAL[1]    # #f47230
LIGHT_GREY = cs.CONTEXT       # #C9CDD3
MEDIUM_GREY = cs.MUTED        # #6B7280
DARK_GREY = cs.INK2           # #4B5563


# =============================================================================
# MODELS AND SCRIPT GROUPS
# =============================================================================
# Model id in the CSV -> panel name. One panel each; order is set by the data.
MODEL_NAMES = {
    "facebook/nllb-200-3.3B": "NLLB-200",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "mistralai/Mistral-Large-4-1T-A52B": "Mistral Large 4",
    "claude-fable-5-2": "Claude Fable 5.2",
    "gpt-6-astra": "GPT-6 Astra",
    "tiiuae/Falcon3-7B-Instruct": "Falcon 3",
}
RATIO_COLUMN = "max_min_ratio_203"  # column of the equity table used for the gap

# Script group -> (bar color, label color, legend text).
# Latin labels use a darker grey than the bars so that the text stays readable.
SCRIPT_GROUPS = {
    "latin": (LIGHT_GREY, MEDIUM_GREY, "Latin script"),
    "common": (BLUE, BLUE, "Common scripts (Arabic, Cyrillic, Devanagari)"),
    "rare": (ORANGE, ORANGE, "Uncommon scripts (fewer than five languages each)"),
}
COMMON_SCRIPTS = {"Arab", "Cyrl", "Deva"}
RARE_SCRIPT_BELOW = 5  # a script is "uncommon" if fewer languages than this use it

# Used to tell apart two entries with the same language name, e.g. "Banjar (Arabic)".
SCRIPT_NAMES = {
    "Latn": "Latin",
    "Arab": "Arabic",
    "Deva": "Devanagari",
    "Tfng": "Tifinagh",
    "Hans": "Simplified",
    "Hant": "Traditional",
}


# =============================================================================
# LABELS AND LAYOUT: adjust these if labels collide.
# =============================================================================
LABELS_PER_SIDE = 3
NEVER_LABEL = {"arb_Latn"}  # Standard Arabic in Latin script (as in the earlier version)
FIGURE_HEIGHT = 6.0         # inches (the width, 7.2 in, comes from the style guide)
MIN_Y_MAX = 500             # top of the y-axis, in thousands of tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot FLORES-200 token counts by model.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Token count CSV.")
    parser.add_argument(
        "--table-input",
        type=Path,
        default=DEFAULT_TABLE_INPUT,
        help="Equity table CSV with each model's ratio and grade.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output path without extension.",
    )
    parser.add_argument(
        "--label-rank-deltas",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Name the languages furthest from their resource rank (default: on).",
    )
    return parser.parse_args()


def script_group(script: str, languages_per_script: pd.Series) -> str:
    if script == "Latn":
        return "latin"
    if script in COMMON_SCRIPTS:
        return "common"
    if languages_per_script[script] < RARE_SCRIPT_BELOW:
        return "rare"
    # Stop rather than mis-color a script that fits none of the three groups.
    raise ValueError(f"Script {script} is neither Latin, common nor rare.")


def language_labels(rows: pd.DataFrame) -> pd.Series:
    """Language names, made unique where one name covers two entries."""
    script = rows["script"].map(SCRIPT_NAMES).fillna(rows["script"])
    repeated = rows["name"].duplicated(keep=False)
    labels = rows["name"].where(~repeated, rows["name"] + " (" + script + ")")

    # Both "Twi" entries are Latin script, so fall back to the language code.
    still_repeated = labels.duplicated(keep=False)
    return labels.where(~still_repeated, rows["name"] + " (" + rows["iso_script"] + ")")


def model_rows(counts: pd.DataFrame, model: str) -> pd.DataFrame:
    """One model's languages, sorted from fewest to most tokens, ready to plot."""
    rows = counts[counts["model"] == model]
    if rows.empty:
        raise ValueError(f"No token counts found for {model}.")

    rows = rows.sort_values(["token_count", "cc_spk_rank"], ignore_index=True)
    rows["position"] = rows.index  # x position of the bar, starting at 0
    rows["rank_delta"] = (rows.index + 1) - rows["cc_spk_rank"]
    rows["thousands"] = rows["token_count"] / 1000
    languages_per_script = rows["script"].value_counts()
    rows["script_group"] = [script_group(s, languages_per_script) for s in rows["script"]]
    rows["label"] = language_labels(rows)
    return rows


def languages_to_label(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The languages furthest below (cheaper) and above (costlier) their resource rank."""
    candidates = rows[~rows["iso_script"].isin(NEVER_LABEL)]
    cheaper = candidates.nsmallest(LABELS_PER_SIDE, "rank_delta")
    costlier = candidates.nlargest(LABELS_PER_SIDE, "rank_delta")
    return cheaper, costlier


def draw_labels(ax: plt.Axes, picks: pd.DataFrame, side: str, y_max: float) -> None:
    """Name some bars, using a leader line that goes up from the bar and then sideways.

    side="cheaper" puts names to the right of their bars, "costlier" to the left.
    The outermost bar gets the highest name, so leader lines never cross.
    """
    direction = 1 if side == "cheaper" else -1
    picks = picks.sort_values("position", ascending=(side == "cheaper"))  # outermost first

    # Evenly spaced heights, all clear of the labelled bars.
    lowest = max(0.36 * y_max, picks["thousands"].max() + 0.08 * y_max)
    step = min(0.22 * y_max, (0.92 * y_max - lowest) / max(len(picks) - 1, 1))

    for i, row in enumerate(picks.itertuples()):
        height = lowest + step * (len(picks) - 1 - i)
        color = SCRIPT_GROUPS[row.script_group][1]
        text_x = row.position + 4 * direction
        ax.plot(
            [row.position, row.position, text_x - direction],
            [row.thousands, height, height],
            color=color,
            lw=0.6,
        )
        ax.scatter(row.position, row.thousands, s=7, facecolor="white", edgecolor=color,
                   lw=0.7, zorder=3)
        ax.text(text_x, height, row.label, color=color, fontsize=5.8, va="center",
                ha="left" if direction == 1 else "right")


def draw_plot(
    panels: dict[str, pd.DataFrame],
    table: pd.DataFrame,
    label_rank_deltas: bool,
) -> plt.Figure:
    """Draw one panel per model, in the order of `panels`."""
    n_languages = len(next(iter(panels.values())))
    y_max = max(MIN_Y_MAX, 1.08 * max(rows["thousands"].max() for rows in panels.values()))

    fig, axes = plt.subplots(len(panels), 1, figsize=(cs.DOUBLE, FIGURE_HEIGHT),
                             sharex=True, sharey=True)
    # Side margins keep the saved width close to that of the other report figures.
    fig.subplots_adjust(left=0.12, right=0.92, top=0.97, bottom=0.1, hspace=0.45)

    for letter, ax, (model, rows) in zip(ascii_lowercase, axes, panels.items()):
        bar_colors = [SCRIPT_GROUPS[group][0] for group in rows["script_group"]]
        ax.bar(rows["position"], rows["thousands"], color=bar_colors, width=1.0, linewidth=0)

        if label_rank_deltas:
            cheaper, costlier = languages_to_label(rows)
            draw_labels(ax, cheaper, "cheaper", y_max)
            draw_labels(ax, costlier, "costlier", y_max)

        title = PANEL_TITLE.format(
            letter=letter,
            model=MODEL_NAMES[model],
            grade=table.loc[model, "grade"],
            ratio=f"{table.loc[model, RATIO_COLUMN]:g}",
        )
        ax.set_title(title, pad=3)
        ax.set_xlim(-0.5, n_languages - 0.5)
        ax.set_ylim(0, y_max)
        ax.set_xticks([])
        ax.set_yticks([0, 200, 400])
        ax.grid(axis="x", visible=False)  # gridlines along the value axis only

    # Shared axis labels, and the legend under the bottom panel.
    axes[-1].set_xlabel(X_LABEL.format(n_languages=n_languages))
    fig.supylabel(Y_LABEL, x=0.06, fontsize=7, color=DARK_GREY)
    legend_boxes = [Patch(color=bar_color) for bar_color, _, _ in SCRIPT_GROUPS.values()]
    legend_text = [text for _, _, text in SCRIPT_GROUPS.values()]
    axes[-1].legend(legend_boxes, legend_text, loc="upper center",
                    bbox_to_anchor=(0.5, -0.32), ncol=3, handlelength=1.2)

    # Headline and subtitle. The style guide requires this to come last.
    ratios = table.loc[list(panels), RATIO_COLUMN]
    number_words = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
    headline = HEADLINE.format(
        low=f"{ratios.min():g}",
        high=f"{ratios.max():g}",
        n_models=number_words.get(len(panels), len(panels)),
    )
    cs.frame(fig, headline, SUBTITLE.format(n_languages=n_languages))
    return fig


def plotted_numbers(panels: dict[str, pd.DataFrame], label_rank_deltas: bool) -> pd.DataFrame:
    """The numbers behind the figure, saved next to it as a CSV."""
    frames = []
    for rows in panels.values():
        labelled = []
        if label_rank_deltas:
            labelled = pd.concat(languages_to_label(rows))["iso_script"]
        frames.append(rows.assign(labelled=rows["iso_script"].isin(labelled)))

    columns = ["model", "iso_script", "name", "script", "script_group",
               "token_count", "cc_spk_rank", "rank_delta", "labelled"]
    return pd.concat(frames, ignore_index=True)[columns]


def main() -> None:
    args = parse_args()
    cs.apply()  # style-guide fonts, sizes and axes; must run before any plotting

    counts = pd.read_csv(args.input)
    table = pd.read_csv(args.table_input).set_index("model")
    missing = [model for model in MODEL_NAMES if model not in table.index]
    if missing:
        raise ValueError(f"Model(s) not found in {args.table_input.name}: {', '.join(missing)}")

    # Panel order: smallest gap (best grade) first.
    models = sorted(MODEL_NAMES, key=lambda model: table.loc[model, RATIO_COLUMN])
    panels = {model: model_rows(counts, model) for model in models}

    fig = draw_plot(panels, table, args.label_rank_deltas)

    # cs.save writes .pdf, .svg, .png and a .csv of the plotted numbers.
    written = cs.save(fig, args.output, data=plotted_numbers(panels, args.label_rank_deltas))
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
