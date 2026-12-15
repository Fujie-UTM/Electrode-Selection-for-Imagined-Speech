# -*- coding: utf-8 -*-
"""Plot LOSO performance comparisons and group electrode importance.

Discover conditions from Step3 group summaries, compare Top-K with
Random-K for BAC and Cohen's Kappa, and use the configured class count
for the BAC chance level. The Kappa chance level is zero.

Create a montage and a separate rank colorbar from Step2 rankings.
Use Step3 FDR results without recalculating statistics.

Last modified: 2026-10-16.
"""

#%% 1. Set the working directory

from pathlib import Path

current_path = Path.cwd()
print("Current path:", current_path)


#%% 2. Import third-party modules
from config.IBCIC2020Track3_config import Config
from typing import Optional, Sequence, Any

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.collections import PathCollection
from matplotlib.ticker import MultipleLocator

#%% 3. Set shared variables

OUTPUT_DIR = Path("./results/ML_electrode_selection")
LOSO_DIR = OUTPUT_DIR / "loso_performance"
RANKING_DIR = OUTPUT_DIR / "ranking_consistency"

FIGURES_DIR = OUTPUT_DIR / "figures"
LOSO_FIGURES_DIR = FIGURES_DIR / "loso"
MONTAGE_FIGURES_DIR = FIGURES_DIR / "electrode_importance"

for directory in (
    LOSO_FIGURES_DIR,
    MONTAGE_FIGURES_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

# Use the configured class count for the BAC chance level.
CHANCE_LEVEL = 1.0 / len(Config.event_id)

# Use None to discover conditions from Step3 group summary CSV files.
# Alternatively, list the condition names explicitly:
CONDITION_NAMES = ["clean_0_2000_Gamma"]
# CONDITION_NAMES: Optional[list[str]] = None


# Full file name template for Step2 electrode rankings.
RANK_FTEMPLATE = "group_{condition_name}_classic_importance.csv"

# Full file name templates for Step3 condition results.
GROUP_SUMMARY_FTEMPLATE = "{condition_name}_loso_group_summary.csv"
RANDOM_GROUP_TEST_FTEMPLATE = (
    "{condition_name}_random_electrode_group_test.csv"
)

# Only display_rank determines the unique montage display order.
# Keep group_rank as the formal group statistic in the Step2 CSV.
RANK_COLUMN = "display_rank"
CHANNEL_COLUMN = "ch_names"

# Montage settings.
# Each color covers RANK_GROUP_SIZE ranks; the last group may be smaller.
# This does not change Step2 ranks or Step3 Top-K selection.
RANK_GROUP_SIZE = 8
MONTAGE_NAME = "standard_1020"
MONTAGE_PATH = Path("./utility/standard-10-5-cap385.elp")

# Whether to show figures in an interactive environment.
SHOW_FIGURES = True

# The same electrode selection and display order as the supplied reference
# script. Nz and Iz are intentionally omitted; PO9 and PO10 are retained.
CHANNEL_ROWS = [
    ["Fp1", "Fpz", "Fp2"],
    ["AF7", "AF3", "AF4", "AF8"],
    ["F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8"],
    [
        "FT9", "FT7", "FC5", "FC3", "FC1", "FCz",
        "FC2", "FC4", "FC6", "FT8", "FT10",
    ],
    ["T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8"],
    [
        "TP9", "TP7", "CP5", "CP3", "CP1", "CPz",
        "CP2", "CP4", "CP6", "TP8", "TP10",
    ],
    ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8"],
    ["PO9", "PO7", "PO3", "POz", "PO4", "PO8", "PO10", "PO5", "PO6"],
    ["O1", "Oz", "O2", "O9", "O10"],
]
CHANNELS = [channel for row in CHANNEL_ROWS for channel in row]


#%% 4. Set global plotting parameters

# Set global figure properties (sizes are intended to be in centimeters)
# https://matplotlib.org/stable/users/explain/customizing.html

plt.rcParams['figure.autolayout'] = True  # Use auto layout for LOSO.
plt.rcParams['figure.constrained_layout.use'] = False  # No constraint
plt.rcParams['font.family'] = 'Arial'  # Set global font to Arial
plt.rcParams['font.size'] = 6  # Global font size: 6
plt.rcParams["lines.linewidth"] = 1.2  # Global line width
plt.rcParams["lines.markersize"] = 3  # Global marker size
plt.rcParams['axes.labelsize'] = 6  # Font size for x/y axis labels
plt.rcParams['axes.titlesize'] = 0  # Font size for plot titles
plt.rcParams['xtick.labelsize'] = 6  # Font size for x-axis tick labels
plt.rcParams['ytick.labelsize'] = 6  # Font size for y-axis tick labels
plt.rcParams['xtick.direction'] = 'in'  # Point x-axis ticks inward
plt.rcParams['ytick.direction'] = 'in'  # Point y-axis ticks inward
plt.rcParams['figure.titlesize'] = 0  # Disable figure title

# Legend styling in rcParams
plt.rcParams['legend.title_fontsize'] = 0  # Disable legend title
plt.rcParams['legend.fontsize'] = 6  # Set legend font size
plt.rcParams['legend.markerscale'] = 0.8  # Scale legend marker size
plt.rcParams['legend.columnspacing'] = 0.5  # Spacing between legend columns
plt.rcParams['legend.borderaxespad'] = 0.5  # Padding between legend and axes
plt.rcParams['legend.borderpad'] = 0  # Padding inside the legend border
plt.rcParams['legend.framealpha'] = 0  # Transparent legend
plt.rcParams['legend.labelspacing'] = 0.1  # Space between entries
plt.rcParams['legend.handlelength'] = 1.5  # Length of legend handles
plt.rcParams['legend.loc'] = 'upper right'  # Legend location

plt.rcParams['legend.handletextpad'] = 0.5  # Marker-text gap
plt.rcParams['legend.frameon'] = True  # Show legend frame
plt.rcParams['legend.facecolor'] = 'lightgray'  # Legend background

# Figure resolution (DPI)
plt.rcParams['figure.dpi'] = 600  # Figure DPI
plt.rcParams['savefig.dpi'] = 600  # Saved figure DPI
plt.rcParams['savefig.format'] = 'tiff'  # Save format: TIFF
plt.rcParams['savefig.bbox'] = 'standard'  # Use standard bbox when saving




#%% 5. General helper functions

def cm_to_inch(value: float) -> float:
    """Convert a length from centimeters to inches.

    Args:
        value: Length in centimeters.

    Returns:
        The corresponding length in inches.
    """
    # One inch equals 2.54 centimeters.
    return value / 2.54


def _make_rank_intervals(
    max_rank: int,
    group_size: int,
) -> tuple[tuple[int, int], ...]:
    """Build contiguous color intervals through the maximum rank.

    Both interval endpoints are inclusive. The final interval may contain
    fewer than ``group_size`` ranks.

    Args:
        max_rank: Actual maximum rank; a positive non-boolean integer.
        group_size: Ranks per group; a positive non-boolean integer.

    Returns:
        Intervals in rank order as ``(first_rank, last_rank)`` pairs.

    Raises:
        ValueError: Either argument is not a positive non-boolean integer.
    """
    # Exclude bool, which is an int subclass, before checking the value.
    if (
            isinstance(max_rank, bool)
            or not isinstance(max_rank, int)
            or max_rank < 1
        ):

        raise ValueError("max_rank must be a positive integer.")

    # Apply the same validation to the group size.
    if (
            isinstance(group_size, bool)
            or not isinstance(group_size, int)
            or group_size < 1
        ):
        raise ValueError("group_size must be a positive integer.")

    # Start an interval at rank 1 and every group_size ranks thereafter.
    # Cap the final interval at the actual maximum rank.
    return tuple(
        (lower, min(lower + group_size - 1, max_rank))
        for lower in range(1, max_rank + 1, group_size)
    )


def _require_columns(
    dataframe: pd.DataFrame,
    required_columns: Sequence[str],
    *,
    table_name: str,
) -> None:
    """Check that a table contains every required column.

    Args:
        dataframe: Table to check.
        required_columns: Names of the required columns.
        table_name: Table name used in the error message.

    Raises:
        ValueError: At least one required column is missing.
    """
    # Subtract actual columns from required columns to find missing ones.
    missing = set(required_columns) - set(dataframe.columns)

    # Raise an error that identifies the table when columns are missing.
    if missing:
        # Sort column names to keep the error message deterministic.
        raise ValueError(
            f"{table_name} is missing columns: {sorted(missing)}"
        )


def discover_condition_names(loso_dir: str | Path) -> list[str]:
    """Discover condition names from Step3 group summary files.

    Args:
        loso_dir: Directory containing LOSO results.

    Returns:
        Condition names ordered by their result file names.

    Raises:
        FileNotFoundError: The directory or condition files are missing.
    """
    # Normalize the path and verify that the directory exists.
    loso_dir = Path(loso_dir)
    if not loso_dir.is_dir():
        raise FileNotFoundError(
            f"LOSO results directory is missing: {loso_dir}"
        )

    # Match all conditions and derive the fixed suffix from an empty name.
    file_pattern = GROUP_SUMMARY_FTEMPLATE.format(condition_name="*")
    suffix = GROUP_SUMMARY_FTEMPLATE.format(condition_name="")

    # Extract condition names in file-name order.
    condition_names: list[str] = []
    for path in sorted(loso_dir.glob(file_pattern)):
        # Skip directories and the file that aggregates all conditions.
        if not path.is_file() or path.name.startswith("all_conditions_"):
            continue

        # Remove the fixed suffix and retain nonempty condition names.
        condition_name = path.name[:-len(suffix)]
        if condition_name:
            condition_names.append(condition_name)

    # Report the searched pattern if no condition-level files were found.
    if not condition_names:
        raise FileNotFoundError(
            f"No condition-level {file_pattern} files found in {loso_dir}."
        )

    return condition_names


def load_condition_plotting_data(
    condition_name: str,
    *,
    loso_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the two Step3 tables needed to plot one condition.

    Args:
        condition_name: Condition name used in the file templates.
        loso_dir: Directory containing Step3 LOSO results.

    Returns:
        The group summary and random electrode group test tables.

    Raises:
        FileNotFoundError: A required path is missing or is not a file.
    """
    # Convert string paths and Path objects to a common Path type.
    loso_dir = Path(loso_dir)

    # Build the group summary path for the current condition.
    group_path = loso_dir / GROUP_SUMMARY_FTEMPLATE.format(
        condition_name=condition_name
    )

    # Build the random electrode group test path.
    random_group_path = loso_dir / RANDOM_GROUP_TEST_FTEMPLATE.format(
        condition_name=condition_name
    )

    # Collect every path that is missing or is not a regular file.
    required_paths = (group_path, random_group_path)
    missing_paths = [
        path for path in required_paths if not path.is_file()
    ]

    # Report all missing paths at once.
    if missing_paths:
        raise FileNotFoundError(
            "Step3 result files required for plotting are missing:\n"
            + "\n".join(str(path) for path in missing_paths)
        )

    # Return the group summary and random group test in that order.
    return pd.read_csv(group_path), pd.read_csv(random_group_path)


def get_all_electrode_metric(
    group_summary: pd.DataFrame,
    *,
    metric_column: str,
    selection_column: str = "selection_label",
    all_channels_label: str = "all",
) -> float:
    """Extract a group metric for the all-electrodes selection.

    Args:
        group_summary: Table of group results by electrode selection.
        metric_column: Name of the metric column to extract.
        selection_column: Name of the selection label column.
        all_channels_label: Label identifying all electrodes.

    Returns:
        The metric value, or the mean of multiple valid values.

    Raises:
        ValueError: Required columns or valid metric values are missing.
    """
    # Check for the selection label and requested metric columns.
    _require_columns(
        group_summary,
        [selection_column, metric_column],
        table_name="group_summary",
    )

    # Select metric values for the all-electrodes configuration.
    selected_values = group_summary.loc[
        group_summary[selection_column] == all_channels_label,
        metric_column,
    ]

    # Convert metrics to numbers; invalid entries become NaN.
    values = pd.to_numeric(
        selected_values,
        errors="coerce",
    ).to_numpy(dtype=float)

    # Retain finite values, excluding NaN and infinity.
    values = values[np.isfinite(values)]

    # Report a missing usable metric value.
    if values.size == 0:
        raise ValueError(f"No all-electrodes value for {metric_column}.")

    # Average multiple valid rows, or return the single valid value.
    return float(values.mean())


#%% 6. LOSO Top-K versus Random-K curves

def plot_selected_vs_random_baseline(
    selected_group_summary: pd.DataFrame,
    random_group_test: pd.DataFrame,
    *,
    selected_mean_column: str,
    selected_ci_low_column: str,
    selected_ci_high_column: str,
    random_mean_column: str,
    random_q_low_column: str,
    random_q_high_column: str,
    output_path: str | Path,
    xlabel: str,
    ylabel: str,
    title: str | None = None,
    selected_mean_color: str = "tab:blue",
    random_mean_color: str = "tab:orange",
    random_interval_color: str = "tab:orange",
    chance_level: float | None = None,
    chance_label: str = "Chance",
    chance_color: str = "blue",
    show_selected_interval: bool = True,
    reference_line: float | None = None,
    reference_line_label: str = "Reference",
    reference_line_color: str = "red",
    horizontal_line_style: str = "--",
    horizontal_line_width: float = 1.0,
    significance_column: str | None = None,
    significance_marker: str = "*",
    significance_y: float | None = None,
    figure_size_cm: tuple[float, float] = (12, 9),
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    ytick_step: float | None = None,
    legend_loc: str = "lower right",
    legend_bbox_to_anchor: tuple[float, float] | None = (0.98, 0.30),
    legend_fontsize: float = 8.0,
    legend_borderpad: float = 0.5,
    legend_frame_linewidth: float = 1.0,
) -> None:
    """Compare Top-K results with Random-K results at the same channel counts.

    Match the tables by condition and channel count, then save the plot.

    Args:
        selected_group_summary: Step3 Top-K group summary.
        random_group_test: Step3 Random-K group test results.
        selected_mean_column: Top-K group mean column.
        selected_ci_low_column: Top-K confidence interval lower bound.
        selected_ci_high_column: Top-K confidence interval upper bound.
        random_mean_column: Random-K distribution mean column.
        random_q_low_column: Random-K lower quantile column.
        random_q_high_column: Random-K upper quantile column.
        output_path: Path at which to save the figure.
        xlabel: Horizontal axis label.
        ylabel: Vertical axis label.
        title: Figure title, or ``None`` to omit it.
        selected_mean_color: Color of the Top-K mean curve.
        random_mean_color: Color of the Random-K mean curve.
        random_interval_color: Fill color of the Random-K quantiles.
        chance_level: Chance baseline, or ``None`` to omit it.
        chance_label: Legend label for the chance baseline.
        chance_color: Color of the chance baseline.
        show_selected_interval: Whether to draw the Top-K interval.
        reference_line: Additional baseline, or ``None`` to omit it.
        reference_line_label: Legend label for the added baseline.
        reference_line_color: Color of the added baseline.
        horizontal_line_style: Line style shared by both baselines.
        horizontal_line_width: Line width shared by both baselines.
        significance_column: FDR result column, or ``None`` to omit
            significance checks and markers.
        significance_marker: Symbol used for significance markers.
        significance_y: Marker height, or ``None`` to omit markers.
        figure_size_cm: Figure width and height in centimeters.
        xlim: Horizontal limits, or ``None`` for default limits.
        ylim: Vertical limits, or ``None`` for default limits.
        legend_loc: Legend location.
        legend_bbox_to_anchor: Legend anchor, or ``None`` to omit it.
        legend_fontsize: Legend text size.
        legend_borderpad: Padding within the legend frame.
        legend_frame_linewidth: Width of the legend frame.

    Raises:
        ValueError: Required data is missing, or plotted values contain
            NaN or infinity.
        pandas.errors.MergeError: Matching keys are not one-to-one.
    """
    # These fields identify a condition and electrode count.
    merge_columns = [
        "ica_type",
        "timewin_name",
        "BG_name",
        "selection_label",
        "n_channels",
    ]

    # Check matching fields, the Top-K mean, and confidence limits.
    _require_columns(
        selected_group_summary,
        [
            *merge_columns,
            selected_mean_column,
            selected_ci_low_column,
            selected_ci_high_column,
        ],
        table_name="selected_group_summary",
    )

    # Check matching fields, the Random-K mean, and quantile limits.
    _require_columns(
        random_group_test,
        [
            *merge_columns,
            random_mean_column,
            random_q_low_column,
            random_q_high_column,
        ],
        table_name="random_group_test",
    )

    # Exclude all electrodes from the Top-K versus Random-K comparison.
    selected_topk = selected_group_summary.loc[
        selected_group_summary["selection_label"] != "all"
    ].copy()

    # Join by matching fields and sort stably by channel count.
    merged = (
        selected_topk.merge(
            random_group_test,
            on=merge_columns,
            how="inner",
            validate="one_to_one",
        )
        .sort_values("n_channels", kind="mergesort")
        .reset_index(drop=True)
    )

    # Check the merged results for the requested significance column.
    if significance_column is not None:
        _require_columns(
            merged,
            [significance_column],
            table_name="random_group_test",
        )

    # A comparison curve requires at least one matching row.
    if merged.empty:
        raise ValueError("Top-K and Random-K have no matching results.")

    # List the numeric fields needed for curves, intervals, and x values.
    numeric_columns = [
        selected_mean_column,
        selected_ci_low_column,
        selected_ci_high_column,
        random_mean_column,
        random_q_low_column,
        random_q_high_column,
        "n_channels",
    ]

    # Convert these fields to numbers; invalid entries become NaN.
    for column in numeric_columns:
        merged[column] = pd.to_numeric(
            merged[column],
            errors="coerce",
        )

    # Reject NaN and infinity before plotting.
    if not np.isfinite(
        merged[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Plotting data contains NaN or infinity.")

    # Use channel count as the x coordinate for both curves.
    x = merged["n_channels"].to_numpy(dtype=float)

    # Normalize the output path and create its parent directory.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert the figure size from centimeters to inches.
    plt.figure(
        figsize=(
            cm_to_inch(figure_size_cm[0]),
            cm_to_inch(figure_size_cm[1]),
        )
    )

    # Plot the Top-K group mean.
    plt.plot(
        x,
        merged[selected_mean_column],
        marker="o",
        color=selected_mean_color,
        label="Top-$K$ mean",
    )

    # Draw the Top-K confidence interval when requested.
    if show_selected_interval:
        plt.fill_between(
            x,
            merged[selected_ci_low_column],
            merged[selected_ci_high_column],
            alpha=0.30,
            label="Top-$K$ confidence interval",
        )

    # Plot the Random-K distribution mean.
    plt.plot(
        x,
        merged[random_mean_column],
        marker="s",
        color=random_mean_color,
        label="Random-$K$ mean",
    )

    # Draw Random-K quantiles, not a confidence interval for the mean.
    plt.fill_between(
        x,
        merged[random_q_low_column],
        merged[random_q_high_column],
        color=random_interval_color,
        edgecolor="none",
        linewidth=0,
        alpha=0.30,
        label="Random-$K$ 2.5–97.5%",
    )

    # Draw the chance baseline when a level is provided.
    if chance_level is not None:
        plt.axhline(
            y=float(chance_level),
            color=chance_color,
            linestyle=horizontal_line_style,
            linewidth=horizontal_line_width,
            label=chance_label,
        )

    # Draw the additional horizontal reference when provided.
    if reference_line is not None:
        plt.axhline(
            y=float(reference_line),
            color=reference_line_color,
            linestyle=horizontal_line_style,
            linewidth=horizontal_line_width,
            label=reference_line_label,
        )

    # Draw significance markers only when a column and height are set.
    if significance_column is not None and significance_y is not None:
        # Accept bool and CSV True/False values; preserve missing values.
        significance_values = (
            merged[significance_column]
            .astype("string")
            .str.strip()
            .str.casefold()
        )

        # Reject unexpected values to prevent incorrect markers.
        invalid = (
            significance_values.notna()
            & ~significance_values.isin(("true", "false"))
        )
        if invalid.any():
            invalid_values = (
                merged.loc[invalid, significance_column]
                .drop_duplicates()
                .tolist()
            )
            raise ValueError(
                f"{significance_column} has invalid values: {invalid_values}"
            )

        # Treat missing values as not significant; only True is significant.
        significant_mask = (
            significance_values.eq("true")
            .fillna(False)
            .to_numpy(dtype=bool)
        )

        # Mark significant channel counts; label the legend only once.
        for index, x_i in enumerate(x[significant_mask]):
            plt.scatter(
                x_i,
                significance_y,
                marker=significance_marker,
                s=10,
                linewidths=0.5,
                color="black",
                zorder=5,
                label="$p$ < 0.05, BH-FDR" if index == 0 else None,
            )

    # Set the horizontal and vertical axis labels.
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    # Add a title only when one is provided.
    if title is not None:
        plt.title(title)

    # Apply horizontal and vertical limits when requested.
    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)
    if ytick_step is not None:
        if ytick_step <= 0:
            raise ValueError("ytick_step must be positive.")
        plt.gca().yaxis.set_major_locator(MultipleLocator(ytick_step))

    # Show every compared channel count on the horizontal axis.
    plt.xticks(x)

    # Create the legend and set its position, text, fill, and border.
    legend = plt.legend(
        loc=legend_loc,
        bbox_to_anchor=legend_bbox_to_anchor,
        fontsize=legend_fontsize,
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        borderpad=legend_borderpad,
    )

    # Set the legend frame width separately.
    legend.get_frame().set_linewidth(legend_frame_linewidth)

    # Adjust layout, save the figure, and close it.
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()




#%% 8. Step2 group electrode importance montage

def load_group_rank_data(
    rank_file: str | Path,
    *,
    rank_column: str = RANK_COLUMN,
    channel_column: str = CHANNEL_COLUMN,
) -> pd.DataFrame:
    """Load and validate a Step2 group electrode ranking table.

    Args:
        rank_file: Path to the group ranking CSV file.
        rank_column: Name of the electrode rank column.
        channel_column: Name of the electrode name column.

    Returns:
        The ranking table sorted by rank with a reset index.

    Raises:
        FileNotFoundError: The ranking path is missing or is not a file.
        ValueError: Columns, ranks, or electrode names are invalid.
    """
    # Convert string paths and Path objects to a common Path type.
    rank_file = Path(rank_file)

    # Verify that the rank path is a regular file.
    if not rank_file.is_file():
        raise FileNotFoundError(f"Group ranking file is missing: {rank_file}")

    # Load the Step2 group electrode ranking table.
    rank_df = pd.read_csv(rank_file)

    # Check for the rank and electrode name columns.
    _require_columns(
        rank_df,
        [rank_column, channel_column],
        table_name="rank_df",
    )

    # Copy the table for numeric conversion and name cleanup.
    rank_df = rank_df.copy()

    # Convert ranks to numbers; invalid entries become NaN.
    rank_df[rank_column] = pd.to_numeric(
        rank_df[rank_column],
        errors="coerce",
    )

    # Reject ranks containing NaN or infinity.
    if not np.isfinite(
        rank_df[rank_column].to_numpy(dtype=float)
    ).all():
        raise ValueError(f"{rank_column} contains NaN or infinity.")

    # Display ranks must cover 1, 2, ..., N.
    # Average group ranks may be fractional, so skip this check for them.
    if rank_column == "display_rank":
        # Get display ranks as floats for validation.
        rank_values = rank_df[rank_column].to_numpy(dtype=float)

        # Round each value to its nearest integer.
        rounded = np.rint(rank_values)

        # Require exact integer values before casting.
        if not np.array_equal(rank_values, rounded):
            raise ValueError("display_rank must contain integer values.")

        # Convert validated display ranks to integers.
        display_ranks = rounded.astype(int)

        # Each electrode needs a distinct display rank.
        if len(np.unique(display_ranks)) != len(display_ranks):
            raise ValueError("display_rank values must be unique.")

        # Construct the expected ranks from 1 through N.
        expected = np.arange(
            1,
            len(display_ranks) + 1,
            dtype=int,
        )

        # Verify that the ranks cover every expected number.
        if not np.array_equal(np.sort(display_ranks), expected):
            raise ValueError(
                "display_rank must cover every integer from 1 to N; "
                f"found: {sorted(display_ranks.tolist())}"
            )

        # Store the validated integer ranks in the table.
        rank_df[rank_column] = display_ranks

    # Electrode names cannot be missing.
    if rank_df[channel_column].isna().any():
        raise ValueError(f"{channel_column} contains missing values.")

    # Convert electrode names to strings and strip surrounding spaces.
    rank_df[channel_column] = (
        rank_df[channel_column]
        .astype(str)
        .str.strip()
    )

    # Names cannot be empty after stripping spaces.
    if (rank_df[channel_column] == "").any():
        raise ValueError(f"{channel_column} contains empty electrode names.")

    # Check for duplicate normalized electrode names.
    if rank_df[channel_column].duplicated().any():
        # List all duplicate records for easier diagnosis.
        duplicated = rank_df.loc[
            rank_df[channel_column].duplicated(keep=False),
            channel_column,
        ].tolist()

        # Report the duplicate electrode names.
        raise ValueError(
            f"Group ranking has duplicate electrodes: {duplicated}"
        )

    # Sort ranks stably and reset the row index to zero-based order.
    return (
        rank_df.sort_values(rank_column, kind="mergesort")
        .reset_index(drop=True)
    )

def _normalise_rank_table(
    rank_df: pd.DataFrame,
    *,
    rank_column: str,
    channel_column: str,
) -> pd.DataFrame:
    """Validate ranks and normalize electrode name capitalization.

    Use names in ``CHANNELS`` as canonical. Ranks must be unique
    integers between 1 and the number of target electrodes.

    Args:
        rank_df: Electrode ranking table to validate.
        rank_column: Name of the electrode rank column.
        channel_column: Name of the electrode name column.

    Returns:
        A normalized table sorted by rank with a reset index.

    Raises:
        ValueError: The table, electrodes, or ranks are invalid.
    """
    # Copy the table to avoid changing the caller's data.
    frame = rank_df.copy()

    # Check that rank and electrode name columns exist.
    _require_columns(
        frame,
        [rank_column, channel_column],
        table_name="rank_df",
    )

    # An empty table has no ranked electrodes to show.
    if frame.empty:
        raise ValueError("The ranking table has no ranked electrodes.")

    # Check missing names before converting them to the string 'nan'.
    if frame[channel_column].isna().any():
        raise ValueError(f"{channel_column!r} contains missing values.")

    # Convert electrode names to strings and strip surrounding spaces.
    channel_text = frame[channel_column].astype(str).str.strip()

    # Electrode names cannot be empty after stripping spaces.
    if channel_text.eq("").any():
        raise ValueError(f"{channel_column!r} has empty electrode names.")

    # Map case-insensitive names to their canonical form in CHANNELS.
    canonical_by_key = {
        channel.casefold(): channel
        for channel in CHANNELS
    }

    # Map ranking names to the canonical montage electrode names.
    canonical_channels = (
        channel_text
        .str.casefold()
        .map(canonical_by_key)
    )

    # Unmapped names are absent from the target electrode list.
    if canonical_channels.isna().any():
        # Collect every unrecognized original electrode name.
        unknown = sorted(
            channel_text[canonical_channels.isna()].unique()
        )

        # Report all unrecognized electrodes together.
        raise ValueError(
            "These ranked electrodes are absent from the target montage: "
            + ", ".join(unknown)
        )

    # Compare canonical names so case variants count as duplicates.
    duplicate_mask = canonical_channels.duplicated(keep=False)

    # An electrode cannot appear more than once in the rank table.
    if duplicate_mask.any():
        # Collect all duplicate canonical electrode names.
        duplicates = sorted(
            canonical_channels[duplicate_mask].unique()
        )

        # Report duplicate electrodes for input diagnosis.
        raise ValueError(
            "Ranking table has duplicate electrodes: " + ", ".join(duplicates)
        )

    # Convert ranks to numbers; invalid entries become NaN.
    numeric_rank = pd.to_numeric(
        frame[rank_column],
        errors="coerce",
    )

    # Use floats to check finiteness and integer values.
    numeric_values = numeric_rank.to_numpy(dtype=float)

    # Ranks cannot contain NaN or infinity.
    if not np.isfinite(numeric_values).all():
        raise ValueError(
            f"{rank_column!r} must contain only finite values."
        )

    # Reject fractional ranks.
    if not np.equal(
        numeric_values,
        np.floor(numeric_values),
    ).all():
        raise ValueError(
            f"{rank_column!r} must contain only integers."
        )

    # Use electrode count as the rank limit; make color groups later.
    maximum_rank = len(CHANNELS)

    # Cast ranks to integers after validating them.
    integer_rank = numeric_rank.astype(int)

    # Check that every rank lies between 1 and the maximum.
    valid_rank = integer_rank.between(1, maximum_rank)

    # List all out-of-range ranks.
    if not valid_rank.all():
        invalid = sorted(
            integer_rank[~valid_rank].unique()
        )
        raise ValueError(
            f"Electrode ranks must be within 1-{maximum_rank}; invalid: "
            + ", ".join(map(str, invalid))
        )

    # Assign each rank value to at most one electrode.
    if integer_rank.duplicated().any():
        # Collect all duplicated rank values.
        duplicates = sorted(
            integer_rank[
                integer_rank.duplicated(keep=False)
            ].unique()
        )
        raise ValueError(
            "Duplicate rank values: " + ", ".join(map(str, duplicates))
        )

    # Store canonical electrode names in the copy.
    frame[channel_column] = canonical_channels.to_numpy()

    # Store validated integer ranks in the copy.
    frame[rank_column] = integer_rank.to_numpy()

    # Sort stably by rank and reset the row index.
    return (
        frame
        .sort_values(rank_column, kind="mergesort")
        .reset_index(drop=True)
    )


def _load_montage(
    *,
    montage_name: str,
    montage_path: str | Path | None,
) -> mne.channels.DigMontage:
    """Load a montage containing every target electrode.

    Args:
        montage_name: Standard MNE montage name used by default.
        montage_path: Custom montage path, or ``None`` to use the name.

    Returns:
        A montage containing all electrodes in ``CHANNELS``.

    Raises:
        FileNotFoundError: The custom montage file is missing.
        ValueError: The montage lacks a target electrode.
    """
    # Load a named standard MNE montage when no file is specified.
    if montage_path is None:
        montage = mne.channels.make_standard_montage(montage_name)

        # Record the montage source for any missing-electrode error.
        source = f"MNE montage {montage_name!r}"
    else:
        # Expand the home directory and resolve the custom file path.
        path = Path(montage_path).expanduser().resolve()

        # Verify that the custom montage is a regular file.
        if not path.is_file():
            raise FileNotFoundError(
                f"Montage file not found: {path}"
            )

        # Load the custom montage with the original 0.095 m head size.
        montage = mne.channels.read_custom_montage(
            path,
            head_size=0.095,
            coord_frame=None,
        )

        # Record the file path for any missing-electrode error.
        source = str(path)

    # Find target electrodes absent from the loaded montage.
    missing = sorted(set(CHANNELS) - set(montage.ch_names))

    # Report the montage source and every missing electrode.
    if missing:
        raise ValueError(
            f"{source} is missing target electrodes: " + ", ".join(missing)
        )

    # Return the montage after checking electrode coverage.
    return montage


def _find_sensor_collection(
    axes: Any,
    expected_count: int,
) -> PathCollection:
    """Find the EEG sensor scatter collection drawn by MNE.

    Args:
        axes: Matplotlib axes containing the MNE sensor plot.
        expected_count: Expected number of sensor markers.

    Returns:
        The first ``PathCollection`` with the expected marker count.

    Raises:
        RuntimeError: No matching scatter collection is present.
    """
    # Inspect each plot collection in the axes.
    for collection in axes.collections:
        # Check both collection type and marker count.
        if (
            isinstance(collection, PathCollection)
            and len(collection.get_offsets()) == expected_count
        ):
            # Return the first matching sensor scatter collection.
            return collection

    # Report when no sensor scatter collection can be located.
    raise RuntimeError(
        "Could not find the EEG sensor scatter created by MNE."
    )


def _get_head_geometry(
    axes: Any,
) -> tuple[np.ndarray, float]:
    """Get the center and radius of MNE's original circular head outline.

    Args:
        axes: Matplotlib axes containing the sensor plot and outline.

    Returns:
        The center coordinates and the unscaled radius.

    Raises:
        RuntimeError: The outline is missing or has an invalid radius.
    """
    # An outline cannot be derived when there are no lines.
    if not axes.lines:
        raise RuntimeError(
            "Could not find the head outline in the MNE sensor plot."
        )

    # The head circle usually has more vertices than the nose or ears.
    # Identify it as the line with the most vertices.
    head_outline = max(
        axes.lines,
        key=lambda line: len(line.get_xdata()),
    )

    # Read x coordinates of the head outline vertices.
    head_x = np.asarray(
        head_outline.get_xdata(),
        dtype=float,
    )

    # Read y coordinates of the head outline vertices.
    head_y = np.asarray(
        head_outline.get_ydata(),
        dtype=float,
    )

    # Use midpoints of the x and y ranges as the head center.
    center = np.array(
        [
            0.5 * (head_x.min() + head_x.max()),
            0.5 * (head_y.min() + head_y.max()),
        ]
    )

    # Compute radii in both directions and use the smaller one.
    head_radius = min(
        0.5 * (head_x.max() - head_x.min()),
        0.5 * (head_y.max() - head_y.min()),
    )

    # Require a finite positive radius before scaling.
    if not np.isfinite(head_radius) or head_radius <= 0:
        raise RuntimeError("MNE head outline radius is invalid.")

    # Return the center and radius as Python floats.
    return center, float(head_radius)


def _scale_sensors(
    sensor_xy: np.ndarray,
    *,
    center: np.ndarray,
    head_radius: float,
    electrode_scale: float,
) -> tuple[np.ndarray, float]:
    """Scale all two-dimensional sensor positions relative to the head.

    Apply one scale factor, preserving relative positions and directions.
    For example, ``electrode_scale=0.90`` places the farthest sensor
    center at 90 percent of the original head radius.

    Args:
        sensor_xy: Original sensor coordinates with shape ``(n, 2)``.
        center: Two-dimensional center of the head outline.
        head_radius: Original, unscaled MNE head radius.
        electrode_scale: Target farthest-sensor radius as a fraction
            of the original head radius.

    Returns:
        The scaled coordinates and actual scale factor.

    Raises:
        ValueError: ``electrode_scale`` is not positive.
        RuntimeError: The maximum sensor radius is invalid.
    """
    # Require a positive target scale.
    if electrode_scale <= 0:
        raise ValueError("electrode_scale must be greater than 0.")

    # Calculate each sensor's displacement from the head center.
    offsets = np.asarray(sensor_xy, dtype=float) - center

    # Find the largest radial distance from the head center.
    maximum_radius = float(
        np.linalg.norm(offsets, axis=1).max()
    )

    # Require a finite positive maximum distance for division.
    if not np.isfinite(maximum_radius) or maximum_radius <= 0:
        raise RuntimeError("The 2-D EEG sensor radius is invalid.")

    # Scale all sensors so the farthest reaches the target radius.
    scale = electrode_scale * head_radius / maximum_radius

    # Reapply the head center and return positions and scale factor.
    return center + scale * offsets, scale


def _scale_head_outline(
    axes: Any,
    *,
    center: np.ndarray,
    head_scale: float,
) -> None:
    """Scale MNE's head circle, nose, and ears around a given center.

    Update line coordinates without changing the axes limits.

    Args:
        axes: Matplotlib axes containing the head outline.
        center: Two-dimensional center of the head outline.
        head_scale: Scale factor relative to that center.

    Raises:
        ValueError: ``head_scale`` is not positive.
    """
    # Require a positive scale factor.
    if head_scale <= 0:
        raise ValueError("head_scale must be greater than 0.")

    # MNE draws the head circle, nose, and ears as Line2D objects.
    # Apply the same scale factor to each line.
    for line in axes.lines:
        # Read the current line's x coordinates.
        x = np.asarray(line.get_xdata(), dtype=float)

        # Read the current line's y coordinates.
        y = np.asarray(line.get_ydata(), dtype=float)

        # Skip lines without coordinates.
        if x.size == 0 or y.size == 0:
            continue

        # Keep the center fixed while scaling x and y coordinates.
        line.set_data(
            center[0] + head_scale * (x - center[0]),
            center[1] + head_scale * (y - center[1]),
        )


def _resolve_rank_colors(
    cmap_name: str | None,
    *,
    rank_intervals: Sequence[tuple[int, int]],
) -> list[tuple[float, float, float]]:
    """Sample a Matplotlib colormap evenly across rank intervals.

    Args:
        cmap_name: Colormap name, or ``None`` to use ``viridis``.
        rank_intervals: Color intervals based on rank and group size.

    Returns:
        RGB colors in interval order, with components from 0 to 1.

    Raises:
        ValueError: The colormap name is invalid.
    """
    # Default to viridis when no colormap is specified.
    name = 'viridis' if cmap_name is None else cmap_name

    # Get the Matplotlib colormap by name.
    try:
        colormap = plt.get_cmap(name)
    except ValueError as exc:
        # Convert the lower-level error to a montage setting error.
        raise ValueError(
            f"Invalid montage colormap: {name!r}"
        ) from exc

    # Sample one color per interval across the full colormap range.
    positions = np.linspace(
        0.0,
        1.0,
        len(rank_intervals),
    )

    # Keep RGB components from the RGBA colormap values.
    return [
        tuple(colormap(position)[:3])
        for position in positions
    ]


def _color_for_rank(
    rank: int,
    *,
    rank_colors: Sequence[tuple[float, float, float]],
    rank_intervals: Sequence[tuple[int, int]],
) -> tuple[float, float, float]:
    """Return the color assigned to an electrode rank.

    Args:
        rank: One-based electrode rank.
        rank_colors: RGB colors corresponding to the intervals.
        rank_intervals: Color intervals based on rank and group size.

    Returns:
        The RGB color for the rank's interval.

    Raises:
        ValueError: The rank has no interval, or the counts differ.
    """
    # Pair each rank interval with its color.
    for color, (lower, upper) in zip(
        rank_colors,
        rank_intervals,
        strict=True,
    ):
        # Return the color of the interval containing this rank.
        if lower <= rank <= upper:
            return color

    # Report a rank that belongs to no interval.
    raise ValueError(f"Unsupported rank: {rank}")


def _add_rank_colorbar(
    figure: plt.Figure,
    *,
    rank_colors: Sequence[tuple[float, float, float]],
    rank_intervals: Sequence[tuple[int, int]],
    position: tuple[float, float, float, float],
    label_size: float,
    unranked_label: str,
    unranked_color: str,
) -> None:
    """Add a discrete electrode rank colorbar at a specified figure position.

    Args:
        figure: Matplotlib figure to receive the colorbar.
        rank_colors: Colors corresponding to the rank intervals.
        rank_intervals: Color intervals based on rank and group size.
        position: Relative ``(left, bottom, width, height)`` values
            between 0 and 1.
        label_size: Font size of colorbar ticks and title.
        unranked_label: Text label for unranked electrodes.
        unranked_color: Color assigned to unranked electrodes.

    Raises:
        ValueError: The position is malformed, nonpositive, or outside
            the figure.
    """
    # Position needs left, bottom, width, and height values.
    if len(position) != 4:
        raise ValueError(
            "colorbar_position must contain "
            "left、bottom、width、height。"
        )

    # Convert the four position values to floats.
    left, bottom, width, height = map(float, position)

    # Require positive colorbar width and height.
    if width <= 0 or height <= 0:
        raise ValueError(
            "colorbar_position width and height must be positive."
        )

    # Keep the entire colorbar within relative figure coordinates.
    if (
        left < 0
        or bottom < 0
        or left + width > 1
        or bottom + height > 1
    ):
        raise ValueError(
            "colorbar_position must fit within the [0, 1] canvas."
        )

    # Append an unranked category after the rank intervals.
    colors = [*rank_colors, unranked_color]

    # Build boundaries for every discrete color category.
    boundaries = np.arange(
        len(colors) + 1,
        dtype=float,
    )

    # Place ticks at the centers of color categories.
    ticks = np.arange(
        len(colors),
        dtype=float,
    ) + 0.5

    # Create interval labels followed by the unranked label.
    labels = [
        *(f"{lower}-{upper}" for lower, upper in rank_intervals),
        unranked_label,
    ]

    # Create a discrete colormap from the color list.
    colorbar_cmap = ListedColormap(colors)

    # Map each category boundary to its corresponding color.
    norm = BoundaryNorm(
        boundaries,
        colorbar_cmap.N,
    )

    # Build a color mapping for the Matplotlib colorbar.
    scalar_mappable = ScalarMappable(
        norm=norm,
        cmap=colorbar_cmap,
    )

    # Set an empty array so the mapping can create a colorbar.
    scalar_mappable.set_array([])

    # Add colorbar axes at the requested figure position.
    colorbar_axes = figure.add_axes(
        [left, bottom, width, height]
    )

    # Create the colorbar with discrete boundaries and centered ticks.
    colorbar = figure.colorbar(
        scalar_mappable,
        cax=colorbar_axes,
        boundaries=boundaries,
        ticks=ticks,
        spacing="uniform",
    )

    # Label ticks with rank intervals or the unranked category.
    colorbar.ax.set_yticklabels(labels)

    # Invert the order so the highest rank is at the top.
    colorbar.ax.invert_yaxis()

    # Set tick font size, tick length, and label spacing.
    colorbar.ax.tick_params(
        labelsize=label_size,
        length=2,
        pad=2,
    )

    # Display a title above the colorbar.
    colorbar.ax.set_title(
        "Rank",
        fontsize=label_size,
        pad=3,
    )

    # Set the colorbar outline width.
    colorbar.outline.set_linewidth(0.7)


def save_rank_colorbar(
    output_path: str | Path,
    *,
    max_rank: int,
    unranked_color: str,
    group_size: int = 8,
    cmap_name: str | None = None,
    font_size: float = 8.0,
    figure_size_cm: tuple[float, float] = (2.8, 6.0),
    bar_size_cm: tuple[float, float] = (0.5, 4.9),
    bar_origin_cm: tuple[float, float] = (0.5, 0.5),
) -> None:
    """Save a separate discrete electrode rank colorbar.

    Figure and bar sizes and the bar origin are in centimeters. The bar
    includes one color per rank interval and one unranked category.

    Args:
        output_path: Path at which to save the colorbar image.
        max_rank: Maximum display rank in the current ranking table.
        unranked_color: Color assigned to unranked electrodes.
        group_size: Number of consecutive ranks assigned each color.
        cmap_name: Matplotlib colormap name used for the montage.
        font_size: Font size of colorbar ticks and title.
        figure_size_cm: Figure width and height in centimeters.
        bar_size_cm: Colorbar width and height in centimeters.
        bar_origin_cm: Colorbar lower-left position in centimeters.

    Raises:
        ValueError: Dimensions, placement, or font size are invalid.
    """
    # Get the full figure width and height.
    fig_w, fig_h = figure_size_cm

    # Get the colorbar width and height.
    bar_w, bar_h = bar_size_cm

    # Get the lower-left origin of the colorbar.
    left, bottom = bar_origin_cm

    # Require positive figure and colorbar dimensions.
    if fig_w <= 0 or fig_h <= 0 or bar_w <= 0 or bar_h <= 0:
        raise ValueError("Figure and colorbar dimensions must be positive.")

    # Keep the lower-left and upper-right corners inside the figure.
    if (
        left < 0
        or bottom < 0
        or left + bar_w > fig_w
        or bottom + bar_h > fig_h
    ):
        raise ValueError("The colorbar must fit inside the figure canvas.")

    # Require a positive font size and output resolution.
    if font_size <= 0:
        raise ValueError("Font size must be greater than 0.")

    # Generate rank intervals and colors as in the montage.
    rank_intervals = _make_rank_intervals(max_rank, group_size)
    colors = [
        *_resolve_rank_colors(cmap_name, rank_intervals=rank_intervals),
        unranked_color,
    ]

    # Build a discrete colormap from the color list.
    cmap = ListedColormap(colors)

    # Build the left and right bounds of each color category.
    boundaries = np.arange(
        len(colors) + 1,
        dtype=float,
    )

    # Center the tick positions in their color categories.
    ticks = np.arange(
        len(colors),
        dtype=float,
    ) + 0.5

    # Label each dynamic interval and the final unranked category.
    labels = [
        f"{lower}-{upper}"
        for lower, upper in rank_intervals
    ] + ["Unused"]

    # Create the discrete color mapping for Matplotlib.
    mappable = ScalarMappable(
        norm=BoundaryNorm(boundaries, cmap.N),
        cmap=cmap,
    )

    # Set an empty array to enable colorbar creation.
    mappable.set_array([])

    # Disable auto layout temporarily to preserve exact dimensions.
    with plt.rc_context({
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
    }):
        # Convert centimeters to inches and create a white figure.
        fig = plt.figure(
            figsize=(
                cm_to_inch(fig_w),
                cm_to_inch(fig_h),
            ),
            facecolor="white",
        )

        # Convert bar dimensions to relative figure coordinates.
        ax = fig.add_axes([
            left / fig_w,
            bottom / fig_h,
            bar_w / fig_w,
            bar_h / fig_h,
        ])

        # Create the discrete rank colorbar in the specified axes.
        cb = fig.colorbar(
            mappable,
            cax=ax,
            boundaries=boundaries,
            ticks=ticks,
            spacing="uniform",
            drawedges=False,
        )

        # Put higher ranks at the top and unranked electrodes below.
        cb.ax.invert_yaxis()

        # Label each color block with its interval or unranked label.
        cb.ax.set_yticklabels(labels)

        # Hide the default y-axis tick marks.
        cb.ax.yaxis.set_ticks_position("none")

        # Place short ticks and labels on the right of the bar.
        cb.ax.tick_params(
            axis="y",
            which="major",
            right=True,
            left=False,
            labelright=True,
            labelleft=False,
            direction="inout",
            length=3,
            pad=1,
            labelsize=font_size,
        )

        # Show the colorbar outline and set its width.
        cb.outline.set_visible(True)
        cb.outline.set_linewidth(0.7)

        # Add a title above the colorbar.
        cb.ax.set_title(
            "Rank",
            fontsize=font_size,
            pad=0.5,
        )

        # Convert the output path to a Path object.
        output_path = Path(output_path)

        # Create the output directory if needed.
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Save at the configured resolution without cropping the canvas.
        fig.savefig(
            output_path,
            facecolor="white",
            bbox_inches=None,
        )

        # Close the figure to release batch plotting resources.
        plt.close(fig)

def plot_group_electrode_importance_montage(
    rank_df: pd.DataFrame,
    *,
    output_path: str | Path,
    unranked_color: str,
    sensor_edge_color: str,
    rank_column: str = "Rank",
    channel_column: str = "Channel",
    group_size: int = 8,
    point_size: float = 210.0,
    label_size: float = 5.5,
    montage_name: str = "standard_1005",
    montage_path: str | Path | None = None,
    sphere: str | tuple[float, float, float, float] = "eeglab",
    cmap_name: str | None = None,
    montage_linewidth: float = 1.2,
    title: str = "",
    title_size: float = 8.0,
    head_scale: float = 1.05,
    electrode_scale: float = 0.90,
    figure_size_cm: tuple[float, float] = (12.0, 12.0),
    show_colorbar: bool = True,
    colorbar_position: tuple[float, float, float, float] = (
        0.89, 0.68, 0.025, 0.25
    ),
    colorbar_label_size: float = 5.0,
    unranked_colorbar_label: str = "Unused",
    show: bool = False,
) -> None:
    """Plot ranked and unranked electrodes on a 10-5 montage.

    Color ranked electrodes by intervals of ``group_size``. Use
    ``unranked_color`` for electrodes in ``CHANNELS`` without a rank.
    If ``cmap_name`` is ``None``, use the ``viridis`` colormap.
    Scale sensors and the head outline separately; position the optional
    colorbar in figure coordinates.

    Args:
        rank_df: Table containing electrode names and ranks.
        output_path: Path at which to save the montage image.
        unranked_color: Fill color of unranked electrodes.
        sensor_edge_color: Edge color of electrode markers.
        rank_column: Name of the rank column.
        channel_column: Name of the electrode name column.
        group_size: Positive number of ranks per color interval.
        point_size: Electrode marker area in points squared.
        label_size: Font size of electrode names.
        montage_name: Standard MNE montage name used by default.
        montage_path: Custom montage path, or ``None`` to use the name.
        sphere: Sphere setting for MNE's head projection.
        cmap_name: Matplotlib colormap, or ``None`` for ``viridis``.
        montage_linewidth: Width of marker edges and head outline.
        title: Figure title; an empty string omits it.
        title_size: Font size of the figure title.
        head_scale: Scale factor for the head circle, nose, and ears.
        electrode_scale: Farthest sensor radius relative to the original
            head radius.
        figure_size_cm: Figure width and height in centimeters.
        show_colorbar: Whether to overlay a rank colorbar.
        colorbar_position: Relative colorbar position as
            ``(left, bottom, width, height)``.
        colorbar_label_size: Font size of colorbar ticks and title.
        unranked_colorbar_label: Label of the unranked category.
        show: Whether to display the generated figure.

    Raises:
        FileNotFoundError: The custom montage file is missing.
        ValueError: Plot settings, ranking data, or electrode names
            are invalid.
        RuntimeError: MNE sensor markers or the head outline are missing.
    """
    # Validate group size before creating intervals from rank data.
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, int)
        or group_size < 1
    ):
        raise ValueError("group_size must be a positive integer.")

    # Require a positive electrode marker area.
    if point_size <= 0:
        raise ValueError("point_size must be greater than 0.")

    # Require a positive font size for electrode names.
    if label_size <= 0:
        raise ValueError("label_size must be greater than 0.")

    # Require a positive title font size.
    if title_size <= 0:
        raise ValueError("title_size must be greater than 0.")

    # Require a positive head outline scale.
    if head_scale <= 0:
        raise ValueError("head_scale must be greater than 0.")

    # Require a positive sensor coordinate scale.
    if electrode_scale <= 0:
        raise ValueError("electrode_scale must be greater than 0.")

    # Figure dimensions must contain two positive numbers.
    if (
        len(figure_size_cm) != 2
        or any(length <= 0 for length in figure_size_cm)
    ):
        raise ValueError(
            "figure_size_cm must contain two positive numbers."
        )

    # Require a positive font size for colorbar text.
    if colorbar_label_size <= 0:
        raise ValueError(
            "colorbar_label_size must be greater than 0."
        )

    # The unranked label cannot be empty after stripping spaces.
    if not str(unranked_colorbar_label).strip():
        raise ValueError(
            "unranked_colorbar_label cannot be empty."
        )


    # Marker edges and head outlines can have zero, but not negative, width.
    if montage_linewidth < 0:
        raise ValueError(
            "montage_linewidth cannot be negative."
        )

    # Validate ranks and canonicalize electrode names.
    ranked = _normalise_rank_table(
        rank_df,
        rank_column=rank_column,
        channel_column=channel_column,
    )

    # Form intervals through the actual maximum; the last may be short.
    rank_intervals = _make_rank_intervals(
        int(ranked[rank_column].max()),
        group_size,
    )
    rank_colors = _resolve_rank_colors(
        cmap_name,
        rank_intervals=rank_intervals,
    )

    # Map canonical electrode names to ranks.
    rank_by_channel = dict(
        zip(
            ranked[channel_column],
            ranked[rank_column],
            strict=True,
        )
    )

    # Print the final Step2 electrode ranking to the console.
    print("=" * 65)
    print("Step2 final electrode ranking")
    print("=" * 65)
    for _, row in ranked.iterrows():
        print(
            f"Rank {int(row[rank_column]):02d} "
            f"| {row[channel_column]}"
        )
    print("=" * 65)

    # Load a standard or custom montage and check electrode coverage.
    montage = _load_montage(
        montage_name=montage_name,
        montage_path=montage_path,
    )

    # Build EEG electrode information in CHANNELS order.
    info = mne.create_info(
        CHANNELS,
        sfreq=1000.0,
        ch_types="eeg",
    )

    # Attach montage coordinates; report missing electrodes.
    info.set_montage(
        montage,
        match_case=True,
        on_missing="raise",
    )

    # Color ranked electrodes by their rank interval.
    # Use unranked_color for electrodes absent from the ranking table.
    channel_colors = [
        _color_for_rank(
            rank_by_channel[channel],
            rank_colors=rank_colors,
            rank_intervals=rank_intervals,
        )
        if channel in rank_by_channel
        else unranked_color
        for channel in CHANNELS
    ]

    # Place each electrode in its own group to assign its own color.
    channel_groups = [
        [index]
        for index in range(len(CHANNELS))
    ]

    # Build a discrete colormap for MNE's initial plot.
    colormap = ListedColormap(channel_colors)

    # Create a white, fixed-size canvas using centimeter dimensions.
    figure = plt.figure(
        figsize=(
            cm_to_inch(figure_size_cm[0]),
            cm_to_inch(figure_size_cm[1]),
        ),
        facecolor="white",
    )

    # Montage axes are positioned manually, so disable auto layout.
    # Override the global setting to keep tight layout disabled.
    with plt.rc_context({
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
    }):
        figure.set_layout_engine(None)

    # Fill the canvas with axes without changing their position.
    axes = figure.add_axes([0.0, 0.0, 1.0, 1.0])

    # Draw the head and all EEG electrodes without name labels yet.
    mne.viz.plot_sensors(
        info,
        kind="topomap",
        ch_type="eeg",
        show_names=False,
        ch_groups=channel_groups,
        cmap=colormap,
        pointsize=point_size,
        linewidth=montage_linewidth,
        to_sphere=True,
        sphere=sphere,
        axes=axes,
        show=False,
    )

    # Find the sensor scatter collection generated by MNE.
    sensor_collection = _find_sensor_collection(
        axes,
        len(CHANNELS),
    )

    # Explicitly apply the desired RGB fill color to each sensor.
    sensor_collection.set_facecolors(channel_colors)

    # Set a common edge color and line width for all markers.
    sensor_collection.set_edgecolors(sensor_edge_color)
    sensor_collection.set_linewidths(montage_linewidth)

    # Get the original two-dimensional sensor coordinates from MNE.
    sensor_xy = np.asarray(
        sensor_collection.get_offsets(),
        dtype=float,
    )

    # Get the original center and radius of the head circle.
    head_center, base_head_radius = _get_head_geometry(axes)

    # Scale the full sensor layout relative to the original head radius.
    sensor_xy, scale = _scale_sensors(
        sensor_xy,
        center=head_center,
        head_radius=base_head_radius,
        electrode_scale=float(electrode_scale),
    )

    # Store scaled positions in the sensor scatter collection.
    sensor_collection.set_offsets(sensor_xy)

    # Scale the head circle, nose, and ears separately.
    _scale_head_outline(
        axes,
        center=head_center,
        head_scale=float(head_scale),
    )

    # Apply one line width to all head outline lines.
    for line in axes.lines:
        line.set_linewidth(montage_linewidth)

    # Print the actual two-dimensional sensor scale factor.
    print(f"2-D electrode scale factor: {scale:.4f}")

    # Offset electrode labels upward from their centers, in points.
    label_offset_pt = np.sqrt(point_size) / 2

    # Add each label at its corresponding scaled sensor position.
    for channel, (x, y) in zip(
        info.ch_names,
        sensor_xy,
        strict=True,
    ):
        axes.annotate(
            channel,
            xy=(x, y),
            xytext=(0, label_offset_pt),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=label_size,
            color="black",
            zorder=5,
            clip_on=False,
        )

    # Keep x and y units equal while retaining the full-canvas axes.
    axes.set_aspect("equal", adjustable="datalim")

    # Set figure and montage axes backgrounds to white.
    figure.patch.set_facecolor("white")
    axes.set_facecolor("white")

    # Add a title at the top only when it is nonempty.
    if title:
        figure.text(
            0.5,
            0.985,
            title,
            ha="center",
            va="top",
            fontsize=title_size,
            family="DejaVu Sans",
            color="black",
            zorder=100,
        )

    # Overlay the optional rank colorbar on separate axes.
    if show_colorbar:
        _add_rank_colorbar(
            figure,
            rank_colors=rank_colors,
            rank_intervals=rank_intervals,
            position=colorbar_position,
            label_size=colorbar_label_size,
            unranked_label=str(
                unranked_colorbar_label
            ).strip(),
            unranked_color=unranked_color,
        )

    # Normalize the output path and create its directory.
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Disable auto layout while saving to preserve fixed axes positions.
    with plt.rc_context({
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
    }):
        figure.savefig(
            output_path,
            facecolor="white",
            transparent=False,
        )

    # Print the absolute output path to confirm the save location.
    print(f"Saved: {output_path.resolve()}")

    # Show or close the figure according to the call settings.
    if show:
        plt.show()
    else:
        plt.close(figure)


#%% 9. Discover conditions and generate all plots

if CONDITION_NAMES is None:
    conditions_to_plot = discover_condition_names(LOSO_DIR)
else:
    conditions_to_plot = [
        str(condition).strip()
        for condition in CONDITION_NAMES
        if str(condition).strip()
    ]

    if not conditions_to_plot:
        raise ValueError("CONDITION_NAMES cannot be empty.")

print("Conditions to plot:", conditions_to_plot)

for condition_name in conditions_to_plot:

    print("\n" + "=" * 78)
    print(f"Plotting condition: {condition_name}")


    # BAC and Kappa share two group result tables for this condition.
    (
        condition_group_df,
        condition_random_group_test_df,
    ) = load_condition_plotting_data(
        condition_name,
        loso_dir=LOSO_DIR,
    )

    # Collect common data sources and styling for both figures.
    common_plot_kwargs = dict(
        selected_group_summary=condition_group_df,
        random_group_test=condition_random_group_test_df,
        xlabel="Number of electrodes",
        selected_mean_color="tab:orange",
        random_mean_color="tab:blue",
        random_interval_color="tab:blue",
        chance_label="Chance level",
        show_selected_interval=False,
        reference_line_label="All electrodes",
        significance_marker=r"$*$",
        figure_size_cm=(6, 5),
        legend_bbox_to_anchor=(1.0, 0.12),
        legend_fontsize=6.0,
        legend_frame_linewidth=0.5,
    )

    # Plot BAC using the class count in Config.event_id for chance.
    plot_selected_vs_random_baseline(
        selected_mean_column="bac_mean",
        selected_ci_low_column="bac_ci_low",
        selected_ci_high_column="bac_ci_high",
        random_mean_column="random_group_bac_mean",
        random_q_low_column="random_group_bac_q_low",
        random_q_high_column="random_group_bac_q_high",
        output_path=(
            LOSO_FIGURES_DIR / f"{condition_name}_BAC_TopK_vs_random_K"
        ),
        ylabel="Balanced accuracy",
        chance_level=CHANCE_LEVEL,
        reference_line=get_all_electrode_metric(
            condition_group_df,
            metric_column="bac_mean",
        ),
        significance_column="bac_group_fdr_reject",
        significance_y=0.575,
        ylim=(0.16, 0.62),
        ytick_step=0.05,
        **common_plot_kwargs,
    )

    # Plot Kappa with a fixed zero chance baseline.
    plot_selected_vs_random_baseline(
        selected_mean_column="cohen_kappa_mean",
        selected_ci_low_column="cohen_kappa_ci_low",
        selected_ci_high_column="cohen_kappa_ci_high",
        random_mean_column="random_group_cohen_kappa_mean",
        random_q_low_column="random_group_cohen_kappa_q_low",
        random_q_high_column="random_group_cohen_kappa_q_high",
        output_path=(
            LOSO_FIGURES_DIR / f"{condition_name}_BCIKappa_TopK_vs_random_K"
        ),
        ylabel="Cohen's Kappa",
        chance_level=0.0,
        reference_line=get_all_electrode_metric(
            condition_group_df,
            metric_column="cohen_kappa_mean",
        ),
        significance_column="cohen_kappa_group_fdr_reject",
        significance_y=0.5,
        ylim=(-0.005, 0.55),
        **common_plot_kwargs,
    )


    # Find and load the Step2 group ranking for this condition.
    rank_file = RANKING_DIR / RANK_FTEMPLATE.format(
        condition_name=condition_name
    )
    rank_df = load_group_rank_data(
        rank_file,
        rank_column=RANK_COLUMN,
        channel_column=CHANNEL_COLUMN,
    )

    # Build the montage output path for this condition.
    montage_output_path = (
        MONTAGE_FIGURES_DIR
        / f"{condition_name}_Group_Electrode_Importance_Montage"
    )

    # Plot electrode importance directly from the group ranks.
    plot_group_electrode_importance_montage(
        rank_df,
        output_path=montage_output_path,
        unranked_color="white",
        sensor_edge_color="dimgray",
        rank_column=RANK_COLUMN,
        channel_column=CHANNEL_COLUMN,
        group_size=RANK_GROUP_SIZE,
        point_size=30,
        label_size=4,
        montage_name=MONTAGE_NAME,
        montage_path=MONTAGE_PATH,
        sphere="eeglab",
        cmap_name="viridis",
        montage_linewidth=0.8,
        head_scale=1.2,
        electrode_scale=1.15,
        figure_size_cm=(6, 6),
        show_colorbar=False,
        show=SHOW_FIGURES,
    )

    # Read the maximum rank for the separate colorbar.
    max_rank = int(rank_df[RANK_COLUMN].max())
    colorbar_blocks = len(_make_rank_intervals(max_rank, RANK_GROUP_SIZE)) + 1
    colorbar_height_cm = min(1.2, 0.20 * colorbar_blocks)
    colorbar_name = f"{condition_name}_Rank_Colorbar"

    save_rank_colorbar(
        MONTAGE_FIGURES_DIR / colorbar_name,
        max_rank=max_rank,
        unranked_color="white",
        group_size=RANK_GROUP_SIZE,
        cmap_name="viridis",
        font_size=4.5,
        figure_size_cm=(1, colorbar_height_cm + 0.2),
        bar_size_cm=(0.3, colorbar_height_cm),
        bar_origin_cm=(0.03, 0.04),  # Left and bottom figure margins.
    )




print("\nAll Step2/Step3 result plots are complete.")
