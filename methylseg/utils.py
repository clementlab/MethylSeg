"""Plotting and utility helpers shared across the public methylseg workflow."""

from enum import Enum
from itertools import permutations

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Optional, Tuple

from matplotlib import pyplot as plt
from numba import njit


from .helper_classes import MethylationStates, SampleInfo


def get_biological_state_colors(
    cmap_name: str = "viridis",
    state_colors: dict | None = None,
):
    """
    Return a fixed biological-state palette keyed by the canonical enum values.

    Parameters
    ----------
    cmap_name
        Backward-compatible placeholder colormap name. The returned biological
        palette is fixed regardless of this value.
    state_colors
        Optional mapping of biological state names or values to override
        colors.

    Returns
    -------
    tuple
        ``(cmap, norm, state_colors_rgba, state_colors_hex)`` for consistent
        matplotlib and Plotly coloring of the canonical states.
    """
    del cmap_name
    state_values = [state.value for state in MethylationStates]
    state_color_lookup = resolve_state_color_lookup(state_colors=state_colors)
    state_colors_rgba = {
        state.value: mcolors.to_rgba(state_color_lookup[state.name])
        for state in MethylationStates
    }
    state_colors_hex = {
        state.value: state_color_lookup[state.name]
        for state in MethylationStates
    }
    cmap = mcolors.ListedColormap(
        [state_colors_rgba[state_value] for state_value in state_values]
    )
    boundaries = np.arange(min(state_values) - 0.5, max(state_values) + 1.5, 1)
    norm = mcolors.BoundaryNorm(boundaries, cmap.N)
    return cmap, norm, state_colors_rgba, state_colors_hex


def get_present_biological_states(labels) -> list[int]:
    """
    Return the canonical biological states present in a label array.

    Parameters
    ----------
    labels
        Array-like of methylation state labels or numeric state codes.

    Returns
    -------
    list of int
        Sorted canonical state values present in ``labels``.
    """
    labels_numeric = MethylationStates.convert_to_numeric(labels)
    valid_state_values = {state.value for state in MethylationStates}
    return [
        int(state_value)
        for state_value in sorted(np.unique(labels_numeric))
        if int(state_value) in valid_state_values
    ]


def normalize_state_label(value) -> str | None:
    """
    Normalize a methylation state label into a display-friendly string.

    Parameters
    ----------
    value
        Raw state label, enum member, numeric code, or string-like value to
        normalize.

    Returns
    -------
    str or None
        Canonical state name when recognized, a stripped fallback string for
        unknown values, or ``None`` for empty and null-like inputs.
    """
    if pd.isna(value):
        return None
    if isinstance(value, MethylationStates):
        return value.name
    if isinstance(value, Enum):
        return str(value.name)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if stripped in MethylationStates.__members__:
            return stripped
        try:
            return MethylationStates(int(stripped)).name
        except (TypeError, ValueError):
            return stripped
    if isinstance(value, (int, np.integer)):
        try:
            return MethylationStates(int(value)).name
        except ValueError:
            return str(int(value))
    return str(value)

DEFAULT_BIOLOGICAL_STATE_COLORS = {
    MethylationStates.LOW.name: "#440154",
    MethylationStates.PMD.name: "#31688E",
    MethylationStates.INTERMEDIATE.name: "#35B779",
    MethylationStates.HIGH.name: "#FDE725",
}


def resolve_state_color_lookup(*, state_colors: dict | None = None) -> dict[str, str]:
    """
    Merge biological-state color overrides with the package defaults.

    Parameters
    ----------
    state_colors
        Optional mapping of state labels to colors. Keys are normalized with
        ``normalize_state_label`` and values are converted to hex.

    Returns
    -------
    dict of str to str
        Hex color lookup keyed by canonical biological state name.
    """
    color_lookup = DEFAULT_BIOLOGICAL_STATE_COLORS.copy()
    if not state_colors:
        return color_lookup

    for key, color in state_colors.items():
        label = normalize_state_label(key)
        if label is None:
            continue
        color_lookup[str(label)] = mcolors.to_hex(color)
    return color_lookup


def build_region_overlay_df(
    *,
    region_start: int,
    region_end: int,
    region_chrom: str,
    label: str = "Selected region",
) -> pd.DataFrame:
    """
    Build a one-row overlay table describing a highlighted genomic interval.

    Parameters
    ----------
    region_start
        Start coordinate of the highlighted region.
    region_end
        End coordinate of the highlighted region.
    region_chrom
        Chromosome label for the highlighted region.
    label
        Region label written into the returned ``state`` column.

    Returns
    -------
    pandas.DataFrame
        Single-row overlay table with ``CpG_chrm``, ``start``, ``end``, and
        ``state`` columns.
    """
    resolved_region_start = int(region_start)
    resolved_region_end = int(region_end)
    if resolved_region_end < resolved_region_start:
        raise ValueError("region_end must be greater than or equal to region_start.")

    return pd.DataFrame(
        [
            {
                "CpG_chrm": str(region_chrom),
                "start": resolved_region_start,
                "end": resolved_region_end,
                "state": str(label),
            }
        ]
    )


def resolve_region_overlay_df(
    *,
    overlay_regions_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, str]:
    """
    Normalize explicit region overlays for plotting helpers.

    Parameters
    ----------
    overlay_regions_df
        Optional region table to copy and pass through to plotting helpers.

    Returns
    -------
    tuple
        ``(overlay_df, overlay_label_col)`` where ``overlay_label_col`` is the
        region label column name used by downstream plotting code.
    """
    if overlay_regions_df is not None:
        return overlay_regions_df.copy(), "state"
    return None, "state"


def resolve_overlay_plot_args(
    *,
    color_pmd_only: bool = False,
    color_regions_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, str]:
    """
    Normalize convenience plotting options into overlay arguments.

    Parameters
    ----------
    color_pmd_only
        If ``True``, request highlight-style coloring for the supplied overlay
        regions.
    color_regions_df
        Optional region table used for plot overlays.

    Returns
    -------
    tuple
        ``(overlay_regions_df, overlay_style)`` for downstream plotting
        helpers.
    """
    overlay_style = "highlight" if bool(color_pmd_only) else "state"
    return color_regions_df, overlay_style


def annotate_plot_df_with_regions(
    df_plot: pd.DataFrame,
    regions_df: pd.DataFrame,
    *,
    chrom_col: str,
    pos_col: str,
    overlay_style: str = "state",
    region_label_col: str = "state",
    state_colors: dict | None = None,
) -> tuple[pd.DataFrame, str, dict[str, str], dict[str, list[str]], str, str]:
    """
    Annotate a plotting table with colors derived from overlapping regions.

    Parameters
    ----------
    df_plot
        Probe-level table that will be plotted.
    regions_df
        Region table containing chromosome, interval, and label columns.
    chrom_col
        Column in ``df_plot`` containing chromosome labels.
    pos_col
        Column in ``df_plot`` containing genomic positions to test against the
        overlay intervals.
    overlay_style
        Overlay mode, either ``"state"`` for region-state coloring or
        ``"highlight"`` for selected-versus-outside coloring.
    region_label_col
        Column in ``regions_df`` whose values should control region colors.
    state_colors
        Optional biological-state color overrides.

    Returns
    -------
    tuple
        ``(plot_df, color_col, color_map, category_orders, color_label,
        legend_title)`` ready for Plotly scatter construction.
    """
    plot_df = df_plot.copy()
    outside_region_color = "#7E7E7E"
    highlight_color = "#d62728"

    if overlay_style not in {"state", "highlight"}:
        raise ValueError(
            "overlay_style must be either 'state' or 'highlight'. "
            f"Received: {overlay_style!r}"
        )

    plot_df["__region_color__"] = (
        "Outside region" if overlay_style == "highlight" else "Outside regions"
    )

    if regions_df is None or regions_df.empty:
        if overlay_style == "highlight":
            return (
                plot_df,
                "__region_color__",
                {
                    "Selected region": highlight_color,
                    "Outside region": outside_region_color,
                },
                {"__region_color__": ["Selected region", "Outside region"]},
                "Highlighted region",
                "Highlighted region",
            )
        return (
            plot_df,
            "__region_color__",
            {"Outside regions": outside_region_color},
            {"__region_color__": ["Outside regions"]},
            "Region state",
            "Region state",
        )

    required_cols = {"CpG_chrm", "start", "end", region_label_col}
    missing_cols = required_cols - set(regions_df.columns)
    if missing_cols:
        raise ValueError(
            "regions_df is missing required columns for coloring: "
            f"{sorted(missing_cols)}"
        )

    _, _, _, state_colors_hex = get_biological_state_colors(state_colors=state_colors)
    state_color_map = {
        state.name: state_colors_hex[state.value] for state in MethylationStates
    }
    region_df = regions_df.copy()
    region_df["CpG_chrm"] = region_df["CpG_chrm"].astype(str)
    region_df["start"] = pd.to_numeric(region_df["start"], errors="raise").astype(int)
    region_df["end"] = pd.to_numeric(region_df["end"], errors="raise").astype(int)
    region_df[region_label_col] = region_df[region_label_col].apply(
        normalize_state_label
    )
    region_df = region_df.sort_values(["CpG_chrm", "start", "end"]).reset_index(
        drop=True
    )

    for chrom, chrom_regions in region_df.groupby("CpG_chrm", sort=False):
        chrom_mask = plot_df[chrom_col].astype(str) == str(chrom)
        if not chrom_mask.any():
            continue
        chrom_indices = plot_df.index[chrom_mask].to_numpy()
        chrom_positions = plot_df.loc[chrom_mask, pos_col].to_numpy(dtype=np.int64)

        for region in chrom_regions.itertuples(index=False):
            region_mask = (chrom_positions >= int(region.start)) & (
                chrom_positions < int(region.end)
            )
            if not region_mask.any():
                continue
            if overlay_style == "highlight":
                color_label = "Selected region"
            else:
                color_label = normalize_state_label(getattr(region, region_label_col))
                if color_label is None:
                    color_label = "Region"
            plot_df.loc[chrom_indices[region_mask], "__region_color__"] = color_label

    if overlay_style == "highlight":
        return (
            plot_df,
            "__region_color__",
            {
                "Selected region": highlight_color,
                "Outside region": outside_region_color,
            },
            {"__region_color__": ["Selected region", "Outside region"]},
            "Highlighted region",
            "Highlighted region",
        )

    present_labels = plot_df["__region_color__"].dropna().astype(str).unique().tolist()
    ordered_labels = [
        state.name for state in MethylationStates if state.name in present_labels
    ]
    if "Outside regions" in present_labels:
        ordered_labels.append("Outside regions")
    for label in present_labels:
        if label not in ordered_labels:
            ordered_labels.append(label)

    color_map = {
        label: state_color_map.get(label, "#9e9e9e") for label in ordered_labels
    }
    color_map["Outside regions"] = outside_region_color
    return (
        plot_df,
        "__region_color__",
        color_map,
        {"__region_color__": ordered_labels},
        "Region state",
        "Region state",
    )


def plot_state_labels(
    *,
    df_plot: pd.DataFrame,
    sample_info: SampleInfo | None,
    sample_info_removed: pd.DataFrame | None,
    chrom: str | None,
    out_dir: str | None,
    label_col: str,
    overlay_regions_df: pd.DataFrame | None = None,
    overlay_style: str = "state",
    region_start: int | None = None,
    region_end: int | None = None,
    x_col: str = "CpG_beg",
    y_col: str = "beta",
    label_title: str | None = None,
    show_plot: bool = True,
    max_points: int = 120_000,
    state_colors: dict | None = None,
) -> object | None:
    """Render prepared state labels with consistent overlays and view controls.

    This internal helper keeps state-label preparation in the component that
    owns the labels while sharing the interactive rendering behavior.
    """
    overlay_regions_df, resolved_overlay_style = resolve_region_overlay_df(
        overlay_regions_df=overlay_regions_df,
    )
    return plot_interactive_beta_scatter(
        df_plot=df_plot,
        sample_info=sample_info,
        sample_info_removed=sample_info_removed,
        chrom=chrom,
        out_dir=out_dir,
        label_col=label_col,
        x_col=x_col,
        y_col=y_col,
        label_title=label_title,
        show_plot=show_plot,
        max_points=max_points,
        overlay_regions_df=overlay_regions_df,
        overlay_style=(
            resolved_overlay_style if overlay_regions_df is not None else overlay_style
        ),
        state_colors=state_colors,
        region_start=region_start,
        region_end=region_end,
    )


def plot_interactive_beta_scatter(
    *,
    df_plot: pd.DataFrame,
    sample_info: SampleInfo | None,
    sample_info_removed: pd.DataFrame | None,
    chrom: str | None,
    out_dir: str | None,
    label_col: str,
    x_col: str = "CpG_beg",
    y_col: str = "beta",
    label_title: str | None = None,
    show_plot: bool = True,
    max_points: int = 120_000,
    overlay_regions_df: pd.DataFrame | None = None,
    overlay_style: str = "state",
    overlay_label_col: str = "state",
    state_colors: dict | None = None,
    region_start: int | None = None,
    region_end: int | None = None,
) -> object | None:
    """
    Create an interactive beta scatter plot.

    Parameters
    ----------
    df_plot
        Probe-level table containing the plotted methylation values and labels.
    sample_info
        Optional sample metadata used in the plot title.
    sample_info_removed
        Optional table of removed CpGs to draw as a separate background layer.
    chrom
        Optional chromosome restriction for both retained and removed probes.
    out_dir
        Optional directory where the HTML plot should be written.
    label_col
        Column in ``df_plot`` containing the main point labels when no overlay
        table is provided.
    x_col
        Column used for the x-axis.
    y_col
        Column used for the y-axis.
    label_title
        Optional legend and plot-title label override.
    show_plot
        If ``True``, display the figure immediately.
    max_points
        Maximum total retained plus removed points to render before
        downsampling.
    overlay_regions_df
        Optional region table used to recolor points by overlapping regions.
    overlay_style
        Overlay mode, either ``"state"`` or ``"highlight"``.
    overlay_label_col
        Column in ``overlay_regions_df`` that supplies overlay labels.
    state_colors
        Optional biological-state color overrides.
    region_start
        Optional region start coordinate for x-axis zooming.
    region_end
        Optional region end coordinate for x-axis zooming.

    Returns
    -------
    object or None
        Plotly figure object, or ``None`` when no data remain after filtering.
    """
    df_plot = df_plot.copy()
    df_plot = df_plot.loc[:, ~df_plot.columns.duplicated()]
    removed_plot = None

    if sample_info_removed is not None:
        removed_plot = sample_info_removed.copy()
        removed_plot = removed_plot.loc[:, ~removed_plot.columns.duplicated()]

    if chrom is not None and "CpG_chrm" in df_plot.columns:
        df_plot = df_plot[df_plot["CpG_chrm"] == chrom]
        if removed_plot is not None and "CpG_chrm" in removed_plot.columns:
            removed_plot = removed_plot[removed_plot["CpG_chrm"] == chrom]

    if df_plot.empty:
        print("[INFO] No data to plot.")
        return None

    df_plot = df_plot.sort_values(x_col).reset_index(drop=True)

    if removed_plot is not None and not removed_plot.empty:
        required_removed_cols = {"CpG_chrm", x_col, "beta"}
        missing_removed_cols = required_removed_cols - set(removed_plot.columns)
        if missing_removed_cols:
            raise ValueError(
                "sample_info_removed is missing required columns: "
                f"{sorted(missing_removed_cols)}"
            )
        removed_plot = removed_plot.sort_values(x_col).reset_index(drop=True)

    retained_n = len(df_plot)
    removed_n = 0 if removed_plot is None else len(removed_plot)
    total_n = retained_n + removed_n
    downsampled = total_n > max_points

    if downsampled:
        rng = np.random.default_rng(42)

        if removed_n == 0:
            retained_keep = max_points
            removed_keep = 0
        else:
            retained_keep = int(round(max_points * retained_n / total_n))
            retained_keep = max(1, min(retained_keep, retained_n))
            removed_keep = max_points - retained_keep
            removed_keep = min(removed_keep, removed_n)

            leftover = max_points - (retained_keep + removed_keep)
            if leftover > 0:
                retained_room = retained_n - retained_keep
                retained_add = min(leftover, retained_room)
                retained_keep += retained_add
                leftover -= retained_add

            if leftover > 0:
                removed_room = removed_n - removed_keep
                removed_add = min(leftover, removed_room)
                removed_keep += removed_add

        if retained_n > retained_keep:
            keep_idx = np.sort(
                rng.choice(retained_n, size=retained_keep, replace=False)
            )
            df_plot = df_plot.iloc[keep_idx].reset_index(drop=True)

        if removed_plot is not None and removed_n > removed_keep:
            keep_idx = np.sort(rng.choice(removed_n, size=removed_keep, replace=False))
            removed_plot = removed_plot.iloc[keep_idx].reset_index(drop=True)

    if overlay_regions_df is not None:
        (
            df_plot,
            plot_color_col,
            color_map,
            category_orders,
            color_label,
            legend_title,
        ) = annotate_plot_df_with_regions(
            df_plot=df_plot,
            regions_df=overlay_regions_df,
            chrom_col="CpG_chrm",
            pos_col=x_col,
            overlay_style=overlay_style,
            region_label_col=overlay_label_col,
            state_colors=state_colors,
        )
    else:
        if label_col not in df_plot.columns:
            raise ValueError(
                f"Label column '{label_col}' not found in plotting DataFrame."
            )
        plot_color_col = "__plot_label__"
        df_plot[plot_color_col] = df_plot[label_col].apply(normalize_state_label)
        if df_plot[plot_color_col].isna().any():
            raise ValueError(
                f"Label column '{label_col}' contains empty values that cannot be plotted."
            )

        _, _, _, state_colors_hex = get_biological_state_colors(state_colors=state_colors)
        ordered_state_names = [
            state.name
            for state in MethylationStates
            if state.name in set(df_plot[plot_color_col].tolist())
        ]
        for label_name in df_plot[plot_color_col].tolist():
            if label_name not in ordered_state_names:
                ordered_state_names.append(label_name)

        color_map = {
            state.name: state_colors_hex[state.value] for state in MethylationStates
        }
        for label_name in ordered_state_names:
            color_map.setdefault(label_name, "#9e9e9e")
        category_orders = {plot_color_col: ordered_state_names}
        color_label = label_title if label_title is not None else label_col
        legend_title = label_title if label_title is not None else "State"

    title_parts = []
    if sample_info is not None:
        title_parts.append(str(sample_info.sample_id))
    if chrom is not None:
        title_parts.append(str(chrom))
    title_prefix = " ".join(title_parts) if title_parts else "Sample"
    plot_title = label_title if label_title is not None else label_col

    scatter_kwargs = {
        "data_frame": df_plot,
        "x": x_col,
        "y": y_col,
        "color": plot_color_col,
        "color_discrete_map": color_map,
        "labels": {
            x_col: "Genomic Position",
            y_col: "Methylation (beta)",
            plot_color_col: color_label,
        },
        "title": (
            f"{title_prefix}: Methylation Beta by {plot_title} "
            f"({'downsampled' if downsampled else 'full'})"
        ),
    }
    if category_orders is not None:
        scatter_kwargs["category_orders"] = category_orders

    fig = px.scatter(**scatter_kwargs)
    fig.update_traces(marker=dict(size=6, opacity=0.8))

    if removed_plot is not None and not removed_plot.empty:
        fig.add_trace(
            go.Scattergl(
                x=removed_plot[x_col],
                y=removed_plot[y_col],
                mode="markers",
                name="Removed CpGs",
                marker=dict(size=6, color="#d3d3d3", opacity=0.35),
                hovertemplate=(
                    "status: removed<br>"
                    "pos: %{x}<br>"
                    "beta: %{y:.3f}<extra></extra>"
                ),
            )
        )
        fig.data = (fig.data[-1],) + fig.data[:-1]

    fig.update_layout(
        legend_title_text=legend_title,
        plot_bgcolor="#f2f2f2",
        paper_bgcolor="white",
    )

    region_requested = any(value is not None for value in (region_start, region_end))
    if region_requested:
        if region_start is None or region_end is None:
            raise ValueError(
                "region_start and region_end must both be provided when "
                "requesting region zoom."
            )
        if chrom is None:
            raise ValueError(
                "chrom must be provided when requesting region zoom."
            )

        resolved_region_start = int(region_start)
        resolved_region_end = int(region_end)
        flank_bp = max(
            1000,
            int(np.ceil(max(resolved_region_end - resolved_region_start, 1) * 0.1)),
        )
        fig.update_xaxes(
            range=[
                resolved_region_start - flank_bp,
                resolved_region_end + flank_bp,
            ]
        )

    if show_plot:
        fig.show(renderer="notebook")

    if out_dir is not None:
        suffix = ""
        if overlay_regions_df is not None:
            suffix += f"_{overlay_style}_overlay"
        fig.write_html(f"{out_dir}/interactive_beta_by_{label_col}{suffix}.html")

    return fig

WINDOW_FEATURE_SUFFIXES = (
    "avg_meth",
    "std",
    "high_pct",
    "int_pct",
    "low_pct",
    "n_cpg",
    "cpg_density",
)


@njit
def _masked_bp_before(x, mask_starts, mask_ends, mask_cumlen):
    # Masks are sorted, merged, half-open; count masked bp strictly below x.
    lo = 0
    hi = len(mask_ends)
    while lo < hi:
        mid = (lo + hi) // 2
        if mask_ends[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    total = mask_cumlen[lo]
    if lo < len(mask_starts) and mask_starts[lo] < x:
        total += x - mask_starts[lo]
    return total


@njit
def compute_effective_window_bp(
    positions,
    window_sizes,
    span_start,
    span_end,
    mask_starts,
    mask_ends,
):
    """
    Return the usable bp of every CpG-centred window.

    Parameters
    ----------
    positions
        Sorted genomic positions for the CpGs being summarized.
    window_sizes
        Window sizes, in base pairs.
    span_start, span_end
        Half-open chromosome bounds that windows are clipped to.
    mask_starts, mask_ends
        Sorted, merged, half-open intervals removed from each window, such as
        centromeres, telomeres, and large unobserved CpG gaps.

    Returns
    -------
    numpy.ndarray
        ``(n_cpg, n_windows)`` matrix of usable window lengths in bp.
    """
    n = len(positions)
    n_windows = len(window_sizes)
    n_masks = len(mask_starts)
    mask_cumlen = np.zeros(n_masks + 1, dtype=np.int64)
    for k in range(n_masks):
        mask_cumlen[k + 1] = mask_cumlen[k] + (mask_ends[k] - mask_starts[k])

    effective = np.zeros((n, n_windows))
    for w in range(n_windows):
        half = window_sizes[w] // 2
        for i in range(n):
            # Matches the inclusive [center - half, center + half] window
            # used by build_emission_matrix_numba.
            lo = max(positions[i] - half, span_start)
            hi = min(positions[i] + half + 1, span_end)
            if hi <= lo:
                continue
            masked = _masked_bp_before(
                hi, mask_starts, mask_ends, mask_cumlen
            ) - _masked_bp_before(lo, mask_starts, mask_ends, mask_cumlen)
            effective[i, w] = hi - lo - masked
    return effective


@njit
def build_emission_matrix_numba(
    positions,
    betas,
    window_sizes,
    int_low_cutoff,
    int_high_cutoff,
    high_cutoff,
    effective_bp,
):
    """
    Build per-CpG emission features for one ordered probe sequence.

    Parameters
    ----------
    positions
        Sorted genomic positions for the CpGs being summarized.
    betas
        Beta values aligned to ``positions``.
    window_sizes
        Window sizes, in base pairs, used for local neighborhood summaries.
    int_low_cutoff
        Lower beta threshold for the intermediate-state proportion.
    int_high_cutoff
        Upper beta threshold for the intermediate-state proportion.
    high_cutoff
        Lower beta threshold for the high-state proportion.
    effective_bp
        ``(n_cpg, n_windows)`` usable window lengths from
        ``compute_effective_window_bp``, used as the CpG-density denominator.

    Returns
    -------
    numpy.ndarray
        Emission matrix with raw beta values plus per-window summary features
        ordered as ``WINDOW_FEATURE_SUFFIXES``. ``cpg_density`` is CpGs per kb
        of usable window, with the span floored at 2 bp per counted CpG.
    """
    n = len(betas)
    n_windows = len(window_sizes)

    # Precompute masks
    low_mask = betas < int_low_cutoff
    int_mask = (betas >= int_low_cutoff) & (betas <= int_high_cutoff)
    high_mask = betas > high_cutoff

    beta_cumsum = np.cumsum(betas)
    beta_sq_cumsum = np.cumsum(betas * betas)
    low_cumsum = np.cumsum(low_mask.astype(np.int64))
    int_cumsum = np.cumsum(int_mask.astype(np.int64))
    high_cumsum = np.cumsum(high_mask.astype(np.int64))

    # 1 beta + 7 features per window
    n_features = 1 + 7 * n_windows
    X = np.zeros((n, n_features))

    # First column = raw beta
    X[:, 0] = betas

    feature_col = 1

    for w in range(n_windows):
        window_size = window_sizes[w]

        avg = np.zeros(n)
        std = np.zeros(n)
        high_pct = np.zeros(n)
        int_pct = np.zeros(n)
        low_pct = np.zeros(n)
        n_cpg = np.zeros(n)
        cpg_density = np.zeros(n)

        left = 0
        right = 0

        for i in range(n):

            center = positions[i]
            w_start = center - window_size // 2
            w_end = center + window_size // 2

            while left < n and positions[left] < w_start:
                left += 1

            while right + 1 < n and positions[right + 1] <= w_end:
                right += 1

            count = right - left + 1
            if count <= 0:
                continue

            if left == 0:
                sum_beta = beta_cumsum[right]
                sum_sq = beta_sq_cumsum[right]
                sum_low = low_cumsum[right]
                sum_int = int_cumsum[right]
                sum_high = high_cumsum[right]
            else:
                sum_beta = beta_cumsum[right] - beta_cumsum[left - 1]
                sum_sq = beta_sq_cumsum[right] - beta_sq_cumsum[left - 1]
                sum_low = low_cumsum[right] - low_cumsum[left - 1]
                sum_int = int_cumsum[right] - int_cumsum[left - 1]
                sum_high = high_cumsum[right] - high_cumsum[left - 1]

            mean = sum_beta / count
            var = (sum_sq / count) - mean * mean
            if var < 0.0:
                var = 0.0

            avg[i] = mean
            std[i] = np.sqrt(var)
            high_pct[i] = sum_high / count
            int_pct[i] = sum_int / count
            low_pct[i] = sum_low / count
            n_cpg[i] = count
            span = max(effective_bp[i, w], 2.0 * count)
            cpg_density[i] = count / span * 1000.0

        X[:, feature_col] = avg
        X[:, feature_col + 1] = std
        X[:, feature_col + 2] = high_pct
        X[:, feature_col + 3] = int_pct
        X[:, feature_col + 4] = low_pct
        X[:, feature_col + 5] = n_cpg
        X[:, feature_col + 6] = cpg_density

        feature_col += 7

    return X


def get_cluster_colors(n_states: int, cmap_name: str = "viridis"):
    """
    Return a discrete colormap and color lookup for integer cluster labels.

    Parameters
    ----------
    n_states
        Number of integer cluster labels to color.
    cmap_name
        Matplotlib colormap name used to draw the discrete palette.

    Returns
    -------
    tuple
        ``(cmap, norm, state_colors_rgba, state_colors_hex)`` indexed in
        cluster-label order.
    """
    # Discrete colormap with n_states entries
    cmap = plt.get_cmap(cmap_name, n_states)

    # Norm so that integer k maps to the k-th color
    boundaries = np.arange(-0.5, n_states + 0.5, 1)
    norm = mcolors.BoundaryNorm(boundaries, n_states)
    # Colors in numeric state order, as hex (for Plotly) and RGBA (for Matplotlib)
    state_colors_rgba = [cmap(k) for k in range(n_states)]
    state_colors_hex = [mcolors.to_hex(c) for c in state_colors_rgba]

    return cmap, norm, state_colors_rgba, state_colors_hex


def absorb_small_clusters(
    raw_labels: np.ndarray,
    emission_df: pd.DataFrame,
    min_frac: float = 0.001,
) -> np.ndarray:
    """
    Absorb very small clusters into the nearest larger cluster by mean beta.

    Parameters
    ----------
    raw_labels
        Cluster labels to normalize.
    emission_df
        Emission-feature table containing the ``beta`` column used to compare
        clusters.
    min_frac
        Minimum cluster fraction required to keep a cluster distinct.

    Returns
    -------
    numpy.ndarray
        Relabeled cluster assignments after small-cluster absorption.
    """

    labels = np.asarray(raw_labels).copy()
    unique = np.unique(labels)

    total = len(labels)
    cluster_sizes = {c: np.sum(labels == c) for c in unique}

    # Identify large clusters
    large_clusters = [c for c in unique if cluster_sizes[c] / total >= min_frac]

    # If all clusters are large, return unchanged
    if len(large_clusters) == len(unique):
        return labels

    beta_vals = emission_df["beta"].to_numpy()

    # Compute mean beta for each cluster
    cluster_means = {c: beta_vals[labels == c].mean() for c in unique}

    # Absorb small clusters
    for c in unique:
        if c in large_clusters:
            continue

        # Find nearest large cluster in beta space
        small_mean = cluster_means[c]

        nearest = min(
            large_clusters,
            key=lambda lc: abs(cluster_means[lc] - small_mean),
        )

        labels[labels == c] = nearest

    return labels

def get_regional_window_labels(window_specs) -> List[str]:
    """
    Return window labels ordered from smallest to largest genomic span.

    Parameters
    ----------
    window_specs
        Iterable of ``(window_size_bp, label)`` pairs.

    Returns
    -------
    list of str
        Window labels sorted by genomic window size.
    """
    sorted_window_specs = sorted(window_specs, key=lambda item: item[0])
    sorted_window_specs = sorted(window_specs, key=lambda item: item[0])
    return [label for _, label in sorted_window_specs]


def relabel_by_mean_emission(
    raw_labels: np.ndarray,
    emission_df: pd.DataFrame,
    state_cutoffs: Optional[Dict[str, object]] = None,
    int_low_cutoff: float = 0.2,
    int_high_cutoff: float = 0.7,
    window_specs: List[Tuple[int, str]] = [(40_000, "40kb"), (450_000, "450kb")],
) -> np.ndarray:
    """
    Map raw cluster IDs onto biological methylation states.

    Parameters
    ----------
    raw_labels
        Raw cluster or hidden-state labels to relabel.
    emission_df
        Emission-feature table aligned to ``raw_labels``.
    state_cutoffs
        Optional rule-cutoff mapping used to refine the low/intermediate/high
        beta thresholds.
    int_low_cutoff
        Default lower beta threshold for intermediate methylation.
    int_high_cutoff
        Default upper beta threshold for intermediate methylation.
    window_specs
        Window specifications used to locate the regional emission summary
        columns.

    Returns
    -------
    numpy.ndarray
        Biological state labels as ``MethylationStates`` values.
    """
    labels = np.asarray(absorb_small_clusters(raw_labels, emission_df))
    clusters = np.unique(labels)

    if len(clusters) == 0:
        return np.asarray(labels, dtype=object)

    beta_min = (
        int_low_cutoff
        if state_cutoffs is None
        else state_cutoffs.get("beta_low_max", int_low_cutoff)
    )
    beta_max = (
        int_high_cutoff
        if state_cutoffs is None
        else state_cutoffs.get("beta_high_min", int_high_cutoff)
    )

    regional_window_labels = get_regional_window_labels(window_specs)

    def regional_mean(cluster, suffix):
        mask = labels == cluster
        return float(
            np.mean(
                [
                    emission_df[f"{w}_{suffix}"].to_numpy()[mask].mean()
                    for w in regional_window_labels
                ]
            )
        )

    def cluster_mean(cluster, col):
        mask = labels == cluster
        return float(emission_df[col].to_numpy()[mask].mean())

    # -----------------------------
    # Compute stats
    # -----------------------------
    stats = {
        c: {
            "beta": cluster_mean(c, "beta"),
            "intermediate": regional_mean(c, "int_pct"),
            "high": regional_mean(c, "high_pct"),
            "low": regional_mean(c, "low_pct"),
            "std": regional_mean(c, "std")
        }
        for c in clusters
    }

    beta_mid = (beta_min + beta_max) / 2.0
    beta_span_half = max(beta_max - beta_min, 1e-6) / 2.0

    def beta_mid_score(beta: float) -> float:
        return max(0.0, 1.0 - (abs(beta - beta_mid) / beta_span_half))

    def low_score(cluster) -> float:
        s = stats[cluster]
        return (
            (2.0 * s["low"])
            + (1.0 - s["beta"])
            - (0.5 * s["intermediate"])
            - (0.75 * s["high"])
            - (0.5 * s["std"])
        )

    def high_score(cluster) -> float:
        s = stats[cluster]
        return (
            (2.0 * s["high"])
            + s["beta"]
            - (0.5 * s["intermediate"])
            - (0.75 * s["low"])
            - (0.5 * s["std"])
        )

    def pmd_score(cluster) -> float:
        s = stats[cluster]
        return (
            (3.0 * s["intermediate"])
            + (1.0 * s["low"])
            - (1.5 * s["high"])
            - (1.0 * s["std"])
            + beta_mid_score(s["beta"])
        )

    def intermediate_score(cluster) -> float:
        s = stats[cluster]
        return (
            (2.0 * s["intermediate"])
            + (1.0 * s["high"])
            - (1.0 * s["low"])
            + beta_mid_score(s["beta"])
            + (1.0 * s["std"])
        )

    def state_score(cluster, state):
        if state == MethylationStates.LOW:
            return low_score(cluster)
        if state == MethylationStates.PMD:
            return pmd_score(cluster)
        if state == MethylationStates.INTERMEDIATE:
            return intermediate_score(cluster)
        if state == MethylationStates.HIGH:
            return high_score(cluster)
        raise ValueError(f"Unknown state: {state}")

    candidate_states = [
        MethylationStates.LOW,
        MethylationStates.PMD,
        MethylationStates.INTERMEDIATE,
        MethylationStates.HIGH,
    ]

    # -----------------------------
    # Assign the most meaningful label(s) uniquely
    # -----------------------------
    best_assignment = None
    best_key = None

    for assignment in permutations(candidate_states, len(clusters)):
        score_vector = tuple(state_score(c, s) for c, s in zip(clusters, assignment))
        total_score = float(np.sum(score_vector))
        key = (total_score, score_vector)

        if best_key is None or key > best_key:
            best_key = key
            best_assignment = assignment

    mapping = {c: s for c, s in zip(clusters, best_assignment)}

    # -----------------------------
    # Apply mapping
    # -----------------------------
    new_labels = np.empty(labels.shape, dtype=object)
    for c, state in mapping.items():
        new_labels[labels == c] = state

    return new_labels
