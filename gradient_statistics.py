"""
gradient_statistics.py

Purpose
-------
Distribution and selection of the per-hit probe gradients of one run.

  * Reads every stage CSV (event_id,hit_id,value) of one dump: --dump-dir
    Results/eval/<split>/epoch<NNN>/per_hit (or --probe-dir, its grad/
    folder). Stage names come from the file names, ordered from input to
    output head.
  * Checks that all stages list the same hits in the same order.
  * Plots the signed-log10 gradient distributions of all stages (overlay).
  * Selects hits: per stage, the hit with the largest |gradient| of each
    event, then the top-n events; kept if in the top-n of >= min_stages
    stages. Plots how the selected hits evolve across stages.
  * Writes selection.csv, the hand-off to gradient_hit_viewer.py. If an
    events.csv from build_event_index.py with a passed L1 check is found
    (--events-csv, else in --out-dir, else in its parent, the split folder),
    each selected hit also gets its root file and entry. The index must be
    of the dump's split and files, and its hits per event_id must equal the
    dump's rows per event_id (check L1 for this dump); otherwise the script
    stops.

Outputs (in --out-dir, the dump's analysis folder runs/<run>/<split>/epoch<NNN>)
---------------------------------------------------------------------------------
figures/gradient_histograms_overlay.{png,pdf}
selections/<name>/selection.csv
selections/<name>/selection_meta.json   criteria, stages, transform, colour scale
selections/<name>/top_hits_evolution.{png,pdf}
selections/<name>/per_event_histograms/<event_id>.{png,pdf}   (--per-event-histograms)

Gradients are used as written by fisher_val_loop, without per-batch
normalisation.

cyan.jo, 2026-10-21 (restructured from the earlier analysis script)
cyan.jo, Claude Sonnet 4.6, 2026-11-09 (per-event histograms)
cyan.jo, Claude Opus5.5, 2026-12-07 (new Results/ layout: --dump-dir, index
of the split folder, check L1 for this dump, split and epoch in the meta)
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from results_layout import (check_hit_counts, find_event_index, index_problem,
                            read_json, resolve_dump)

# Utils (PlotUtils, ExternalFunctions) is put on PYTHONPATH by run_gradient_statistics.sh.
try:
    from PlotUtils import setMplParam, getColour, getHistoParam, annotate_histogram, enable_histogram_counts
    from ExternalFunctions import add_text_to_ax, nice_string_output
except ModuleNotFoundError as error:
    raise SystemExit(
        f"{error}. PlotUtils and ExternalFunctions live in /work/cjo/Utils; run this "
        "script through its run_*.sh wrapper, which puts that folder on PYTHONPATH."
    ) from error


# Every probe location the training scripts have used, in network order.
# Inside block N: prop_gnN (sender gate, before kNN) -> agg_gnN (old: after
# aggregation) -> post_gnN (old: after BN2). A run lists only some of them.
N_BLOCKS = 4
STAGE_ORDER = ["input", "post_initial"]
STAGE_LABELS = {"input": "@Input", "post_initial": "@Initial Processing"}
for _i in range(1, N_BLOCKS + 1):
    STAGE_ORDER += [f"prop_gn{_i}", f"agg_gn{_i}", f"post_gn{_i}"]
    STAGE_LABELS.update({
        f"prop_gn{_i}": f"@GN{_i} Pre-aggregation",
        f"agg_gn{_i}": f"@GN{_i} Aggregation",
        f"post_gn{_i}": f"@After GN{_i}",
    })
STAGE_ORDER.append("post_output_head")
STAGE_LABELS["post_output_head"] = "@After Output Head"
NON_STAGE_FILES = {"beta"}   # per-hit CSVs in the dump that are not gradients
EVENT_INDEX_COLUMNS = ["root_file", "entry", "djctd_file", "local_idx", "n_hits"]

# -----------------------------------------------------------------------------
# Reading and checking the probe tables
# -----------------------------------------------------------------------------
def find_dump_file(probe_dir, name):
    """<name> in the probe directory or its parent.

    The training dump is <dump>/grad/<stage>.csv next to <dump>/beta.csv
    and <dump>/meta.json, so --probe-dir may be either <dump>/grad or an
    older flat probe directory.
    """
    probe_dir = Path(probe_dir)
    for directory in (probe_dir, probe_dir.parent):
        if (directory / name).is_file():
            return directory / name
    return None


def read_dump_meta(probe_dir):
    """meta.json of the training dump (with "_path" added), or None."""
    path = find_dump_file(probe_dir, "meta.json")
    if path is None:
        return None
    with open(path, encoding="utf-8") as handle:
        meta = json.load(handle)
    if "locations" not in meta:
        return None
    meta["_path"] = str(path)
    return meta


def discover_stages(probe_dir, only=None) -> dict:
    """Stage key -> CSV path, in network order.

    A stage is a CSV whose name without .csv is a probe location. Known
    locations are ordered by STAGE_ORDER (meta.json's order is not network
    order for every run); unknown ones follow, with a warning. If the dump's
    meta.json lists locations, each must have a file and other CSVs are
    ignored. only: keep just these stages.
    """
    probe_dir = Path(probe_dir)
    files = {p.stem: p for p in sorted(probe_dir.glob("*.csv"))
             if p.stem not in NON_STAGE_FILES}
    if not files:
        raise FileNotFoundError(f"No probe CSV files in {probe_dir}")

    meta = read_dump_meta(probe_dir)
    listed = list(meta["locations"]) if meta else []
    if listed:
        missing = [s for s in listed if s not in files]
        if missing:
            raise FileNotFoundError(
                f"{meta['_path']} lists {missing}, but {probe_dir} has no CSV for them")
        extra = sorted(set(files) - set(listed))
        if extra:
            print(f"WARNING: CSVs not listed in {meta['_path']}, ignored: {extra}")
        files = {s: files[s] for s in listed}

    unknown = [s for s in (listed or sorted(files)) if s not in STAGE_ORDER]
    if unknown:
        print(f"WARNING: stages not in STAGE_ORDER, placed last: {unknown}")
    order = [s for s in STAGE_ORDER if s in files] + unknown

    if only:
        bad = [s for s in only if s not in files]
        if bad:
            raise ValueError(f"--stages {bad} not in {probe_dir}; found {order}")
        order = [s for s in order if s in only]
    return {s: files[s] for s in order}


def read_probe_file(probe_file):
    """
    Read a Fisher/probe gradient CSV file.

    Expected format:
        event_id,hit_id,value
        0,0,0.0067
        0,1,-0.00058
        ...

    Returns
    -------
    pd.DataFrame
        Columns:
            event_id : int32
            hit_id   : int32
            value    : float32 (the gradients are float32 tensors, so this is exact)
    """
    probe_file = Path(probe_file)

    if not probe_file.exists():
        raise FileNotFoundError(f"Probe file not found: {probe_file}")

    df = pd.read_csv(
        probe_file,
        dtype={"event_id": "int32", "hit_id": "int32", "value": "float32"},
    )

    expected_columns = {"event_id", "hit_id", "value"}
    missing_columns = expected_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{probe_file.name} is missing columns: {sorted(missing_columns)}"
        )

    return df[["event_id", "hit_id", "value"]]


def check_aligned(stage_frames: dict) -> None:
    """All stages must hold the same hits in the same row order.

    fisher_val_loop writes rows sorted by event_id with hit_id = 0..n-1 inside
    each event, identically for every stage. Later steps rely on this to
    compare stages row by row.
    """
    stages = list(stage_frames)
    reference = stage_frames[stages[0]]
    event_id = reference["event_id"].to_numpy()
    hit_id = reference["hit_id"].to_numpy()
    if event_id.size == 0:
        raise ValueError(f"{stages[0]}: no rows")
    if np.any(np.diff(event_id) < 0):
        raise ValueError(f"{stages[0]}: rows are not sorted by event_id")

    starts = np.flatnonzero(np.r_[True, event_id[1:] != event_id[:-1]])
    lengths = np.diff(np.r_[starts, event_id.size])
    expected_hit_id = np.arange(event_id.size) - np.repeat(starts, lengths)
    if not np.array_equal(hit_id, expected_hit_id):
        raise ValueError(f"{stages[0]}: hit_id is not 0..n-1 within each event")

    for stage in stages[1:]:
        frame = stage_frames[stage]
        if (
            len(frame) != len(reference)
            or not np.array_equal(frame["event_id"].to_numpy(), event_id)
            or not np.array_equal(frame["hit_id"].to_numpy(), hit_id)
        ):
            raise ValueError(f"{stage}: rows differ from {stages[0]}")


# -----------------------------------------------------------------------------
# Selection
# -----------------------------------------------------------------------------
def get_highest_values(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Top-n rows among the per-event maxima, ranked by |value| (sign kept)."""
    score = df["value"].abs()
    idx = score.groupby(df["event_id"]).idxmax()          # per-event max |value|
    return df.loc[score.loc[idx].nlargest(n).index]       # top-n events, signed rows


def track_top_hits(
    df_dict: dict, n: int = 20, min_stages: int = 1
) -> pd.DataFrame:
    """
    Follow the hits that are in the top-n (by |value|) at any stage across all stages.

    Parameters
    ----------
    df_dict : dict[str, pd.DataFrame]
        Stage name -> DataFrame (event_id, hit_id, value), in chronological order.
        All frames must be row-aligned (see check_aligned).
    n : int
        Number of top hits taken from each stage.
    min_stages : int
        Keep only hits that are in the top-n of at least this many stages.

    Returns
    -------
    pd.DataFrame
        Index (event_id, hit_id), one column per stage (chronological, signed values),
        plus `peak_stage` (stage of max |value|), `top_in` (stages where the hit was
        in the top-n) and `n_top` (len of `top_in`).
    """
    stages = list(df_dict)
    reference = df_dict[stages[0]]

    # Rows are aligned across stages, so a hit is identified by its row position.
    top_rows = {s: set(get_highest_values(df, n).index) for s, df in df_dict.items()}
    rows = np.array(sorted(set().union(*top_rows.values())), dtype=np.int64)

    wide = reference.iloc[rows][["event_id", "hit_id"]].copy()
    for s in stages:
        wide[s] = df_dict[s]["value"].to_numpy()[rows]
    wide.index = pd.MultiIndex.from_frame(wide[["event_id", "hit_id"]])
    wide = wide[stages]
    wide.columns.name = "stage"

    wide["peak_stage"] = wide[stages].abs().idxmax(axis=1)
    wide["top_in"] = [[s for s in stages if row in top_rows[s]] for row in rows]
    wide["n_top"] = wide["top_in"].str.len()

    wide = wide[wide["n_top"] >= min_stages]
    return wide.sort_values(stages[-1], ascending=False, key=lambda s: s.abs())


def attach_event_index(selection: pd.DataFrame, events_csv: Path, event_ids, dump=None):
    """Add root file and entry per selected hit from build_event_index.py output.

    Returns (selection, info). Joins only if events_meta.json next to the
    index reports check L1 as passed. The index may have been built with
    another epoch of the same split, so it is checked against this dump:
    same split and files (results_layout.index_problem) and the same hits
    per event_id (event_ids = the event_id column of one stage CSV). A
    mismatch stops the script: the index is of another split or file list.
    """
    if not events_csv.is_file():
        return selection, {"joined": False, "reason": f"{events_csv} not found"}

    meta_path = events_csv.with_name("events_meta.json")
    events_meta = read_json(meta_path)
    l1_status = (events_meta or {}).get("checks", {}).get("L1", {}).get("status")
    if l1_status != "passed":
        return selection, {
            "joined": False,
            "reason": f"check L1 is {l1_status!r} in {meta_path}, not 'passed'",
        }
    hint = ("Build the index of this dump's split (run_build_event_index.sh --dump-dir "
            "<dump> --out-dir <runs>/<run>/<split>) or give the right one with --events-csv.")
    problem = index_problem(events_meta, dump)
    if problem is not None:
        raise SystemExit(f"{events_csv}: {problem}. {hint}")

    events = (pd.read_csv(events_csv, usecols=["event_id"] + EVENT_INDEX_COLUMNS)
              .sort_values("event_id", ignore_index=True))
    if not np.array_equal(events["event_id"].to_numpy(), np.arange(len(events))):
        raise SystemExit(f"{events_csv}: event_id is not 0..n-1.")
    n_events = (dump.meta or {}).get("n_events") if dump is not None else None
    l1 = check_hit_counts(events["n_hits"].to_numpy(), event_ids, n_events)
    if l1["status"] != "passed":
        examples = l1.get("mismatched_event_ids")
        raise SystemExit(f"{events_csv} does not describe this dump (check L1: "
                         f"{l1['reason']}" + (f", e.g. event_ids {examples}" if examples else "")
                         + "). " + hint)

    joined = selection.merge(events, on="event_id", how="left", validate="many_to_one")
    if joined["root_file"].isna().any():
        missing = sorted(joined.loc[joined["root_file"].isna(), "event_id"].unique())
        raise ValueError(f"event_ids missing from {events_csv}: {missing[:10]}")
    built = (events_meta or {}).get("evaluated_files") or {}
    return joined, {"joined": True, "path": str(events_csv),
                    "split": built.get("split"), "L1_this_dump": l1}


def colour_scale(stage_frames: dict, log_scale: float) -> dict:
    """|z| maximum and 99.9th percentile per stage and over all stages.

    z is the signed_log10 transform used in the histograms, so the viewer can
    use one colour scale for every event.
    """
    abs_g_max, abs_g_p999 = {}, {}
    for stage, frame in stage_frames.items():
        abs_g = np.abs(frame["value"].to_numpy())
        abs_g_max[stage] = float(abs_g.max())
        abs_g_p999[stage] = float(np.quantile(abs_g, 0.999))

    def to_z(g):
        return float(np.log10(1 + g / log_scale))

    return {
        "abs_z_max": {**{s: to_z(g) for s, g in abs_g_max.items()},
                      "all": to_z(max(abs_g_max.values()))},
        "abs_z_p999": {s: to_z(g) for s, g in abs_g_p999.items()},
    }


# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------
def plot_top_hits_evolution(
    wide: pd.DataFrame, stage_cols: list, n: int, min_stages: int,
    labels: dict | None = None, save_dir=None, formats=("png", "pdf"), dpi=300,
):
    from matplotlib.ticker import FuncFormatter
    from matplotlib.lines import Line2D

    if wide.empty:
        print(f"No hit is in the top-{n} of >= {min_stages} stages.")
        return None

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(stage_cols))

    for (event_id, hit_id), row in wide.iterrows():
        vals = row[stage_cols].to_numpy(dtype=float)
        (line,) = ax.plot(
            x, np.abs(vals), linewidth=1.5, marker=None,
            label=f"ev {event_id} / hit {hit_id}  ({row['n_top']}×)",
        )
        c = line.get_color()
        pos, neg = vals > 0, vals < 0
        ax.scatter(x[pos], vals[pos], marker="^", s=45, color=c, zorder=3)
        ax.scatter(x[neg], -vals[neg], marker="v", s=45,
                   facecolors="none", edgecolors=c, linewidths=1.5, zorder=3)

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0e}"))
    ax.tick_params(axis="y", which="both", labelsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([(labels or {}).get(s, s) for s in stage_cols])
    ax.set_xlabel("stage")
    ax.set_ylabel("abs(gradient)")
    ax.set_title(rf"Top-{n} $\|$gradient$\|$ hits in ≥ {min_stages} stages ({len(wide)} hits)")

    sign_handles = [
        Line2D([], [], marker="^", color="gray", linestyle="none", markersize=8, label="positive"),
        Line2D([], [], marker="v", color="gray", markerfacecolor="none",
               linestyle="none", markersize=8, label="negative"),
    ]
    sign_legend = ax.legend(handles=sign_handles, title="±", loc="best", fontsize=10)
    ax.add_artist(sign_legend)  # keep it when the hit legend is added below

    if len(wide) < 20:
        ax.legend(
            title="event / hit  (# stages in top-n)", loc="upper left",
            bbox_to_anchor=(1.01, 1), fontsize=10, frameon=False,
        )
    fig.tight_layout()

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            out_path = save_dir / f"top_hits_evolution.{fmt}"
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
            print(f"Saved {out_path}")
    plt.close(fig)
    return fig


def original_plot_gradient_histogram(df:pd.DataFrame, xlim=None):
    # log_10_value=np.log...
    Nbins, binwidth, bins, counts, bin_centers = getHistoParam(df["value"], Nbins=100)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.hist(bin_centers, bins=bins, weights=counts, histtype='step', color=getColour(0), label="Gradient values")
    ax.set_xlabel("Gradient value")
    ax.set_ylabel("Counts")
    if xlim is not None:
        ax.set_xlim(xlim)

def signed_log10(values, scale=1e-8):
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.log10(1 + np.abs(values) / scale)

def inverse_signed_log10(z, scale=1e-8):
    z = np.asarray(z, dtype=np.float64)
    return np.sign(z) * scale * (10**np.abs(z) - 1)

def latex_scientific(x):
    exponent = int(np.floor(np.log10(abs(x))))
    coefficient = x / 10**exponent

    if np.isclose(coefficient, 1):
        return rf"10^{{{exponent}}}"
    else:
        return rf"{coefficient:g}\times10^{{{exponent}}}"

def plot_gradient_histogram(
    df: pd.DataFrame,
    title=None,
    xlim=None,
    log_scale=1e-8,
    count_every=15,
    count_fontsize=12,
    count_rotation=0,
    count_min=1,
    count_y_offset_frac=0.015,
    ax=None,
    show_legend=True,
):
    log_values = signed_log10(df["value"], scale=log_scale)

    Nbins, binwidth, bins, counts, bin_centers = getHistoParam(
        log_values,
        Nbins=100
    )

    # NEW: use supplied axis if available
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 8))
    else:
        fig = ax.figure

    ax.hist(
        bin_centers,
        bins=bins,
        weights=counts,
        histtype="step",
        color=getColour(0),
        label="Gradient values",
        count_fontsize=count_fontsize,
        count_rotation=count_rotation,
        count_min=count_min,
        count_every=count_every,
        count_y_offset_frac=count_y_offset_frac,
    )

    scale_label = latex_scientific(log_scale)

    ax.set_xlabel(
        rf"Transformed gradient: "
        rf"$z=\mathrm{{sign}}(g)\log_{{10}}"
        rf"\left(1 + \frac{{|g|}}{{{scale_label}}}\right)$"
    )
    ax.set_ylabel("Counts")

    if xlim is not None:
        ax.set_xlim(xlim)

    if show_legend:
        ax.legend()

    if title is not None:
        ax.set_title(title)

    # -----------------------------------------------------------------
    # statistics
    # -----------------------------------------------------------------

    positive_counts = counts[bin_centers > 0]
    negative_counts = counts[bin_centers < 0]

    positive_peak_bin_centres = (
        bin_centers[bin_centers > 0][np.argmax(positive_counts)]
        if len(positive_counts) > 0 else None
    )
    negative_peak_bin_centres = (
        bin_centers[bin_centers < 0][np.argmax(negative_counts)]
        if len(negative_counts) > 0 else None
    )

    positive_peak_count = (
        np.max(positive_counts)
        if len(positive_counts) > 0 else None
    )
    negative_peak_count = (
        np.max(negative_counts)
        if len(negative_counts) > 0 else None
    )

    d_N = {
        "POPULATION": "",
        "N": f"{len(log_values):,}",
        "N+": f"{len(log_values[log_values > 0]):,}",
        "Npeak+": f"{positive_peak_count:,}",
        "Peak+": positive_peak_bin_centres,
        "N-": f"{len(log_values[log_values < 0]):,}",
        "Npeak-": f"{negative_peak_count:,}",
        "Peak-": negative_peak_bin_centres,
    }

    positive_values = log_values[log_values > 0]
    negative_values = log_values[log_values < 0]

    positive_median = (
        np.median(positive_values)
        if len(positive_values) > 0 else None
    )
    negative_median = (
        np.median(negative_values)
        if len(negative_values) > 0 else None
    )
    positive_mean = (
        np.mean(positive_values)
        if len(positive_values) > 0 else None
    )
    negative_mean = (
        np.mean(negative_values)
        if len(negative_values) > 0 else None
    )
    positive_std = (
        np.std(positive_values)
        if len(positive_values) > 0 else None
    )
    negative_std = (
        np.std(negative_values)
        if len(negative_values) > 0 else None
    )

    d_dist = {
        "TRANSFORMED": "",
        "max": np.max(log_values),
        "median+": positive_median,
        "mean+": positive_mean,
        "std+": positive_std,
        "min": np.min(log_values),
        "median-": negative_median,
        "mean-": negative_mean,
        "std-": negative_std,
    }

    positive_peak_gradient = inverse_signed_log10(
        positive_peak_bin_centres,
        scale=log_scale
    )
    negative_peak_gradient = inverse_signed_log10(
        negative_peak_bin_centres,
        scale=log_scale
    )

    # Raw gradients
    gradients = df["value"].to_numpy()
    g_pos = gradients[gradients > 0]
    g_neg = gradients[gradients < 0]

    d_grad = {
        "GRADIENTS": "",
        "max": f"{np.max(gradients):.3e}",
        "median+": f"{np.median(g_pos):.3e}",
        "peak+": f"{positive_peak_gradient:.3e}",
        "mean+": f"{np.mean(g_pos):.3e}",
        "std+": f"{np.std(g_pos):.3e}",
        "min": f"{np.min(gradients):.3e}",
        "median-": f"{np.median(g_neg):.3e}",
        "peak-": f"{negative_peak_gradient:.3e}",
        "mean-": f"{np.mean(g_neg):.3e}",
        "std-": f"{np.std(g_neg):.3e}",
    }

    left_text_upper_y_position = 0.75
    right_text_upper_y_position = 0.75

    add_text_to_ax(
        0.01,
        left_text_upper_y_position,
        nice_string_output(d_N),
        ax=ax,
        fontsize=12
    )

    add_text_to_ax(
        0.01,
        left_text_upper_y_position - 0.32,
        nice_string_output(d_dist),
        ax=ax,
        fontsize=12
    )

    add_text_to_ax(
        0.70,
        right_text_upper_y_position,
        nice_string_output(d_grad),
        ax=ax,
        fontsize=12
    )

    return fig, ax, d_N, d_dist, d_grad

def plot_all_gradient_histograms(
    dataframes,
    titles=None,
    ncols=3,
    figsize=None,
    sharex=True,
    sharey=True,
    **hist_kwargs,
):
    """
    Plot several gradient distributions in one figure.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
        Gradient dataframes containing a 'value' column.

    titles : list of str, optional
        One title per dataframe.

    ncols : int
        Number of subplot columns.

    figsize : tuple, optional
        Figure size. Automatically determined if None.

    sharex, sharey : bool
        Share axes between panels.

    **hist_kwargs
        Additional arguments passed to plot_gradient_histogram().
    """

    nplots = len(dataframes)

    if titles is None:
        titles = [None] * nplots

    if len(titles) != nplots:
        raise ValueError(
            "Number of titles must match number of dataframes."
        )

    nrows = int(np.ceil(nplots / ncols))

    if figsize is None:
        figsize = (7 * ncols, 6 * nrows)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
    )

    axes_flat = axes.ravel()

    stats = {}

    for i, (df, title) in enumerate(zip(dataframes, titles)):

        _, ax, d_N, d_dist, d_grad = plot_gradient_histogram(
            df=df,
            title=title,
            ax=axes_flat[i],
            show_legend=(i == 0),
            **hist_kwargs,
        )

        stats[title if title is not None else i] = {
            "population": d_N,
            "transformed": d_dist,
            "gradient": d_grad,
        }

    # Remove unused axes
    for j in range(nplots, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    fig.tight_layout()


def plot_gradient_histograms_overlay(
    datasets,
    title=None,
    xlim=None,
    log_scale=1e-8,
    Nbins=100,
    density=False,
    annotate_counts=False,
    count_every=15,
    count_fontsize=10,
    count_rotation=0,
    count_min=1,
    count_y_offset_frac=0.015,
    save_dir=None,
    filename="gradient_histograms_overlay",
    formats=("png", "pdf"),
    dpi=300,
):
    """
    Overlay several transformed-gradient histograms on one axis.

    Parameters
    ----------
    datasets : dict
        Mapping from label -> dataframe.
        Each dataframe must contain a 'value' column.

        Example:
        {
            "@Initial Input": df_input,
            "@Initial Processing": df_initial,
            "@After GN1": df_post_gn1,
        }

    density : bool
        If False, plot raw counts.
        If True, normalise each histogram to a probability density.

    save_dir : str or Path, optional
        If given, the figure is saved there as `<filename>.<fmt>` for each
        entry in `formats`. The directory is created if needed.
    """

    # ------------------------------------------------------------
    # Transform all distributions first
    # ------------------------------------------------------------
    transformed = {}

    for label, df in datasets.items():
        z = signed_log10(df["value"], scale=log_scale)
        z = np.asarray(z)
        z = z[np.isfinite(z)]

        transformed[label] = z

    # ------------------------------------------------------------
    # Define ONE common set of bins from all distributions
    # ------------------------------------------------------------
    all_values = np.concatenate(list(transformed.values()))

    if xlim is None:
        _, _, bins, _, _ = getHistoParam(
            all_values,
            Nbins=Nbins
        )
    else:
        # If a visible range is explicitly requested, make the bins
        # directly over that range.
        bins = np.linspace(
            xlim[0],
            xlim[1],
            Nbins + 1
        )

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(15, 10))

    for i, (label, z) in enumerate(transformed.items()):

        ax.hist(
            z,
            bins=bins,
            density=density,
            histtype="step",
            linewidth=2,
            color=getColour(i),
            label=label,

            # controls from your patched Axes.hist
            annotate_counts=annotate_counts,
            count_fontsize=count_fontsize,
            count_rotation=count_rotation,
            count_min=count_min,
            count_every=count_every,
            count_y_offset_frac=count_y_offset_frac,
        )

    # ------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------
    scale_label = latex_scientific(log_scale)

    ax.set_xlabel(
        rf"Transformed gradient: "
        rf"$z=\mathrm{{sign}}(g)\log_{{10}}"
        rf"\left(1+\frac{{|g|}}{{{scale_label}}}\right)$"
    )

    ax.set_ylabel(
        "Probability density" if density else "Counts"
    )

    if xlim is not None:
        ax.set_xlim(xlim)

    if title is not None:
        ax.set_title(title)

    ax.legend()

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            out_path = save_dir / f"{filename}.{fmt}"
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
            print(f"Saved {out_path}")

    return fig, ax


def plot_per_event_gradient_histograms(
    stage_frames: dict,
    selected_event_ids,
    labels: dict | None = None,
    log_scale: float = 1e-8,
    Nbins: int = 100,
    save_dir=None,
    formats=("png", "pdf"),
    dpi: int = 300,
    events_meta: dict | None = None,
):
    """
    One overlay histogram per selected event, all stages on the same axis.

    Parameters
    ----------
    stage_frames : dict[str, pd.DataFrame]
        Stage key -> full probe DataFrame (event_id, hit_id, value).
        Must be row-aligned (check_aligned passed).
    selected_event_ids : iterable of int
        Events to plot, e.g. selection["event_id"].unique().
    labels : dict[str, str], optional
        Stage key -> display label.  Defaults to the key itself.
    log_scale : float
        Scale for the signed_log10 transform; must match the collective plot.
    Nbins : int
        Number of histogram bins.
    save_dir : str or Path, optional
        Directory for output files; created if absent.
        Files are written as <save_dir>/<event_id>.{fmt}.
    formats : tuple of str
        Output file formats.
    dpi : int
        Resolution for raster formats.
    events_meta : dict, optional
        event_id (int) -> dict with optional keys "root_file", "entry", "n_hits".
        Used to enrich the figure title.  Build from selection after
        attach_event_index():
            events_meta = (
                selection[["event_id", "root_file", "entry", "n_hits"]]
                .drop_duplicates("event_id")
                .set_index("event_id")
                .to_dict("index")
            )
    """
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    stages = list(stage_frames)
    labels = labels or {}

    # Pre-build arrays so filtering is a single boolean mask per event.
    # All frames are row-aligned, so one event_id column is enough.
    event_id_array = next(iter(stage_frames.values()))["event_id"].to_numpy()
    value_arrays = {s: stage_frames[s]["value"].to_numpy() for s in stages}

    selected_event_ids = sorted(set(int(e) for e in selected_event_ids))
    n_events = len(selected_event_ids)
    print(f"Plotting per-event histograms for {n_events} events ...")

    for event_id in selected_event_ids:
        mask = event_id_array == event_id
        n_hits = int(mask.sum())
        if n_hits == 0:
            print(f"  WARNING: event_id={event_id} has no hits in the probe CSVs; skipped.")
            continue

        event_datasets = {
            labels.get(s, s): pd.DataFrame({"value": value_arrays[s][mask]})
            for s in stages
        }

        # Title: event_id + n_hits + root provenance if events.csv was joined.
        meta = (events_meta or {}).get(event_id, {})
        title_parts = [f"Event {event_id}  ({n_hits} hits)"]
        if meta.get("root_file"):
            title_parts.append(
                f"{Path(meta['root_file']).stem}  entry {meta.get('entry', '?')}"
            )
        title = "  |  ".join(title_parts)

        fig, _ = plot_gradient_histograms_overlay(
            datasets=event_datasets,
            title=title,
            log_scale=log_scale,
            Nbins=Nbins,
            xlim=None,
            save_dir=None,  # save manually below to control filename
        )

        if save_dir is not None:
            for fmt in formats:
                out_path = save_dir / f"{event_id}.{fmt}"
                fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
            fmt_str = "/".join(formats)
            print(f"  event {event_id:>6d}: {save_dir}/{event_id}.{{{fmt_str}}}")

        plt.close(fig)

    print(f"Done.  Per-event histograms written to {save_dir}")


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------
def run(args):
    dump = resolve_dump(args.dump_dir)
    probe_dir = dump.grad_dir
    print(f"Dump: {dump.per_hit} ({dump.label or 'no split recorded'})")
    stage_files = discover_stages(probe_dir, only=args.stages)
    print("Stages:", ", ".join(f"{k} ({p.name})" for k, p in stage_files.items()))

    stage_frames = {}
    for stage, path in stage_files.items():
        print(f"  reading {path.name}")
        stage_frames[stage] = read_probe_file(path)
    check_aligned(stage_frames)
    first_stage = next(iter(stage_frames))
    first = stage_frames[first_stage]
    n_events = int(first["event_id"].nunique())
    print(f"{len(first):,} hits in {n_events:,} events, identical across "
          f"{len(stage_frames)} stages.")

    beta_file = dump.beta_file or find_dump_file(probe_dir, "beta.csv")
    beta_frame = None
    if beta_file is not None:
        beta_frame = read_probe_file(beta_file)
        check_aligned({first_stage: first, "beta": beta_frame})
        print(f"  beta from {beta_file}")

    labels = {s: STAGE_LABELS.get(s, s) for s in stage_frames}

    # Distribution of all stages
    fig, _ = plot_gradient_histograms_overlay(
        {labels[s]: frame for s, frame in stage_frames.items()},
        title="Gradient distribution across probing locations",
        log_scale=args.log_scale,
        Nbins=100,
        save_dir=args.out_dir / "figures",
    )
    plt.close(fig)

    # Selection
    selection_name = args.selection_name or f"top{args.top_n}_min{args.min_stages}"
    selection_dir = args.out_dir / "selections" / selection_name
    stages = list(stage_frames)

    wide = track_top_hits(stage_frames, n=args.top_n, min_stages=args.min_stages)
    plot_top_hits_evolution(
        wide, stages, n=args.top_n, min_stages=args.min_stages,
        labels=labels, save_dir=selection_dir,
    )

    selection = wide.reset_index()
    selection["top_in"] = selection["top_in"].str.join(";")
    if beta_frame is not None:
        selection = selection.merge(
            beta_frame.rename(columns={"value": "beta"}),
            on=["event_id", "hit_id"], how="left", validate="one_to_one",
        )
    events_csv = find_event_index(args.out_dir, args.events_csv)
    selection, index_info = attach_event_index(
        selection, events_csv, first["event_id"].to_numpy(), dump)
    if not index_info["joined"]:
        print(f"WARNING: no root file/entry in the selection: {index_info['reason']}")

    selection_dir.mkdir(parents=True, exist_ok=True)
    selection_path = selection_dir / "selection.csv"
    selection.to_csv(selection_path, index=False)

    meta = {
        "script": Path(__file__).name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "probe_dir": str(probe_dir),
        "stages": [
            {"key": s, "label": labels[s], "file": str(stage_files[s]),
             "n_rows": int(len(stage_frames[s]))}
            for s in stages
        ],
        "n_hits": int(len(first)),
        "n_events": n_events,
        "criteria": {
            "rule": ("per stage: hit with max |value| in each event, then the "
                     "top_n events; union over stages, kept if in >= min_stages"),
            "top_n": args.top_n,
            "min_stages": args.min_stages,
        },
        "n_selected_hits": int(len(selection)),
        "n_selected_events": int(selection["event_id"].nunique()),
        "transform": {
            "name": "signed_log10",
            "formula": "z = sign(g) * log10(1 + |g| / scale)",
            "scale": args.log_scale,
        },
        "colour_scale": colour_scale(stage_frames, args.log_scale),
        "event_index": index_info,
        "beta_file": str(beta_file) if beta_file is not None else None,
        # Which dump (run, split, epoch): event_id is the position in its pass.
        "dump": dump.provenance(),
    }
    with open(selection_dir / "selection_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    print(f"\nSelected {meta['n_selected_hits']} hits in "
          f"{meta['n_selected_events']} events.")
    print(f"Wrote {selection_path}")

    # ------------------------------------------------------------------
    # Per-event histograms (opt-in via --per-event-histograms)
    # ------------------------------------------------------------------
    if args.per_event_histograms:
        meta_cols = [c for c in ("root_file", "entry", "n_hits") if c in selection.columns]
        if meta_cols:
            events_meta = (
                selection[["event_id"] + meta_cols]
                .drop_duplicates("event_id")
                .set_index("event_id")
                .to_dict("index")
            )
        else:
            events_meta = None

        plot_per_event_gradient_histograms(
            stage_frames=stage_frames,
            selected_event_ids=selection["event_id"].unique(),
            labels=labels,
            log_scale=args.log_scale,
            Nbins=100,
            save_dir=selection_dir / "per_event_histograms",
            formats=("png", "pdf"),
            events_meta=events_meta,
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Gradient distributions and hit selection for one probe run.",
    )
    # One option under two names: the last one given wins, as for any option.
    parser.add_argument("--dump-dir", "--probe-dir", dest="dump_dir", required=True,
                        type=Path,
                        help="per-hit dump: Results/eval/<split>/epoch<NNN>/per_hit, its "
                             "grad/ folder or its epoch folder (older runs: any flat "
                             "folder of stage CSVs)")
    parser.add_argument("--out-dir", required=True, type=Path,
                        help="analysis folder of this dump on /ceph, e.g. "
                             "/ceph/cjo/GradientProbe/runs/<run>/<split>/epoch<NNN>")
    parser.add_argument("--events-csv", type=Path, default=None,
                        help="build_event_index.py output (default: <out-dir>/events.csv, "
                             "else <out-dir>/../events.csv, the split folder's)")
    parser.add_argument("--top-n", type=int, default=20,
                        help="events taken per stage (default 20)")
    parser.add_argument("--min-stages", type=int, default=1,
                        help="keep hits in the top-n of at least this many stages (default 1)")
    parser.add_argument("--log-scale", type=float, default=1e-8,
                        help="scale of the signed_log10 transform (default 1e-8)")
    parser.add_argument("--selection-name", default=None,
                        help="sub-directory name (default top<n>_min<m>)")
    parser.add_argument(
        "--per-event-histograms",
        action="store_true",
        default=False,
        help=(
            "Plot one overlay histogram per selected event (all stages) "
            "in selections/<name>/per_event_histograms/. "
            "Off by default; the collective overlay is always produced."
        ),
    )
    parser.add_argument(
        "--stages", 
        nargs="+", 
        default=None,
        help="probe locations to analyse, e.g. post_initial prop_gn1 "
                "prop_gn2 prop_gn3 prop_gn4 post_output_head "
                "(default: every stage of the dump)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # plot style settings
    setMplParam()
    enable_histogram_counts()
    run(args)


if __name__ == "__main__":
    main()