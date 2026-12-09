"""CSV -> figures: one figure per experiment in results/figures/.

    python -m experiments.plots            # every experiment that has a results/<exp>/summary.csv
    python -m experiments.plots e1 e5

Bars and points show the mean over repeats; error bars show the min-max spread.
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path("results")

# Categorical palette in fixed slot order (validated for colour-vision deficiency
# on adjacent slots); text and axes stay in ink colours, never a series colour.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "font.size": 10,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})  # fmt: skip


def agg(summary: pd.DataFrame, col: str) -> pd.DataFrame:
    """mean / min / max of a column per setting, in first-seen setting order."""
    order = list(dict.fromkeys(summary["setting"]))
    out = summary.groupby("setting")[col].agg(["mean", "min", "max"]).reindex(order)
    out["lo"], out["hi"] = out["mean"] - out["min"], out["max"] - out["mean"]
    return out


def bars(ax, stats: pd.DataFrame, color: str, fmt: str, x=None, width: float = 0.6, label=None):
    x = np.arange(len(stats)) if x is None else x
    rects = ax.bar(x, stats["mean"], width=width, color=color, label=label,
                   yerr=[stats["lo"], stats["hi"]], error_kw={"ecolor": MUTED, "lw": 1, "capsize": 3})  # fmt: skip
    ax.bar_label(rects, labels=[fmt.format(v) for v in stats["mean"]], padding=3, fontsize=9)
    ax.grid(axis="x", visible=False)
    return rects


def pretty(name: str) -> str:
    return name.replace("_", " ")


def tick_label(name: str) -> str:
    """Setting name wrapped onto short lines so neighbouring tick labels do not collide."""
    return textwrap.fill(pretty(name), width=12)


def note(fig, summary: pd.DataFrame, spread: str = "error bars show min-max.") -> None:
    repeats = int(summary.groupby("setting")["repeat"].nunique().max())
    requests = int(summary["requests"].median())
    fig.text(0.01, -0.02, f"Mean of {repeats} repeat(s), ~{requests:,} requests each; "
             f"{spread}", color=MUTED, fontsize=8, ha="left")  # fmt: skip


# --------------------------------------------------------------------------- E1


def plot_e1(summary: pd.DataFrame, exp_dir: Path):
    hit, wrong = agg(summary, "hit_rate"), agg(summary, "wrong_hit_rate")
    sweep = [s for s in hit.index if s.startswith("tau_")]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    if sweep:
        ax.errorbar(
            wrong.loc[sweep, "mean"] * 100, hit.loc[sweep, "mean"] * 100,
            xerr=[wrong.loc[sweep, "lo"] * 100, wrong.loc[sweep, "hi"] * 100],
            yerr=[hit.loc[sweep, "lo"] * 100, hit.loc[sweep, "hi"] * 100],
            color=SERIES[0], marker="o", ecolor=MUTED, elinewidth=1, capsize=2,
            label="semantic cache, τ swept",
        )  # fmt: skip
        step = max(1, len(sweep) // 6)  # label a few points, not every one
        for s in dict.fromkeys(sweep[::step] + sweep[-1:]):
            ax.annotate(f"τ={s.split('_')[1]}", (wrong.loc[s, "mean"] * 100, hit.loc[s, "mean"] * 100),
                        textcoords="offset points", xytext=(6, -12), fontsize=8, color=MUTED)  # fmt: skip
    if "exact_match" in hit.index:
        ax.scatter([wrong.loc["exact_match", "mean"] * 100], [hit.loc["exact_match", "mean"] * 100],
                   color=SERIES[1], marker="D", s=60, zorder=3, label="exact-match cache (baseline)")  # fmt: skip
    ax.set_xlabel("Wrong-hit rate (% of requests, upper bound)")
    ax.set_ylabel("Hit rate (% of requests)")
    ax.set_title("E1: a lower threshold buys hits and pays in wrong hits")
    ax.set_xlim(left=-0.03 * max(float(wrong["max"].max()) * 100, 0.1))  # room for the marker at 0
    ax.legend(loc="lower right")
    note(fig, summary)
    return fig


# --------------------------------------------------------------------------- E2


def plot_e2(summary: pd.DataFrame, exp_dir: Path):
    fig, (ax_lat, ax_cost) = plt.subplots(1, 2, figsize=(12, 4.6))
    p50, p99 = agg(summary, "p50_ms"), agg(summary, "p99_ms")
    x = np.arange(len(p50))
    bars(ax_lat, p50, SERIES[0], "{:,.0f}", x - 0.2, 0.38, "p50")
    bars(ax_lat, p99, SERIES[1], "{:,.0f}", x + 0.2, 0.38, "p99")
    ax_lat.set_yscale("log")
    ax_lat.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax_lat.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    ax_lat.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_lat.set_ylabel("Latency (ms, log scale)")
    ax_lat.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2, borderaxespad=0.2)
    ax_lat.set_title("E2: latency by configuration")

    cost = agg(summary, "cost_usd")
    per_1k = cost.div(agg(summary, "requests")["mean"], axis=0) * 1000
    bars(ax_cost, per_1k, SERIES[0], "${:.4f}")
    ax_cost.set_ylabel("Estimated cost per 1,000 requests (USD)")
    ax_cost.set_title("E2: LLM cost by configuration")
    for ax in (ax_lat, ax_cost):
        ax.set_xticks(x, [tick_label(s) for s in p50.index])
    note(fig, summary)
    return fig


# --------------------------------------------------------------------------- E5


def timeline(exp_dir: Path, setting: str, bin_s: float = 10.0) -> tuple[pd.DataFrame, dict]:
    """Hit rate and failed requests per time bin, averaged over the repeats of a setting."""
    frames, marks = [], {}
    for path in sorted(exp_dir.glob(f"{setting}_r*.csv")):
        df = pd.read_csv(path)
        events = df[df["event"].notna() & (df["event"] != "")]
        reqs = df[df["seq"].notna()].copy()
        t0 = reqs["ts"].min()
        for ev in events.itertuples():
            marks.setdefault(ev.event.split(":")[0], []).append(ev.ts - t0)
        reqs["bin"] = ((reqs["ts"] - t0) // bin_s) * bin_s
        grouped = reqs.groupby("bin")
        frames.append(pd.DataFrame({
            "hit_rate": grouped.apply(lambda g: (g["source"] == "cache").mean(), include_groups=False),
            "failed": grouped["ok"].apply(lambda s: int((s == 0).sum())),
        }))  # fmt: skip
    if not frames:
        return pd.DataFrame(), {}
    mean = pd.concat(frames).groupby(level=0).mean()
    return mean, {k: float(np.mean(v)) for k, v in marks.items()}


def plot_e5(summary: pd.DataFrame, exp_dir: Path):
    settings = list(dict.fromkeys(summary["setting"]))
    groups: dict[str, list[str]] = {}
    for s in settings:  # one column per replication factor: n2_w1_r1 -> "N = 2"
        m = re.match(r"n(\d+)_", s)
        groups.setdefault(f"N = {m.group(1)}" if m else "runs", []).append(s)

    fig, axes = plt.subplots(
        2, len(groups), figsize=(5.2 * len(groups), 6), sharex=True, sharey="row", squeeze=False,
        gridspec_kw={"height_ratios": [3, 1]},
    )  # fmt: skip
    for col, (title, members) in enumerate(groups.items()):
        ax_hit, ax_err = axes[0][col], axes[1][col]
        marks: dict = {}
        for i, s in enumerate(members[: len(SERIES)]):
            data, m = timeline(exp_dir, s)
            if data.empty:
                continue
            marks = marks or m
            wr = re.match(r"n\d+_w(\d+)_r(\d+)", s)
            label = f"W = {wr.group(1)}, R = {wr.group(2)}" if wr else pretty(s)
            ax_hit.plot(data.index, data["hit_rate"] * 100, color=SERIES[i], label=label)
            ax_err.plot(data.index, data["failed"], color=SERIES[i])
        for name, text in (("node_stop", "node killed"), ("node_start", "node restarted")):
            if name in marks:
                for ax in (ax_hit, ax_err):
                    ax.axvline(marks[name], color=MUTED, lw=1, ls="--")
                ax_hit.annotate(text, (marks[name], 1.0), xycoords=("data", "axes fraction"),
                                xytext=(4, -10), textcoords="offset points", fontsize=8, color=MUTED)  # fmt: skip
        ax_hit.set_title(f"E5: hit rate through a node crash, {title}")
        ax_hit.legend(loc="lower right", fontsize=8)
        ax_hit.set_ylim(0, 100)
        ax_err.set_ylim(bottom=0, top=max(1.0, ax_err.get_ylim()[1]))
        ax_err.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=3))
        ax_err.set_xlabel("Seconds since the run started")
    axes[0][0].set_ylabel("Hit rate (%, 10 s bins)")
    axes[1][0].set_ylabel("Failed requests\nper 10 s")
    note(fig, summary, "lines are the mean per 10 s bin.")
    return fig


# --------------------------------------------------------------------------- E3, E4, E6, E7


def plot_e3(summary: pd.DataFrame, exp_dir: Path):
    parsed = summary["setting"].str.extract(r"nodes(?P<nodes>\d+)_zipf(?P<zipf>[\d.]+)")
    df = summary.assign(nodes=parsed["nodes"].astype(int), zipf=parsed["zipf"])
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for i, (zipf, part) in enumerate(df.groupby("zipf")):
        stats = part.groupby("nodes")["throughput_rps"].agg(["mean", "min", "max"])
        ax.errorbar(stats.index, stats["mean"], color=SERIES[i], marker="o", capsize=3,
                    yerr=[stats["mean"] - stats["min"], stats["max"] - stats["mean"]],
                    ecolor=MUTED, elinewidth=1, label=f"Zipf s = {zipf}")  # fmt: skip
    ax.set_xticks(sorted(df["nodes"].unique()))
    ax.set_xlabel("Cache nodes")
    ax.set_ylabel("Throughput (requests / second)")
    ax.set_ylim(bottom=0)
    ax.set_title("E3: throughput vs number of cache nodes")
    ax.legend(loc="lower right")
    note(fig, summary)
    return fig


def plot_e4(summary: pd.DataFrame, exp_dir: Path):
    shards = pd.DataFrame([json.loads(s) for s in summary["shard_requests"]]).fillna(0)
    shards = shards.loc[:, (shards > 0).any()]
    shards["setting"] = summary["setting"].values
    mean = shards.groupby("setting", sort=False).mean()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x, width = np.arange(len(mean.columns)), 0.8 / len(mean)
    for i, (setting, row) in enumerate(mean.iterrows()):
        ratio = row.max() / row.mean() if row.mean() else float("nan")
        rects = ax.bar(x + (i - (len(mean) - 1) / 2) * width, row, width=width * 0.94,
                       color=SERIES[i], label=f"{pretty(setting)} (max/mean {ratio:.2f})")  # fmt: skip
        ax.bar_label(rects, labels=[f"{v:,.0f}" for v in row], padding=3, fontsize=8)
    ax.set_xticks(x, mean.columns)
    ax.set_ylabel("Lookups sent to the node")
    ax.set_title("E4: requests per shard under hot keys")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    note(fig, summary)
    return fig


def plot_e6(summary: pd.DataFrame, exp_dir: Path):
    fig, (ax_hit, ax_cost) = plt.subplots(1, 2, figsize=(10, 4.4))
    hit = agg(summary, "hit_rate") * 100
    bars(ax_hit, hit, SERIES[0], "{:.1f}%")
    ax_hit.set_ylabel("Hit rate (% of requests)")
    ax_hit.set_title("E6: hit rate by eviction policy")
    bars(ax_cost, agg(summary, "cost_saved_usd"), SERIES[0], "${:.4f}")
    ax_cost.set_ylabel("Generation cost avoided by hits (USD)")
    ax_cost.set_title("E6: cost saved by eviction policy")
    for ax in (ax_hit, ax_cost):
        ax.set_xticks(np.arange(len(hit)), [tick_label(s) for s in hit.index])
    note(fig, summary)
    return fig


def plot_e7(summary: pd.DataFrame, exp_dir: Path):
    hit, wrong = agg(summary, "hit_rate"), agg(summary, "wrong_hit_rate")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    e1 = exp_dir.parent / "e1" / "summary.csv"
    if e1.exists():
        e1_summary = pd.read_csv(e1)
        h1, w1 = agg(e1_summary, "hit_rate"), agg(e1_summary, "wrong_hit_rate")
        sweep = [s for s in h1.index if s.startswith("tau_")]
        ax.plot(w1.loc[sweep, "mean"] * 100, h1.loc[sweep, "mean"] * 100, color=MUTED,
                marker=".", label="E1: one global τ, swept")  # fmt: skip
    for i, s in enumerate(hit.index):
        ax.errorbar([wrong.loc[s, "mean"] * 100], [hit.loc[s, "mean"] * 100],
                    xerr=[[wrong.loc[s, "lo"] * 100], [wrong.loc[s, "hi"] * 100]],
                    yerr=[[hit.loc[s, "lo"] * 100], [hit.loc[s, "hi"] * 100]],
                    color=SERIES[i % len(SERIES)], marker="D", capsize=2, label=pretty(s))  # fmt: skip
    ax.set_xlabel("Wrong-hit rate (% of requests, upper bound)")
    ax.set_ylabel("Hit rate (% of requests)")
    ax.set_title("E7: global vs per-shard threshold")
    ax.legend(loc="lower right")
    note(fig, summary)
    return fig


PLOTTERS = {
    "e1": plot_e1,
    "e2": plot_e2,
    "e2_live": plot_e2,
    "e3": plot_e3,
    "e4": plot_e4,
    "e5": plot_e5,
    "e6": plot_e6,
    "e7": plot_e7,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("experiments", nargs="*", help="e1 ... e7, e2_live (default: all with results)")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    out_dir = args.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.experiments or sorted(PLOTTERS):
        exp_dir = args.results_dir / name
        summary_path = exp_dir / "summary.csv"
        if not summary_path.exists():
            if args.experiments:
                print(f"{name}: no {summary_path}; run experiments/run_experiment.py first")
            continue
        fig = PLOTTERS[name](pd.read_csv(summary_path), exp_dir)
        path = out_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
