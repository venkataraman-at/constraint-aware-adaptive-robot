#!/usr/bin/env python3
"""
plot_latency.py
---------------
Reads the JSON log produced by latency_monitor.py and generates per-phase plots.

Usage:
  python3 plot_latency.py path/to/latency_<timestamp>.json
  python3 plot_latency.py path/to/latency.json --out /tmp/plots/
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── colours per phase ────────────────────────────────────────────────────────
PHASE_COLORS = {
    "SETUP":          "#457B9D",   # steel blue
    "IMMOBILIZATION": "#E9C46A",   # amber
    "BEAM_ON":        "#E63946",   # red
    "POST_BEAM":      "#2A9D8F",   # teal
    "CONVERSATION":   "#6A4C93",   # purple
}

# ── metric labels per phase ──────────────────────────────────────────────────
PHASE_METRICS = {
    "SETUP":          [("tts_start_ms",    "SETUP → TTS start")],
    "IMMOBILIZATION": [("stop_latency_ms", "IMMOBILIZATION → speech stopped")],
    "BEAM_ON":        [("hard_stop_ms",    "BEAM_ON → hard stop")],
    "POST_BEAM":      [("tts_start_ms",    "POST_BEAM → TTS start"),
                       ("mic_open_ms",     "POST_BEAM → mic open")],
}

# Safety-critical metrics (sub-100ms expected)
SAFETY_METRICS = {
    "IMMOBILIZATION": [("stop_latency_ms", "IMMOBILIZATION → speech stopped")],
    "BEAM_ON":        [("hard_stop_ms",    "BEAM_ON → hard stop")],
}

# Responsiveness metrics (sub-2500ms expected)
RESPONSE_METRICS = {
    "SETUP":        [("tts_start_ms",  "SETUP → TTS start")],
    "POST_BEAM":    [("tts_start_ms",  "POST_BEAM → TTS start"),
                     ("mic_open_ms",   "POST_BEAM → mic open")],
}


# ── data helpers ─────────────────────────────────────────────────────────────
def load(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("records", data) if isinstance(data, dict) else data
    if not records:
        print("[plot] No records found.")
        sys.exit(1)
    print(f"[plot] Loaded {len(records)} cycle(s) from {path}")
    return records


def merge_hard_stop(records: list[dict], log_path: Path) -> list[dict]:
    """Merge accurate hard_stop_ms from hard_stop_log.jsonl into BEAM_ON."""
    hs_path = log_path.parent / "hard_stop_log.jsonl"
    if not hs_path.exists():
        print(f"[plot] No hard_stop_log.jsonl — BEAM_ON hard stop skipped.")
        return records
    entries = []
    with open(hs_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except Exception:
                continue
    print(f"[plot] Merging {len(entries)} hard stop entries")
    for i, rec in enumerate(records):
        if i < len(entries):
            rec.setdefault("BEAM_ON", {})["hard_stop_ms"] = entries[i]["latency_ms"]
    return records


def extract_phase(records: list[dict], phase: str, key: str) -> np.ndarray:
    vals = []
    for r in records:
        v = r.get(phase, {}).get(key)
        if v is not None:
            vals.append(float(v))
    return np.array(vals)


# ── Plot 1: Per-phase grouped bar chart ──────────────────────────────────────
def plot_per_phase_bars(records: list[dict], out_dir: Path):
    """Two subplots: safety-critical metrics and responsiveness metrics."""

    def _make_subplot(ax, metric_dict, title, threshold, threshold_label, threshold_color, y_max=None):
        labels, means, stds, colors = [], [], [], []
        for phase, metrics in metric_dict.items():
            for key, label in metrics:
                vals = extract_phase(records, phase, key)
                if len(vals) == 0:
                    continue
                labels.append(label)
                means.append(np.mean(vals))
                stds.append(np.std(vals) if len(vals) > 1 else 0.0)
                colors.append(PHASE_COLORS[phase])

        if not labels:
            ax.set_visible(False)
            return

        x = np.arange(len(labels))
        bars = ax.bar(x, means, yerr=stds, capsize=6,
                      color=colors, alpha=0.88,
                      error_kw=dict(ecolor="black", linewidth=1.5))

        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + std + (threshold * 0.03),
                    f"{mean:.1f}ms", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")

        ax.axhline(y=threshold, color=threshold_color, linestyle="--",
                   linewidth=2, label=threshold_label)
        ax.fill_between([-0.5, len(labels) - 0.5], 0, threshold,
                        alpha=0.07, color="green")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("Latency (ms)", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        if y_max:
            ax.set_ylim(0, y_max)

        legend_patches = [
            mpatches.Patch(color=PHASE_COLORS[p], label=p)
            for p in metric_dict if any(
                len(extract_phase(records, p, k)) > 0
                for k, _ in metric_dict[p]
            )
        ]
        handles, existing_labels = ax.get_legend_handles_labels()
        ax.legend(handles=handles + legend_patches,
                  labels=existing_labels + [p for p in metric_dict if any(
                      len(extract_phase(records, p, k)) > 0
                      for k, _ in metric_dict[p]
                  )],
                  fontsize=8, loc="upper right")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    _make_subplot(
        ax1, SAFETY_METRICS,
        "Safety-Critical Latency",
        threshold=100,
        threshold_label="Safety threshold (100ms)",
        threshold_color="red",
        y_max=120
    )

    _make_subplot(
        ax2, RESPONSE_METRICS,
        "Responsiveness Latency",
        threshold=500,
        threshold_label="Responsiveness threshold (500ms)",
        threshold_color="orange",
        y_max=None
    )

    fig.suptitle(f"Mean ± Std Latency by Phase  (n={len(records)} cycles)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    p = out_dir / "latency_per_phase_bars.png"
    fig.savefig(p, dpi=150)
    plt.close()
    print(f"  saved: {p}")


# ── Plot 2: Per-phase timeseries ─────────────────────────────────────────────
def plot_per_phase_timeseries(records: list[dict], out_dir: Path):
    """One subplot per phase showing latency across cycles."""
    phases_with_data = []
    for phase, metrics in PHASE_METRICS.items():
        for key, _ in metrics:
            if len(extract_phase(records, phase, key)) > 0:
                phases_with_data.append(phase)
                break

    if not phases_with_data:
        print("[plot] timeseries: no data")
        return

    n = len(phases_with_data)
    fig, axes = plt.subplots(n, 1, figsize=(10, 4 * n), sharex=False)
    if n == 1:
        axes = [axes]

    cycles = [r["cycle"] for r in records]

    for ax, phase in zip(axes, phases_with_data):
        for key, label in PHASE_METRICS[phase]:
            vals = [(r["cycle"], r.get(phase, {}).get(key))
                    for r in records if r.get(phase, {}).get(key) is not None]
            if not vals:
                continue
            xs, ys = zip(*vals)
            ax.plot(xs, ys, marker="o", label=label,
                    color=PHASE_COLORS[phase], linewidth=2, markersize=6)
            # annotate each point
            for xi, yi in zip(xs, ys):
                ax.annotate(f"{yi:.0f}ms", (xi, yi),
                            textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=7)

        ax.set_title(f"{phase} latency over cycles",
                     fontsize=11, fontweight="bold",
                     color=PHASE_COLORS[phase])
        ax.set_xlabel("Cycle #", fontsize=9)
        ax.set_ylabel("ms", fontsize=9)
        ax.set_xticks(sorted(set(cycles)))
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Per-Phase Latency Timeseries", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p = out_dir / "latency_per_phase_timeseries.png"
    fig.savefig(p, dpi=150)
    plt.close()
    print(f"  saved: {p}")


# ── Plot 3: Phase swimlane timeline ──────────────────────────────────────────
def plot_swimlane(records: list[dict], out_dir: Path):
    """Horizontal swimlane showing average event timeline across one cycle."""
    # compute mean latencies relative to cycle start (SETUP=0)
    events = []  # (label, mean_ms, phase)

    events.append(("SETUP received", 0.0, "SETUP"))

    v = extract_phase(records, "SETUP", "tts_start_ms")
    if len(v):
        events.append((f"Robot speaks\n({np.mean(v):.0f}ms)", np.mean(v), "SETUP"))

    v = extract_phase(records, "IMMOBILIZATION", "entry_ms")
    if len(v):
        events.append((f"IMMOBILIZATION\n({np.mean(v):.0f}ms)", np.mean(v), "IMMOBILIZATION"))

    # BEAM_ON — assume comes after immobilization, use a placeholder offset
    v = extract_phase(records, "BEAM_ON", "hard_stop_ms")
    imm_mean = np.mean(extract_phase(records, "IMMOBILIZATION", "entry_ms")) \
        if len(extract_phase(records, "IMMOBILIZATION", "entry_ms")) else 5000
    beam_offset = imm_mean + 3000  # approx
    if len(v):
        events.append((f"BEAM_ON\nhard stop\n({np.mean(v):.0f}ms)", beam_offset, "BEAM_ON"))

    post_offset = beam_offset + 5000
    v = extract_phase(records, "POST_BEAM", "tts_start_ms")
    if len(v):
        events.append((f"POST_BEAM\nTTS start\n({np.mean(v):.0f}ms)",
                        post_offset + np.mean(v), "POST_BEAM"))

    v = extract_phase(records, "POST_BEAM", "mic_open_ms")
    if len(v):
        events.append((f"Mic open\n({np.mean(v):.0f}ms)",
                        post_offset + np.mean(v), "POST_BEAM"))

    v = extract_phase(records, "CONVERSATION", "asr_mean_ms")
    if len(v):
        events.append((f"ASR result\n({np.mean(v):.0f}ms)",
                        post_offset + 8000 + np.mean(v), "CONVERSATION"))

    if len(events) < 2:
        print("[plot] swimlane: not enough data")
        return

    fig, ax = plt.subplots(figsize=(14, 4))
    y = 0.5

    xs = [e[1] for e in events]
    ax.axhline(y, color="#cccccc", linewidth=2, zorder=1)

    for label, x, phase in events:
        color = PHASE_COLORS[phase]
        ax.scatter(x, y, s=180, color=color, zorder=3)
        ax.annotate(label, (x, y),
                    textcoords="offset points",
                    xytext=(0, 20 if events.index((label, x, phase)) % 2 == 0 else -35),
                    ha="center", fontsize=8, color=color, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=color, lw=1))

    ax.set_xlim(min(xs) - 500, max(xs) + 1000)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Time from SETUP (ms)", fontsize=11)
    ax.set_yticks([])
    ax.set_title("Average Clinical Cycle Timeline", fontsize=14, fontweight="bold")

    legend_patches = [
        mpatches.Patch(color=PHASE_COLORS[p], label=p) for p in PHASE_COLORS
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=8)
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    p = out_dir / "latency_swimlane.png"
    fig.savefig(p, dpi=150)
    plt.close()
    print(f"  saved: {p}")


# ── Plot 4: Summary table ─────────────────────────────────────────────────────
def plot_summary_table(records: list[dict], out_dir: Path):
    """Render a summary table as a PNG."""
    rows = []
    for phase, metrics in PHASE_METRICS.items():
        for key, label in metrics:
            vals = extract_phase(records, phase, key)
            if len(vals) == 0:
                continue
            rows.append([
                phase,
                label,
                f"{np.mean(vals):.1f}",
                f"{np.std(vals):.1f}" if len(vals) > 1 else "—",
                f"{np.min(vals):.1f}",
                f"{np.max(vals):.1f}",
                str(len(vals)),
            ])

    if not rows:
        print("[plot] summary table: no data")
        return

    col_labels = ["Phase", "Metric", "Mean (ms)", "Std (ms)", "Min (ms)", "Max (ms)", "n"]

    fig, ax = plt.subplots(figsize=(14, 1 + len(rows) * 0.6))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    # colour header and phase column
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#264653")
            cell.set_text_props(color="white", fontweight="bold")
        elif col == 0 and row > 0:
            phase = rows[row - 1][0]
            cell.set_facecolor(PHASE_COLORS.get(phase, "#ffffff"))
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f8f9fa" if row % 2 == 0 else "white")

    ax.set_title(f"Latency Summary  (n={len(records)} cycles)",
                 fontsize=13, fontweight="bold", pad=20)
    fig.tight_layout()
    p = out_dir / "latency_summary_table.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {p}")


# ── console summary ───────────────────────────────────────────────────────────


def plot_confidence_intervals(records: list[dict], out_dir: Path):
    """Confidence interval plot for all metrics — great for n=100."""
    import scipy.stats as stats

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    def _make_ci_plot(ax, metric_dict, title, threshold, threshold_color):
        labels, means, ci_lows, ci_highs, colors, ns = [], [], [], [], [], []
        for phase, metrics in metric_dict.items():
            for key, label in metrics:
                vals = extract_phase(records, phase, key)
                if len(vals) < 2:
                    continue
                n = len(vals)
                mean = np.mean(vals)
                se = stats.sem(vals)
                ci = se * stats.t.ppf(0.975, df=n-1)
                labels.append(label)
                means.append(mean)
                ci_lows.append(ci)
                ci_highs.append(ci)
                colors.append(PHASE_COLORS[phase])
                ns.append(n)

        if not labels:
            ax.set_visible(False)
            return

        y = np.arange(len(labels))
        ax.barh(y, means, xerr=[ci_lows, ci_highs],
                color=colors, alpha=0.85, capsize=6,
                error_kw=dict(ecolor="black", linewidth=1.5))

        for i, (mean, ci, n) in enumerate(zip(means, ci_highs, ns)):
            ax.text(mean + ci + threshold * 0.01, i,
                    f"{mean:.1f}ms  [n={n}]",
                    va="center", fontsize=8, fontweight="bold")

        ax.axvline(x=threshold, color=threshold_color,
                   linestyle="--", linewidth=2,
                   label=f"Threshold ({threshold}ms)")
        ax.axvspan(0, threshold, alpha=0.05, color="green")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Latency (ms)", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    _make_ci_plot(axes[0], SAFETY_METRICS,
                  "Safety-Critical Latency\n(95% Confidence Intervals)",
                  threshold=100, threshold_color="red")

    _make_ci_plot(axes[1], RESPONSE_METRICS,
                  "Responsiveness Latency\n(95% Confidence Intervals)",
                  threshold=500, threshold_color="orange")

    fig.suptitle(f"Latency with 95% Confidence Intervals  (n={len(records)} cycles)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    p = out_dir / "latency_confidence_intervals.png"
    fig.savefig(p, dpi=150)
    plt.close()
    print(f"  saved: {p}")


def plot_distribution(records: list[dict], out_dir: Path):
    """Violin + box plot showing full distribution — ideal for n=100."""
    all_data = []
    for phase, metrics in {**SAFETY_METRICS, **RESPONSE_METRICS}.items():
        for key, label in metrics:
            vals = extract_phase(records, phase, key)
            if len(vals) < 5:
                continue
            all_data.append((label, vals, PHASE_COLORS[phase]))

    if not all_data:
        print("[plot] distribution: not enough data")
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    positions = np.arange(1, len(all_data) + 1)

    for i, (label, vals, color) in enumerate(all_data):
        pos = positions[i]
        parts = ax.violinplot(vals, positions=[pos], showmedians=False,
                              showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(color)
            pc.set_alpha(0.4)

        ax.boxplot(vals, positions=[pos], widths=0.3,
                   patch_artist=True,
                   boxprops=dict(facecolor=color, alpha=0.7),
                   medianprops=dict(color="white", linewidth=2),
                   whiskerprops=dict(color=color),
                   capprops=dict(color=color),
                   flierprops=dict(marker="o", color=color,
                                   markersize=3, alpha=0.5))

    ax.axhline(y=100, color="red", linestyle="--",
               linewidth=1.5, label="Safety threshold (100ms)")
    ax.axhline(y=500, color="orange", linestyle="--",
               linewidth=1.5, label="Responsiveness threshold (500ms)")

    ax.set_xticks(positions)
    ax.set_xticklabels([d[0] for d in all_data],
                       rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Latency (ms)", fontsize=12)
    ax.set_title(f"Latency Distribution  (n={len(records)} cycles)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p = out_dir / "latency_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close()
    print(f"  saved: {p}")

def plot_phase_behavior_table(out_dir: Path):
    """Generate a phase behavior table showing what the robot does in each phase."""
    rows = [
        ["SETUP",          "Active",   "Active",  "Open",    "Active",  "Normal"],
        ["IMMOBILIZATION", "Stopped",  "Stopped", "Open",    "Limited", "Reduced"],
        ["BEAM_ON",        "Silenced", "Stopped", "Closed",  "None",    "None"],
        ["POST_BEAM",      "Active",   "Active",  "Opens*",  "Medium",  "Encouraging"],
    ]
    col_labels = ["Phase", "Speech", "Motion", "Microphone", "Gestures", "Interaction Mode"]

    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.axis("off")

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.2)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#264653")
            cell.set_text_props(color="white", fontweight="bold")
        elif col == 0 and row > 0:
            phase = rows[row - 1][0]
            cell.set_facecolor(PHASE_COLORS.get(phase, "#ffffff"))
            cell.set_text_props(color="white", fontweight="bold")
        else:
            val = rows[row - 1][col] if row > 0 else ""
            if val in ("Silenced", "Stopped", "Closed", "None"):
                cell.set_facecolor("#fde8e8")
                cell.set_text_props(color="#c0392b", fontweight="bold")
            elif val in ("Active", "Open", "Normal", "Adaptive", "Encouraging"):
                cell.set_facecolor("#e8f8f5")
                cell.set_text_props(color="#1a6b5a", fontweight="bold")
            elif val in ("Limited", "Reduced", "Medium", "Opens*"):
                cell.set_facecolor("#fef9e7")
                cell.set_text_props(color="#9a7d0a", fontweight="bold")
            else:
                cell.set_facecolor("#f8f9fa" if row % 2 == 0 else "white")

    ax.set_title("Constraint-Aware Phase Behavior — HSR Robot",
                 fontsize=13, fontweight="bold", pad=15)

    ax.text(0.01, -0.08, "* Mic opens simultaneously with TTS start (~402ms after POST_BEAM)",
            transform=ax.transAxes, fontsize=8, color="gray", style="italic")

    fig.tight_layout()
    p = out_dir / "phase_behavior_table.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {p}")

def print_summary(records: list[dict]):
    print("\n── Per-Phase Summary ───────────────────────────────────────────")
    print(f"  Cycles: {len(records)}")
    for phase, metrics in PHASE_METRICS.items():
        for key, label in metrics:
            vals = extract_phase(records, phase, key)
            if len(vals) == 0:
                continue
            print(f"  [{phase}] {label:35s} "
                  f"mean={np.mean(vals):8.1f}ms  "
                  f"std={np.std(vals):6.1f}ms  "
                  f"min={np.min(vals):6.1f}ms  "
                  f"max={np.max(vals):6.1f}ms  n={len(vals)}")
    print("────────────────────────────────────────────────────────────────\n")


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Plot HSR per-phase latency logs")
    parser.add_argument("log", help="Path to latency JSON log file")
    parser.add_argument("--out", default="", help="Output directory for plots")
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        print(f"[plot] File not found: {log_path}")
        sys.exit(1)

    out_dir = Path(args.out) if args.out else log_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load(log_path)
    records = merge_hard_stop(records, log_path)
    print_summary(records)

    print("[plot] Generating plots...")
    plot_per_phase_bars(records, out_dir)
    plot_per_phase_timeseries(records, out_dir)
    plot_swimlane(records, out_dir)
    plot_summary_table(records, out_dir)
    plot_phase_behavior_table(out_dir)
    plot_confidence_intervals(records, out_dir)
    plot_distribution(records, out_dir)

    print(f"\n[plot] Done. All plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
