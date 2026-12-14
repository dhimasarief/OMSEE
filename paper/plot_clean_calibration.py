"""Render frame-score ECDFs for every readout using the clean calibration run."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

PAPER = Path(__file__).resolve().parent
READOUTS = {"tied": "Tied depth/IR", "unrestricted": "Unrestricted, capped",
            "shared": "Shared block, capped", "fixed12": "Block 12", "fixed4": "Four heads"}
TARGETS = {"C": "CASIA-CeFA", "P": "PADISI-Face", "S": "CASIA-SURF", "W": "WMCA"}
ATTACK = "#b34813"
BONA_FIDE = "#17628a"


def write_tables(results):
    headings = ["Readout", "Target AUC", "HTER", "APCER", "BPCER", "HTER", "APCER", "BPCER"]
    protocol_labels = {"P1": "P1", "P2_D": "P2, depth absent", "P2_I": "P2, IR absent",
                       "P2_DI": "P2, both absent", "P2plus": "P2+ (seed 0)"}
    lines = []

    def table(command, label, caption, prefix, rows, appendix=False):
        env = "benchmarktable" if appendix else "table*"
        placement = "" if appendix else "[t]"
        lines.extend([rf"\newcommand{{\{command}}}[1]{{%",
                      rf"\begin{{{env}}}{placement}", r"\centering", rf"\caption{{{caption}}}",
                      rf"\label{{tab:{label}}}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
                      r"\begin{tabular}{" + "l" * (prefix + 1) + "r" * 7 + "}", r"\toprule",
                      " & " * (prefix + 2) + r"\multicolumn{3}{c}{Source EER threshold} & "
                      + r"\multicolumn{3}{c}{Source $\leq$1\% APCER threshold} \\",
                      rf"\cmidrule(lr){{{prefix + 3}-{prefix + 5}}}"
                      + rf"\cmidrule(lr){{{prefix + 6}-{prefix + 8}}}",
                      " & ".join((["Target"] if appendix else ["Condition"] if prefix else []) + headings) + r" \\",
                      r"\midrule"])
        for row in rows:
            if row is None:
                lines.append(r"\addlinespace")
            else:
                lines.append(" & ".join(row) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\pairedtext{#1}", rf"\end{{{env}}}", "}", ""])

    def errors(values):
        return [f"{fmean(row['ranking']['AUC'] for row in values):.2f}",
                *(f"{fmean(row[threshold][metric] for row in values):.2f}"
                  for threshold in ("source_eer", "source_apcer1")
                  for metric in ("HTER", "APCER", "BPCER"))]

    def rows_for(condition, targets):
        for key, name in READOUTS.items():
            yield [name, *errors([results[t][key]["conditions"][condition] for t in targets])]

    table("ResultsTableClean", "clean_calibration",
          r"Protocol 1 macro-average over the four targets with calibration subjects excluded from block selection and head fitting. Both thresholds are fixed on source validation. All metrics are percentages.",
          0, list(rows_for("P1", TARGETS)))
    rows = []
    for target in TARGETS:
        for i, row in enumerate(rows_for("P1", [target])):
            rows.append([target if i == 0 else "", *row])
        if target != "W":
            rows.append(None)
    table("ResultsTableCleanTargets", "clean_calibration_targets",
          r"Target-level Protocol 1 metrics (\%) with calibration subjects excluded from block selection and head fitting. The two operating points are selected solely on source calibration subjects.",
          1, rows, appendix=True)
    rows = [[label, *row] for condition, label in protocol_labels.items() if condition != "P1"
            for row in rows_for(condition, TARGETS) if row[0] == READOUTS["tied"]]
    table("ResultsTableCleanMissing", "clean_calibration_missing",
          r"Tied readout with missing modalities. Metrics (\%) average the four targets. Protocol 2 retains the complete-input thresholds. For Protocol 2+, the seed-0 training mask is applied before fitting and both thresholds are calibrated on complete source inputs.",
          1, rows)
    (PAPER / "table_clean_calibration.tex").write_text("\n".join(lines), encoding="utf-8")


def plot_readout(name, scores, results, title=False, video=False):
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 4.5), sharey=True, layout="constrained")
    for target, ax in zip(TARGETS, axes.flat):
        result = results[target][name]["conditions"]["P1"]
        for domain, style in (("source", "--"), ("target", "-")):
            values = scores[f"{target}_{name}_{domain}"]
            labels = scores[f"{target}_{domain}_labels"]
            for label, color in ((0, ATTACK), (1, BONA_FIDE)):
                x = np.sort(values[labels == label])
                ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post",
                        color=color, linestyle=style, linewidth=1.25)
        for key, style in (("eer", ":"), ("apcer1", "-.")):
            threshold = result["thresholds"][key]
            if threshold is not None:
                ax.axvline(threshold, color="#333333", linestyle=style, linewidth=1)
        ax.set_title(f"{TARGETS[target]}  |  AUC {result['calibration_AUC']:.1f} → "
                     f"{result['ranking']['AUC']:.1f}%", loc="left", fontsize=9)
        ax.set_ylim(-0.01, 1.01)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if video:
            ax.set_xlim(-0.02, 1.02)
    axes[0, 0].set_ylabel("Cumulative fraction", fontsize=9)
    axes[1, 0].set_ylabel("Cumulative fraction", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Mean frame bona fide probability" if video else "Bona fide logit", fontsize=9)
    legend = [
        Line2D([], [], color=ATTACK, label="Attack"),
        Line2D([], [], color=BONA_FIDE, label="Bona fide"),
        Line2D([], [], color="#555555", linestyle="--", label="Source calibration"),
        Line2D([], [], color="#555555", linestyle="-", label="Target"),
        Line2D([], [], color="#333333", linestyle=":", label="Source EER threshold"),
        Line2D([], [], color="#333333", linestyle="-.", label="1% source APCER threshold"),
    ]
    fig.legend(handles=legend, ncol=3, loc="outside lower center", frameon=False, fontsize=8)
    if title:
        fig.suptitle(READOUTS[name], fontsize=12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path,
                        help="Path to the score archive")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    experiment = "video_evaluation" if args.video else "clean_calibration"
    results = json.loads((PAPER / f"{experiment}.json").read_text(encoding="utf-8"))["targets"]
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    temp = Path(tempfile.gettempdir())
    if args.video:
        (PAPER / "figs").mkdir(exist_ok=True)
        results = {target: row["clean"] for target, row in results.items()}
        features = Path(os.environ.get("OFCLIP_FEATURE_CACHE", PAPER.parent / "cache"))
        archive = args.scores or features / "video_evaluation" / "video_calibration_scores.npz"
        with np.load(archive) as scores:
            fig = plot_readout("tied", scores, results, video=True)
            fig.savefig(PAPER / "figs" / "fig_video_calibration.pdf")
            plt.close(fig)
        return
    write_tables(results)
    archive = args.scores or temp / "paper_tifs_clean_calibration" / "scores.npz"
    with np.load(archive) as scores, PdfPages(PAPER / "calibration_distributions.pdf") as supplement:
        for name in READOUTS:
            fig = plot_readout(name, scores, results, title=True)
            supplement.savefig(fig)
            plt.close(fig)
        fig = plot_readout("tied", scores, results)
        fig.savefig(PAPER / "figs" / "fig_clean_calibration.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
