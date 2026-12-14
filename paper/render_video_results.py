"""Render the manuscript's controlled-comparison tables from the aggregate video results."""

import json
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
DOMAINS = "WSPC"
CONDITIONS = {"P1": "Complete", "P2_D": "Depth omitted", "P2_I": "IR omitted",
              "P2_DI": "Depth and IR omitted", "P2plus": "Training omissions"}
NAMES = {"tied": "Tie depth/IR", "search": "Exhaustive", "uniform": "Shared block",
         "fixed12": "Block 12", "fixed4": "Four heads", "shared": "All shared",
         "tied_rgb_depth": "Tie RGB/depth", "tied_rgb_ir": "Tie RGB/IR",
         "unrestricted": "Unrestricted"}
FAMILIES = ("shared", "tied_rgb_depth", "tied_rgb_ir", "tied", "unrestricted")
KEYS = ("HTER", "AUC", "TPR@FPR=1%")
ERRORS = ("HTER", "APCER", "BPCER")
EOL = r" \\"


def mean(rows, keys=KEYS):
    return [fmean(r[key] for r in rows) for key in keys]



def table(name, label, caption, header, rows):
    columns = "l" + "c" * (len(header) - 1)
    lines = [rf"\newcommand{{\{name}}}[1]{{%",
             r"\begin{benchmarktable}", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{tab:{label}}}", r"\footnotesize", rf"\begin{{tabular}}{{{columns}}}",
             r"\toprule", " & ".join(header) + EOL, r"\midrule"]
    for row in rows:
        lines.append(" & ".join(f"{v + 0.0:.2f}".replace("-0.00", "0.00")
                                if isinstance(v, (int, float)) else v for v in row) + EOL)
    lines += [r"\bottomrule", r"\end{tabular}", r"\pairedtext{#1}", r"\end{benchmarktable}", "}"]
    return "\n".join(lines)


def render(report):
    targets, p3 = report["targets"], report["P3"]
    ordered = [targets[d] for d in DOMAINS]
    methods = ("tied", "search", "uniform", "fixed12", "fixed4")

    def result(t, condition, method):
        return t["tied"][condition] if method == "tied" else t["baseline"][method][condition]

    def protocol(condition, method):
        return mean([result(t, condition, method) for t in ordered])

    caps = {"9": "26.86", "11": "32.68", "15": "44.31"}
    tables = [table("VideoAllocation", "video_allocation",
                    r"Mean video-level HTER (\%) at each GFLOP cap under Protocol~1.",
                    ["Encoder", "Cap", *(NAMES[n] for n in FAMILIES)],
                    [[encoder, caps[k], *(mean([t[key][k][n] for t in ordered])[0] for n in FAMILIES)]
                     for encoder, key in (("CLIP", "allocation"), ("DINO", "dino"))
                     for k in targets["C"][key]])]
    interval = lambda x: f"[{x[0]:+.2f}, {x[1]:+.2f}]"
    rows = [["Protocol 1", NAMES[n], item["mean"], interval(item["subject_ci"]),
             interval(item["dataset_subject_ci"])]
            for n, item in report["P1_paired"]["11"].items()]
    rows += [["Protocol 2+", NAMES[n], item["mean"], interval(item["subject_ci"]),
              interval(item["mask_subject_ci"])] for n, item in report["P2plus_paired"].items()]
    tables.append(table("VideoContrasts", "video_contrasts",
                        r"Paired HTER differences (tie depth/IR minus comparator) with 95\% intervals in percentage points. The last column also resamples targets for Protocol~1 and masks for Protocol~2+.",
                        ["Protocol", "Comparator", "Difference", "Subjects", "Joint resampling"], rows))
    tables.append(table("VideoProtocols", "video_protocols",
                        r"Video-level results by test-time condition, averaged across the four targets. All metrics are percentages.",
                        ["Condition", "Readout", "HTER", "AUC", r"TPR at 1\% FPR"],
                        [[label, NAMES[n], *protocol(c, n)] for c, label in CONDITIONS.items()
                         if c != "P2plus" for n in methods]))
    tables.append(table("VideoMissingTargets", "video_missing_targets",
                        r"Video-level HTER (\%) by target when one or both auxiliary inputs are omitted.",
                        ["Condition", "Readout", *DOMAINS, "Mean"],
                        [[label, NAMES[n], *[result(t, c, n)["HTER"] for t in ordered], protocol(c, n)[0]]
                         for c, label in list(CONDITIONS.items())[1:4] for n in methods]))
    control_names = {"full": "Exhaustive", "shared": "Shared at matched cap",
                     "tied": "Tie depth/IR at matched cap", "staged": "Staged"}
    tables.append(table("VideoControls", "video_controls",
                        r"Protocol~1 video-level HTER (\%) for the staged search and the controls subject to each target's realized exhaustive-compute budget.",
                        ["Readout", *DOMAINS, "Mean"],
                        [[control_names[n], *[t["controls"][n]["HTER"] for t in ordered],
                          fmean(t["controls"][n]["HTER"] for t in ordered)]
                         for n in targets["C"]["controls"]]))
    mask_results = {n: [mean([t["dropout"][n][i] for t in ordered]) for i in range(5)] for n in methods}
    mask_stats = {n: [(fmean(x), stdev(x)) for x in zip(*rows)] for n, rows in mask_results.items()}
    tables.append(table("VideoMasks", "video_masks",
                        r"Protocol~2+ video results over five training masks. Entries report mean $\pm$ sample standard deviation in percentage points.",
                        ["Readout", "HTER", "AUC", r"TPR at 1\% FPR"],
                        [[NAMES[n], *(rf"${a:.2f}\pm{b:.2f}$" for a, b in mask_stats[n])] for n in methods]))
    tables.append(table("VideoRgb", "video_rgb",
                        r"Video-level HTER (\%) on RGB alone, by test dataset.",
                        ["Readout", *DOMAINS, "Mean"],
                        [[label, *[r["HTER"] for r in rows], mean(rows)[0]] for label, rows in
                         [("Exhaustive, depth and IR omitted", [result(t, "P2_DI", "search") for t in ordered]),
                          *((label, [t["rgb"][key] for t in ordered]) for key, label in
                            (("selected", "RGB only, selected block"), ("matched", "RGB only, matched block"),
                             ("fixed12", "RGB only, block 12")))] ]))
    tables.append(table("VideoThree", "video_three",
                        r"Pooled video-level Protocol~3 results. All metrics are percentages.",
                        ["Direction", "Readout", "HTER", "AUC", r"TPR at 1\% FPR"],
                        [[direction.replace("_to_", r"$\rightarrow$"), NAMES[n], *mean([block[n]["pooled"]])]
                         for direction, block in p3.items() for n in methods]))
    tables.append(table("VideoThreeTargets", "video_three_targets",
                        r"Protocol~3 video results by constituent test dataset. Each target's ROC is computed separately. All metrics are percentages.",
                        ["Direction", "Target", "Readout", "HTER", "AUC", r"TPR at 1\% FPR"],
                        [[direction.replace("_to_", r"$\rightarrow$"), d, NAMES[n], *mean([block[n][d]])]
                         for direction, block in p3.items() for d in direction.split("_to_")[1]
                         for n in methods]))

    def clean(rows, n, c, key):
        return mean([t["clean"][n]["conditions"][c][key] for t in rows], ERRORS)

    operating = ("source_eer", "source_apcer1")
    error_names = [f"{k} ({label})" for label in ("EER", "1\\%") for k in ERRORS]
    tables.append(table("VideoOperating", "video_operating",
                        r"Mean video-level target errors (\%) at thresholds fixed on reserved source subjects. EER and 1\% refer to the two source operating points.",
                        ["Condition", "Readout", *error_names],
                        [[label, NAMES[n], *(v for key in operating for v in clean(ordered, n, c, key))]
                         for c, label in CONDITIONS.items()
                         for n in (("shared", "tied", "unrestricted", "fixed12", "fixed4") if c == "P1" else ("tied",))]))
    tables.append(table("VideoOperatingTargets", "video_operating_targets",
                        r"Target video errors (\%) for the tied readout at the same two source operating points.",
                        ["Condition", "Target", *error_names],
                        [[label, d, *(v for key in operating for v in clean([targets[d]], "tied", c, key))]
                         for c, label in CONDITIONS.items() for d in DOMAINS]))
    (ROOT / "tables_video.tex").write_text("\n\n".join(tables) + "\n", encoding="utf-8")



if __name__ == "__main__":
    render(json.loads((ROOT / "video_evaluation.json").read_text(encoding="utf-8")))
