"""Render the active manuscript tables and numerical claims from results."""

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


def numbers(values):
    return [f"{v:.2f}" for v in values]


def table(label, caption, header, rows):
    columns = "l" + "c" * (len(header) - 1)
    env = "table" if label in {"frame_masks", "frame_controls", "frame_rgb", "frame_protocols", "frame_missing_targets", "frame_three", "frame_three_targets"} else "table*"
    lines = [rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{tab:{label}}}", r"\footnotesize"]
    if label == "frame_operating":
        lines.append(r"\setlength{\tabcolsep}{3pt}")
    elif env == "table":
        lines.append(r"\setlength{\tabcolsep}{4pt}")
    compact = env == "table" and label not in {"frame_masks", "frame_controls", "frame_rgb"}
    opening = rf"\begin{{tabular}}{{{columns}}}"
    if compact:
        opening = r"\resizebox{\columnwidth}{!}{" + opening
    lines += [opening, r"\toprule", " & ".join(header) + EOL, r"\midrule"]
    for row in rows:
        lines.append(" & ".join(f"{v + 0.0:.2f}".replace("-0.00", "0.00")
                                if isinstance(v, (int, float)) else v for v in row) + EOL)
    lines += [r"\bottomrule", r"\end{tabular}" + ("}" if compact else ""), r"\vspace{-6pt}"]
    return label, "\n".join(lines), rf"\end{{{env}}}"


def contrast_table(report):
    label = "frame_contrasts"
    p1 = report["P1_paired"]["11"]
    p2plus = report["P2plus_paired"]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Paired HTER differences (tie depth/IR minus comparator) and 95\% intervals in percentage points. Joint intervals also resample targets for Protocol~1 and masks for Protocol~2+.}",
        rf"\label{{tab:{label}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Protocol~1} & \multicolumn{2}{c}{Protocol~2+}" + EOL,
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
    ]
    p1_keys = ("shared", "tied_rgb_depth", "tied_rgb_ir", "unrestricted", "fixed4")
    p2_keys = ("search", "fixed4")
    comparisons = [p1[n] for n in p1_keys] + [p2plus[n] for n in p2_keys]
    joint_keys = ["dataset_subject_ci"] * len(p1_keys) + ["mask_subject_ci"] * len(p2_keys)
    lines.append(" & ".join(["Statistic", *(NAMES[n] for n in p1_keys + p2_keys)]) + EOL)
    lines.append(r"\midrule")
    estimates = [f"{item['mean']:.2f}".replace("-0.00", "0.00") for item in comparisons]
    lines.append(" & ".join(["Difference", *estimates]) + EOL)
    for name, keys in (("Subject CI", ["subject_ci"] * len(comparisons)), ("Joint CI", joint_keys)):
        intervals = [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in
                     (item[key] for item, key in zip(comparisons, keys))]
        lines.append(" & ".join([name, *intervals]) + EOL)
    lines += [r"\bottomrule", r"\end{tabular*}", r"\vspace{-6pt}"]
    return label, "\n".join(lines), r"\end{table*}"


def render(report):
    targets, p3 = report["targets"], report["P3"]
    ordered = [targets[d] for d in DOMAINS]
    methods = ("tied", "search", "uniform", "fixed12", "fixed4")

    def result(t, condition, method):
        return t["tied"][condition] if method == "tied" else t["baseline"][method][condition]

    def protocol(condition, method):
        return mean([result(t, condition, method) for t in ordered])

    caps = {"9": "26.86", "11": "32.68", "15": "44.31"}
    realized = {
        "CLIP": json.loads((ROOT / "budget_ablation.json").read_text(encoding="utf-8")),
        "DINO": json.loads((ROOT / "dino_allocation.json").read_text(encoding="utf-8")),
    }

    def accuracy_and_cost(encoder, key, cap, family):
        accuracy = mean([t[key][cap][family] for t in ordered])[0]
        cost = fmean(row[family]["GFLOPs"] for row in realized[encoder][cap].values())
        return f"{accuracy:.2f} / {cost:.2f}"

    tables = [table("frame_allocation",
                    r"Mean HTER (\%) / mean realized encoder GFLOPs under Protocol~1. The cap is the maximum encoder GFLOPs per complete triplet.",
                    ["Encoder", "Cap", *(NAMES[n] for n in FAMILIES)],
                    [[encoder, caps[k], *(accuracy_and_cost(encoder, key, k, n) for n in FAMILIES)]
                     for encoder, key in (("CLIP", "allocation"), ("DINO", "dino"))
                     for k in targets["C"][key]])]
    tables.append(contrast_table(report))
    tables.append(table("frame_protocols",
                        r"Results by test-time condition, averaged across the four targets. All metrics are percentages.",
                        ["Condition", "Readout", "HTER", "AUC", r"TPR at 1\% FPR"],
                        [[label, NAMES[n], *protocol(c, n)] for c, label in CONDITIONS.items()
                         if c != "P2plus" for n in methods]))
    tables.append(table("frame_missing_targets",
                        r"HTER (\%) by target when one or both auxiliary inputs are omitted.",
                        ["Condition", "Readout", *DOMAINS, "Mean"],
                        [[label, NAMES[n], *[result(t, c, n)["HTER"] for t in ordered], protocol(c, n)[0]]
                         for c, label in list(CONDITIONS.items())[1:4] for n in methods]))
    control_names = {"full": "Exhaustive", "shared": "Shared at matched cap",
                     "tied": "Tie depth/IR at matched cap", "staged": "Staged"}
    tables.append(table("frame_controls",
                        r"Protocol~1 HTER (\%) for the staged search and the controls subject to each target's realized exhaustive-compute budget.",
                        ["Readout", *DOMAINS, "Mean"],
                        [[control_names[n], *[t["controls"][n]["HTER"] for t in ordered],
                          fmean(t["controls"][n]["HTER"] for t in ordered)]
                         for n in targets["C"]["controls"]]))
    mask_results = {n: [mean([t["dropout"][n][i] for t in ordered]) for i in range(5)] for n in methods}
    mask_stats = {n: [(fmean(x), stdev(x)) for x in zip(*rows)] for n, rows in mask_results.items()}
    tables.append(table("frame_masks",
                        r"Protocol~2+ results over five training masks. Entries report mean $\pm$ sample standard deviation in percentage points.",
                        ["Readout", "HTER", "AUC", r"TPR at 1\% FPR"],
                        [[NAMES[n], *(rf"${a:.2f}\pm{b:.2f}$" for a, b in mask_stats[n])] for n in methods]))
    tables.append(table("frame_rgb",
                        r"HTER (\%) on RGB alone, by test dataset.",
                        ["Readout", *DOMAINS, "Mean"],
                        [[label, *[r["HTER"] for r in rows], mean(rows)[0]] for label, rows in
                         [("Exhaustive, RGB input", [result(t, "P2_DI", "search") for t in ordered]),
                          *((label, [t["rgb"][key] for t in ordered]) for key, label in
                            (("selected", "RGB only, selected block"), ("matched", "RGB only, matched block"),
                             ("fixed12", "RGB only, block 12")))] ]))
    tables.append(table("frame_three",
                        r"Pooled Protocol~3 results. All metrics are percentages.",
                        ["Direction", "Readout", "HTER", "AUC", r"TPR at 1\% FPR"],
                        [[direction.replace("_to_", r"$\rightarrow$"), NAMES[n], *mean([block[n]["pooled"]])]
                         for direction, block in p3.items() for n in methods]))
    tables.append(table("frame_three_targets",
                        r"Protocol~3 results by constituent test dataset. Each target's ROC is computed separately. All metrics are percentages.",
                        ["Direction", "Target", "Readout", "HTER", "AUC", r"TPR at 1\% FPR"],
                        [[direction.replace("_to_", r"$\rightarrow$"), d, NAMES[n], *mean([block[n][d]])]
                         for direction, block in p3.items() for d in direction.split("_to_")[1]
                         for n in methods]))

    def clean(rows, n, c, key):
        return mean([t["clean"][n]["conditions"][c][key] for t in rows], ERRORS)

    operating = ("source_eer", "source_apcer1")
    error_names = [f"{k} ({label})" for label in ("EER", "1\\%") for k in ERRORS]
    tables.append(table("frame_operating",
                        r"Mean target errors (\%) for the same fitted heads at three operating points. "
                        r"Target EER uses target labels. The source EER and 1\% APCER thresholds are selected on reserved source subjects and applied unchanged to the target.",
                        ["Condition", "Readout", "Target-EER HTER", *error_names],
                        [[label, NAMES[n],
                          mean([t["clean"][n]["conditions"][c]["ranking"] for t in ordered])[0],
                          *(v for key in operating for v in clean(ordered, n, c, key))]
                         for c, label in CONDITIONS.items()
                         for n in (("shared", "tied", "unrestricted", "fixed12", "fixed4") if c == "P1" else ("tied",))]))
    tables.append(table("frame_operating_targets",
                        r"Target sample errors (\%) for the tied readout at the same two source operating points.",
                        ["Condition", "Target", *error_names],
                        [[label, d, *(v for key in operating for v in clean([targets[d]], "tied", c, key))]
                         for c, label in CONDITIONS.items() for d in DOMAINS]))
    return tables


if __name__ == "__main__":
    report = json.loads((ROOT / "frame_evaluation.json").read_text(encoding="utf-8"))
    folder = ROOT / "floats"
    folder.mkdir(exist_ok=True)
    for label, body, end in render(report):
        (folder / f"{label}.tex").write_text(f"{body}\n{end}\n", encoding="utf-8")
