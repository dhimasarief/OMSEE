"""Render the inference and standalone search measurements for the manuscript."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLOATS = ROOT / "floats"
ROW_END = r" \\"
INFERENCE = (
    ("tied", "Tie depth/IR (cap)", 1),
    ("unrestricted", "Unrestricted (cap)", 1),
    ("search", "Exhaustive search", 1),
    ("uniform", "Shared block", 1),
    ("fixed12", "Block~12", 1),
    ("fixed4", "Four heads", 4),
)
TARGETS = set("CPSW")


def interval(values, digits):
    values = list(values)
    lo, hi = (f"{value:.{digits}f}" for value in (min(values), max(values)))
    return lo if lo == hi else f"{lo}--{hi}"


def write_table(label, caption, header, rows):
    contents = [
        r"\begin{table}[!t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{tab:{label}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}l" + "c" * (len(header) - 1) + r"@{}}",
        r"\toprule",
        " & ".join(header) + ROW_END,
        r"\midrule",
        *(" & ".join(map(str, row)) + ROW_END for row in rows),
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{-6pt}",
        r"\end{table}",
    ]
    (FLOATS / f"{label}.tex").write_text("\n".join(contents) + "\n", encoding="utf-8")


def inference_rows(report):
    for name, title, count in INFERENCE:
        records = report[name]
        assert set(records) == TARGETS
        yield (title, count, f"{count * 2305:,}",
               interval((r["encoder_GFLOPs"] for r in records.values()), 2),
               interval((r["triplets_per_s"] for r in records.values()), 1))


def search_rows(report):
    for name, title, _ in INFERENCE[:2]:
        case = report[name]["C"]
        yield (title, case["candidates"], case["fold_fits"], f"{case['seconds']:.1f}")


def main():
    measured = json.loads((ROOT / "allocation_cost.json").read_text(encoding="utf-8"))
    write_table("complexity",
                r"Inference cost per input triplet. Encoder GFLOPs count two operations per multiply-add. "
                r"Throughput includes the encoder and scoring head, measured on an RTX~4060 Ti in FP32 at batch size~1. "
                r"Ranges span the four target splits.",
                ("Readout", "Heads", "Params", "GFLOPs", "Triplets/s"), inference_rows(measured["inference"]))
    write_table("search_cost",
                r"Standalone search at the 32.68-GFLOP cap for the CASIA-CeFA held-out split. "
                r"Wall-clock times include the three source validation folds and exclude feature caching and final fitting.",
                ("Readout", "Candidates", "Fold fits", "Time (s)"), search_rows(measured["search"]))


if __name__ == "__main__":
    main()
