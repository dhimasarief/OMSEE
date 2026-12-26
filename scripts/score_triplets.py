"""Score every exit triplet on the source domains (leave-one-source-out). Resumable; no target data is read.

python scripts/score_triplets.py                                  # CLIP, Protocols 1 and 3, all 1,728 triplets
python scripts/score_triplets.py --encoder dino --limit 11 --splits C P S W
"""

import argparse
import json

import _path  # noqa: F401
from omsee.readout import CONFIGS, DIRECTIONS, DS, fold_path, load_split, source_error


def sources_of(split):
    return DIRECTIONS[split][0] if split in DIRECTIONS else tuple(d for d in DS if d != split)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", choices=("clip", "dino"), default="clip")
    parser.add_argument("--splits", nargs="+", choices=(*DS, *DIRECTIONS), default=[*DS, *DIRECTIONS])
    parser.add_argument("--limit", type=int, default=36, help="largest total number of executed blocks")
    args = parser.parse_args()
    data = {}
    for split in args.splits:
        path = fold_path(split, args.encoder)
        path.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if path.exists():
            done = {tuple(json.loads(line)["config"]) for line in path.read_text(encoding="utf-8").splitlines()}
        sources = sources_of(split)
        todo = [c for c in CONFIGS if sum(c) <= args.limit and c not in done]
        if todo:
            data.update({d: load_split(d, "train", args.encoder) for d in sources if d not in data})
        with path.open("a", encoding="utf-8") as file:
            for i, config in enumerate(todo, 1):
                file.write(json.dumps({"config": config, "folds": source_error(data, sources, config)}) + "\n")
                file.flush()
                if i % 100 == 0:
                    print(split, f"{i}/{len(todo)}", flush=True)
        print(split, "complete", flush=True)


if __name__ == "__main__":
    main()
