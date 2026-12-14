# OFCLIP: Allocating Encoder Depth Across Modalities for Compute-Constrained Face Anti-Spoofing

Code and aggregate results for the manuscript. The method reads each modality (RGB, depth, IR) of a frozen CLIP ViT-B/16 at one transformer block, averages its patch tokens, and feeds the concatenated features to one class-balanced L2-regularized logistic head (2,305 trained parameters). The block of each modality is chosen per held-out dataset by leave-one-source-out (LOSO) validation on the other three MMDG datasets only.

## Reproduce the sample-level results

Regenerate the controlled-comparison LaTeX tables directly from the committed aggregate metrics. This step needs Python and does not require access to the datasets.

```sh
python paper/render_frame_results.py
```

For a full rerun, install `requirements.txt` in a Python environment with a CUDA-capable PyTorch build. Copy `configs/paths.example.json` to `configs/paths.json` and fill in your licensed dataset paths. Keep the original PADISI-Face NPZ filenames so that videos can be associated with subjects for the bootstrap. The evaluator expects all rows from the official split lists.

Copy the `MMDG-Benchmark/` directory from [MMDG++ at e7904a0](https://github.com/lxbuaa/mmdg_plus_plus/tree/e7904a0b5d94fd5c6d512cc5a97aa4232d6ae32f/MMDG-Benchmark) to the root of this repository. For DINO, download the [official ViT-B/16 checkpoint](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth) and save it as `weights/dino_vitbase16_pretrain.pth`.

From the repository root, run:

```sh
python tools/block_search.py --stage extract
python paper/dino_replication.py
python paper/frame_evaluation.py --target C
python paper/frame_evaluation.py --target P
python paper/frame_evaluation.py --target S
python paper/frame_evaluation.py --target W
python paper/frame_evaluation.py --aggregate
python paper/render_frame_results.py
python paper/plot_clean_calibration.py
```

These commands use the committed source-selected block allocations and the archived readout logits in `results/`. The evaluator fits the additional readouts and computes target-EER HTER, AUC, and low-FPR TPR from one score per listed test sample. Each synchronized frame triplet contributes one sample, and PADISI-Face contributes one sample per listed trial. The evaluator also fits thresholds on reserved source subjects, evaluates five paired training masks, and reports constituent target metrics for Protocol 3. The `paper/` scripts include the source selection, calibration partition and held-out WMCA experiments. For the WMCA transfer check, run `paper/acquisition_holdout.py --metadata <Grandtest CSV>` with and without `--thermal` using the synchronized official streams.

The default feature and intermediate results directory is `cache/`. Set `OFCLIP_FEATURE_CACHE` to use an existing compatible feature cache. See `paper/frame_evaluation.json` for the aggregate scores and `paper/floats/` for the generated tables. The scripts and results described below include earlier analyses.

## Reproduce the compute measurements

`paper/allocation_cost.json` contains the raw wall-clock measurements, candidate and fold-fit counts, selected block triplets, and the three inference timing runs per readout and target. Regenerate the cost tables from these measurements with:

```sh
python paper/render_allocation_cost.py
```

To repeat the measurements, first extract the CLIP training features as described above. Run the two stages sequentially with the GPU otherwise idle:

```sh
python paper/measure_allocation_cost.py --stage inference
python paper/measure_allocation_cost.py --stage search
python paper/render_allocation_cost.py
```

The inference stage uses GPU-resident inputs, FP32, and batch size one. The reported search timings are for the CASIA-CeFA held-out split (the default), starting from cached features. The tied and capped unrestricted searches each fit every candidate in each of the three source validation folds. To additionally time the other targets, pass `--targets C P S W` to the search stage. Before repeating the measurements, move the committed JSON to a separate location. The search stage resumes completed split runs recorded in that file.

## Layout

- `lsts/` : data loading, metrics and templates used by the scripts.
- `tools/` : scripts behind the paper's tables and figures.
  - `block_exhaustive.py` : exhaustive LOSO search over the 1,728 block configurations (12 folds each).
  - `block_search_permod.py`, `block_protocols.py`, `block_baseline.py` : shared feature, probe and bootstrap helpers.
  - `strict_protocols.py` : Protocol 1, 2 and 2+ results with per-target selection, shared-block and fixed readouts.
  - `p3_strict.py` : Protocol 3 search in each direction (CW to PS, PS to CW).
  - `strict_bootstrap.py` : paired subject-level and two-level bootstrap, Holm correction.
  - `complexity_strict.py` : GFLOPs, parameters and throughput.
  - `paper_figs_strict.py`, `make_figs_strict.py`, `evidence_ours.py` : figure data and figures.
  - `build_tables_strict.py` : LaTeX tables.
  - `backbone_heads.py` : backbone comparison (frozen ImageNet-21k and DINO encoders).
  - `block_search.py`, `block_stats.py`, `paper_figs.py`, `complexity_ours.py` : earlier analysis scripts kept for reference.
- `results/` : outputs used by the paper.
  - `block_exhaustive/` : LOSO fold results for all configurations and the per-target selections.
  - `block_strict/` : Protocol 1, 2 and 2+ results, bootstrap, complexity and figure data.
  - `block_p3_strict/` : Protocol 3 search and results.
- `configs/paths.example.json` : template for the dataset paths. Copy it to `configs/paths.json` and edit it; that file is not tracked.

## Data

The MMDG datasets (CASIA-CeFA, PADISI-Face, CASIA-SURF, WMCA) are not included. Obtain them from their providers under their own licences, and point `configs/paths.json` at them.

## Environment

See `requirements.txt`. The CLIP package is installed from the OpenAI repository, and the backbone study also needs `open_clip`.

## Notes

- The per-target selection is read from the stored LOSO folds in `results/block_exhaustive/loso_all.jsonl`. It does not use the held-out dataset's training or test images.
- Published values in the paper's comparison tables are copied from the cited papers. They are not reproduced here.
- The manuscript source is not part of this repository.

## License

MIT (see `LICENSE`).
