# Optimizing Modality-Specific Encoder Exits for Domain-Generalized Multimodal Face Anti-Spoofing

Code and results for the paper by Dhimas Arief Dharmawan and Susanto Rahardja.

RGB, depth, and infrared images pass through one frozen CLIP ViT-B/16. Each modality leaves the encoder at its own transformer block. The patch averages at the three exits are concatenated and scored by one linear readout with 2,305 trained parameters. The exits are selected with a Tree-structured Parzen Estimator (TPE) from the leave-one-source-out error, so the target domain is not used. A sensor that is missing at test time is handled by setting its standardized features to zero, without retraining.

## Results

HTER (%), averaged over the targets of each protocol.

| Readout | Protocol 1 | Protocol 2 | Protocol 2+ | Protocol 3 |
|---|---|---|---|---|
| Separate exits (proposed) | 6.59 | 10.53 | 8.21 ± 1.16 | 10.69 |
| Common exit | 8.94 | 11.87 | 10.52 ± 0.30 | 14.55 |
| Block 12 | 10.16 | 15.79 | 15.06 ± 0.69 | 13.93 |

Selected exits (RGB, depth, infrared):

| Target | Exits | HTER (%) | AUC (%) |
|---|---|---|---|
| WMCA | (8, 1, 1) | 4.62 | 99.12 |
| CASIA-SURF | (8, 2, 1) | 5.68 | 98.57 |
| PADISI-Face | (10, 7, 3) | 6.13 | 99.00 |
| CASIA-CeFA | (9, 2, 1) | 9.94 | 96.70 |
| Protocol 3, CW to PS | (4, 8, 9) | 6.88 | 98.06 |
| Protocol 3, PS to CW | (10, 2, 9) | 14.50 | 94.16 |

## Run without data or a GPU

The source-domain errors of all 1,728 triplets are stored in `results/source_folds/clip`, so the selection can be repeated directly:

```sh
pip install -r requirements.txt
python scripts/search_tpe.py             # exits selected by TPE, compared with the exhaustive winner
python scripts/selection_stability.py    # margins, and winners after omitting one source fold
```

The order of the TPE trials can differ slightly between platforms because of floating-point rounding. This changes the statistics of single runs. In our check on a second platform, the selected exits were the same.

## Full reproduction

1. Obtain CASIA-CeFA, PADISI-Face, CASIA-SURF, and WMCA from their providers. They are not distributed here.
2. Copy the `MMDG-Benchmark/` protocol lists from [MMDG++](https://github.com/lxbuaa/mmdg_plus_plus) to the root of this repository.
3. Copy `configs/paths.example.json` to `configs/paths.json` and enter the dataset folders. Keep the original PADISI-Face file names, because they contain the subject identities.
4. For the DINO experiment, save the [official ViT-B/16 checkpoint](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth) as `weights/dino_vitbase16_pretrain.pth`. The `clip` package downloads the CLIP weights.

| Step | Command | Output |
|---|---|---|
| Extract features | `python scripts/extract_features.py --encoder clip` | `cache/clip` |
| Score all triplets on the source domains | `python scripts/score_triplets.py` | `results/source_folds/clip` (included) |
| Select the exits with TPE | `python scripts/search_tpe.py --evaluate` | `results/tpe.json` |
| Separate exits, common exit, and block 12 under Protocols 1, 2, 2+, and 3 | `python scripts/evaluate.py` | `results/benchmark.json` |
| Bootstrap intervals and AUC by attack type | `python scripts/intervals_and_attacks.py` | `results/intervals_and_attacks.json` |
| Selection stability | `python scripts/selection_stability.py` | `results/selection_stability.json` |
| GFLOPs and throughput | `python scripts/measure_cost.py` | `results/cost.json` |
| Patch contributions | `python scripts/render_spoof_evidence.py` | `results/fig_spoof_evidence.pdf` |

The DINO comparison uses the same steps:

```sh
python scripts/extract_features.py --encoder dino
python scripts/score_triplets.py --encoder dino --splits C P S W
python scripts/dino.py                   # results/dino.json
```

## Additional controls

`python scripts/controls.py --bootstrap` repeats the CLIP comparison with at most 9, 11, or 15 executed blocks in total, and adds a structure in which depth and infrared share one exit. `python scripts/controls.py --encoder dino` does the same for DINO with at most 11 blocks. These controls are not part of the paper. The configuration in the paper uses no limit, because choosing a limit from these results would require target data.

## Notes

Features are stored in `cache/`. Set `OMSEE_CACHE` to use another folder. Rerunning a script replaces its result file. To score the CLIP triplets again, first move `results/source_folds/clip`, because `score_triplets.py` skips stored triplets.

## Layout

- `omsee/encoder.py`: frozen CLIP and DINO encoders with the patch average after each block
- `omsee/readout.py`: linear readout, missing modalities, source-only objective, and selection
- `omsee/data.py`, `omsee/metrics.py`, `omsee/subjects.py`: data loading, HTER and AUC, subject resampling
- `scripts/`: one script for each experiment
- `results/`: stored results. `controls_clip.json`, `controls_dino.json`, and `bootstrap.json` hold additional controls that the paper does not report

GFLOPs count multiplications and additions separately. Results of the other methods in the paper are taken from their publications.

## License

MIT, see [LICENSE](LICENSE). The datasets, the protocol lists, and the pretrained weights have their own licenses.
