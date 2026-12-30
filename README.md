# CaSLE paper materials

This directory collects the code, trained checkpoints, run configurations, and reported Test results associated with the CaSLE paper. It is organized by the experiments in the manuscript and supplementary material.

## Contents

| Path | Material |
| --- | --- |
| `code/src/` | CaSLE model components, data handling, losses, and evaluation support |
| `code/ablation_src/` | CaSLE structural ablation implementation |
| `code/dag_adapter/` | Task adapter used with the DAG baseline |
| `code/dag_upstream/` | DAG source snapshot and its upstream license |
| `code/training/` | Training and result collection source for the reported experiments |
| `code/historical_joint_protocol/` | Archived training and evaluation source for the supplementary target-disjoint, Train-only-scaler comparison |
| `weights/{knowair,ccaq}/` | Main comparison: CaSLE, CauAir, CauAir with aligned training, and DAG |
| `weights/ablations/` | CaSLE without SER (`a1`), LDA (`a2`), or Spatial Cache (`a3`) |
| `weights/historical_joint_protocol/` | Supplementary target-disjoint and Train-only-scaler comparison |
| `MANIFEST_SHA256.csv` | Inventory with file sizes and SHA-256 checksums |
| `THIRD_PARTY_NOTICES.md` | Attribution and source links for baseline dependencies |

Each main and ablation run contains the selected `best_val_mae.pt`, its `config.json`, and `test_results.json`. Each historical joint-protocol run contains the selected checkpoint and resolved configuration. The three seeds are 42, 2026, and 3407 on both KnowAir and CCAQ.

The main paper results use 24 observed steps, 24 forecast steps, fixed future-meteorology perturbations, and complete indexed Test sets: 2,328 windows on KnowAir and 4,065 on CCAQ. Future true PM2.5 is never a model input. The historical joint-protocol weights correspond to a separate supplementary comparison and must not be mixed with the main results.

The source files preserve implementation identifiers and original experiment settings needed to trace the trained checkpoints. Dataset tensors, split indices, prediction arrays, and figure-generation materials are not included in this collection.

## Data and environment

The manuscript uses the 24-observation/24-forecast-step processed releases distributed with CauAir:

- [KnowAir processed release](https://github.com/PoorOtterBob/CauAir/tree/main/data_knowair/24_24/all)
- [CCAQ processed release](https://github.com/PoorOtterBob/CauAir/tree/main/datagagnn/24_24/all)

The core dependency list is in `code/requirements.txt`. The DAG source snapshot also retains its own `code/dag_upstream/requirements.txt`. Use the dataset files and split indices from the linked releases, then adjust the original training scripts' paths for your environment. This collection does not include a single automated command that reproduces every reported run.

The CauAir implementation and its shared base/metric files are not copied here. To run the CaSLE and CauAir scripts, obtain `src/base/model.py`, `src/models/cauair.py`, and `src/utils/metrics.py` from the [official CauAir repository](https://github.com/PoorOtterBob/CauAir) and place them at the corresponding paths in `code/src/`, `code/ablation_src/`, and `code/historical_joint_protocol/src/` as needed. These are external source dependencies; the archived scripts retain their original imports. The CauAir checkpoints and task-specific comparison scripts remain in this repository.

The supplementary historical-control source has its own dependency list and seed-specific entrypoints in `code/historical_joint_protocol/`. That folder records the code used for the 12 historical-control checkpoints. It excludes the processed dataset tensors and target-disjoint split index arrays; see its README for the source map and limits.

## Third-party source

The DAG baseline snapshot is in `code/dag_upstream/`; its upstream README, commit identifier, and MIT license are retained there. CauAir baseline source is linked from its official repository rather than bundled. See `THIRD_PARTY_NOTICES.md` for provenance. The other code and checkpoint files in this collection correspond to the paper's archived experiments.

For a file-by-file review, `MANIFEST_SHA256.csv` lists every included file except itself. The weight directory contains 54 selected checkpoints: 24 main-comparison runs, 18 structural-ablation runs, and 12 separate historical joint-protocol runs.

## Local paths in the training scripts

Some original training scripts contain absolute paths from the authors' computing environment. Before running a script on another machine, set its data, checkpoint, and output paths to the corresponding local locations. The provided checkpoints and recorded results do not depend on those path strings.
