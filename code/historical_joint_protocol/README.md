# Supplementary historical joint protocol

This source corresponds to the manuscript's supplementary comparison that jointly uses target-disjoint Train/Val/Test indices and a Train-only target scaler. It is separate from the main fixed-noise protocol. The selected checkpoints and resolved configurations are in `weights/historical_joint_protocol/`.

The archived seed-42 runs used `scripts/train_seed42.py` and `scripts/evaluate_seed42.py`. The seed-2026 and seed-3407 runs used `scripts/train_other_seeds.py` and `scripts/evaluate_other_seeds.py`. Their common CaSLE `src/` files, four model/dataset configurations, training lock files, and dependency list are included here. These files are copies of the archived experiment source, with only the entrypoint filenames changed for clarity. The shared CauAir base, baseline model, and metrics files are external dependencies linked in the repository-root README.

`scripts/prepare_data.py` and `scripts/preflight.py` document the data preparation and checks. The processed tensors and target-disjoint split indices are not bundled, consistent with the paper-materials package scope. The original scripts expect the authors' directory layout, so their paths must be adjusted before use. The saved weights are the archived outputs; no new training or evaluation was performed to prepare this folder.
