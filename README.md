# Close-Range Metric Distance with MapAnything

CS541 team project: RGB-only distance measurement with lightweight adapters on a frozen pretrained MapAnything model.

Given one or more photographs of a static scene, the model predicts metric 3D point maps. We measure the Euclidean distance between two annotated endpoints in the reference image. Ground-truth distances supervise training and evaluation; they are **not inputs to inference** and are not used for test-time scale alignment.

The project implements scale correction (A), view-level attention bias (B), joint adaptation (AB), scene-level mixed-data training, and accuracy and cross-view subset stability evaluation.

## 1. Model and training objective

```text
RGB views → frozen image encoder → info sharing → prediction heads → metric point maps
                                      ↑                  ↑
                            B: view attention bias    A: scale correction
                                                                  ↓
                                               reference endpoints → distance
```

**Module A — input-conditioned scale correction.** A reads global scale tokens and fused local patch features. A query derived from the global feature attends to local features; an MLP predicts a scalar log correction. The factor `exp(z)` multiplies the predicted scale before metric geometry is formed in `MapAnything.downstream_head`. The final layer is zero-initialized, so the initial factor is 1. One factor is shared across views in an input group. Implementation: `src/close_range/models/scale_correction.py` and the hook in `third_party/map-anything/mapanything/models/mapanything/model.py`.

**Module B — view-level attention bias.** B pools patch tokens within each view and applies LayerNorm and an MLP. Scores are centered across the group's views and added to attention **logits**, before softmax, in global cross-view attention. Patch/register key tokens share their view's score; extra global tokens receive zero bias. This does not directly add scores to image features. With one view, the centered score is zero. Implementation: `src/close_range/models/view_fusion.py` and modified attention code in `third_party/uniception/`.

**One scene, several groups, one optimizer update.** Every group retains the reference image. For N > 1 images, the dataset samples `min(N - 1, 3)` distinct groups from the `2^(N-1) - 1` nonempty support subsets. Group size varies; the cap of three limits the number of groups, not images per group. Training groups change with the epoch; validation groups remain fixed. Single-image scenes use one group.

For group g, endpoint pair k, predicted distance d[g,k], and target y[k]:

```text
L_distance    = mean over groups/pairs of (log(d[g,k]) - log(y[k]))²
L_consistency = mean over distinct group pairs/pairs of
                (log(d[g,k]) - log(d[h,k]))²
L_total       = L_distance + lambda * L_consistency
```

The consistency term is zero with only one group. Each group is supervised separately; distances are not averaged into one answer before supervision. Main runs use lambda=0 for A and 0.1 for B/AB. Original model weights remain frozen; only selected adapters are updated. A uses a direct backward pass. B/AB recompute groups individually and accumulate gradients before one scene-level update to reduce peak memory. Frozen encoder features are cached per image in a process-local temporary directory; fusion outputs are not cached.

## 2. Repository layout

| Path | Purpose |
|---|---|
| `src/close_range/models/` | A/B adapters and portable adapter weight loading |
| `src/close_range/training/` | Dataset, loss, trainer, encoder cache, checkpoints |
| `src/close_range/data_split.py` | Mixed-source grouping and leakage checks |
| `src/close_range/evaluation/` | Test inference, accuracy summaries, subset stability |
| `scripts/phone/`, `scripts/graspnet/`, `scripts/tartanair/` | Source-specific data preparation |
| `scripts/tools/` | Split generation, staged training/evaluation, checks |
| `configs/` | Fixed train/validation/test manifest lists |
| `third_party/` | Vendored model code, including adapter integration changes |
| `tests/` | Automated checks |
| `docs/` | Additional implementation notes; some are in Chinese |

The source ZIP excludes Git history, datasets, trained weights, caches, and generated predictions. These must be supplied separately when reproducing experiments. Retain the vendored code and its license files; replacing it with an unmodified upstream installation removes the adapter hooks.

## 3. Installation

Run commands from the project root. The tested local setup uses Python 3.12 on macOS:

```bash
bash scripts/tools/setup_env.sh
source .venv/bin/activate
python scripts/tools/check_environment.py
```

Set `PYTHON312_BIN` if Python 3.12 is installed at a custom path. The setup script creates a project virtual environment and installs `requirements-macos-py312.txt`. This file is a **macOS environment snapshot**, not a universal CUDA/Colab lock file. For NVIDIA systems, install a compatible PyTorch/CUDA environment and the project dependencies, including the editable vendored MapAnything package; run the environment check before training. Do not assume the Mac pins are suitable for every platform.

The wrapper `bash scripts/local.sh ...` selects the project interpreter, sets import paths and cache directories, then runs Python. Use `PYTHON_BIN` to override the interpreter. Commands below use `--device mps`; use `cuda` for a compatible NVIDIA GPU or `cpu` for CPU execution.

The base model is `facebook/map-anything`, pinned by `REVISION` in `src/close_range/common.py`. First use may download base weights and the DINOv2 encoder. `HF_HOME` and `TORCH_HOME` control their caches. Adapter exports do not contain the full base model, so base weights must remain available locally or be downloaded.

## 4. Prepare or restore data

If data are already processed and annotated, restore these directories under the project root and skip preprocessing:

```text
data/
  processed/{graspnet,phone,tartanair_v2}/...    # RGB inputs
  annotations/{graspnet,phone,tartanair_v2}/...  # reference endpoints and metric targets
  manifests/{graspnet,phone,tartanair_v2}/*.json # paths, reference view, dimensions, hashes
```

Also restore the Phone distance configuration (normally `data/raw/phone/distances.conf`, or the path recorded as `distance_config` in each manifest). Phone evaluation checks it against the saved annotations. Raw images are not required for evaluation, but this configuration is.

Manifest paths must resolve to the restored files. Directory names and the manifest's `source` field need not match: `tartanair_v2` is a processing-directory name, while its manifests may identify the source as `tartanair`. Do not rename a source merely to match a directory.

For new Phone scenes, put unmarked originals in `data/raw/phone/scene-XXX/`, record the measured endpoint distance in `data/raw/phone/distances.conf`, then run:

```bash
bash scripts/local.sh scripts/phone/prepare.py
bash scripts/local.sh scripts/phone/annotate.py
```

Preparation handles image orientation, RGB conversion, resizing/cropping and manifest creation. Annotation selects the two endpoints on the **processed reference image** and writes JSON labels plus a preview; marked previews are not model inputs. Explicit distance units (`cm`, `mm`, `m`, `in`) are recommended; unitless values use inches. Annotation is interactive and requires a graphical display.

For already downloaded and extracted GraspNet data in `data/raw/graspnet/scenes/`:

```bash
bash scripts/local.sh scripts/graspnet/prepare.py
```

GraspNet distances are generated from aligned depth and camera intrinsics, rather than manual clicks. TartanAir preparation is in `scripts/tartanair/prepare_v2.py`; inspect its `--help` for the raw-data layout and options. For the paper's processed TartanAir samples, restore the supplied processed data instead of regenerating a potentially different sample set. Depth, intrinsics, and poses are used offline for labels/sample construction, not as model inputs.

Preparation refuses conflicting outputs to protect annotation coordinates. Missing images, stale manifests, or changed image hashes must be resolved before splitting; creating empty folders does not repair the data.

## 5. Mixed-source split

For the reported experiment, restore the original `configs/local_mixed_split.json` **and its matching data**. Preserve that split for model comparison. To create a new experiment split:

```bash
bash scripts/local.sh scripts/tools/make_split.py \
  --manifests data/manifests/graspnet data/manifests/phone data/manifests/tartanair_v2 \
  --output configs/new_mixed_split.json \
  --seed 443
```

The output must not already exist. Sources are read dynamically from JSON. Independent groups use `split_group` when provided, otherwise original scene and trajectory information. GraspNet scenes 0100–0189 are held out for testing; the earlier scenes use an 80/20 train/validation split. Other sources use approximately 70/15/15 by independent group. Development scenes are reserved for validation. Image hashes and group identities are checked for cross-split leakage. Validation can take time because files and hashes are checked.

The paper's split contains:

| Source | Train samples | Validation samples | Test samples | Test pairs |
|---|---:|---:|---:|---:|
| GraspNet | 80 | 20 | 90 | 900 |
| Phone | 42 | 9 | 9 | 9 |
| TartanAir | 72 | 10 | 14 | 130 |
| Total | 194 | 39 | 113 | 1,039 |

TartanAir samples come from a 4/1/1 trajectory split; multiple samples/pairs within one trajectory are not independent scenes. The selected distance segments are approximately 5–100 cm, so this set is not a comprehensive long-range benchmark.

## 6. Train A, B, and AB

The staged runner first times one epoch of each variant, then starts fresh A/B runs of 30 epochs each, merges their selected adapter weights, and trains AB for 10 epochs:

```bash
bash scripts/local.sh -u scripts/tools/run_training_stages.py \
  --split configs/local_mixed_split.json \
  --run-root checkpoints/my_run \
  --device mps \
  --learning-rate 0.0005 \
  --validation-interval 3 \
  --seed 443
```

Use a new run directory. Benchmark checkpoints do not initialize the formal A/B runs. Outputs include `benchmark/`, `train/A/`, `train/B/`, `AB_init/`, `train/AB/`, and `timings.json`. Each epoch prints timing. Main training uses AdamW, zero weight decay, gradient clipping at 1.0, and validation every three epochs plus the final epoch. Best checkpoints minimize aggregate validation **mean relative error**, not test error or validation loss.

For an individual run:

```bash
bash scripts/local.sh -u src/close_range/training/main.py \
  --variant B \
  --split configs/local_mixed_split.json \
  --output-dir checkpoints/my_B \
  --device mps --epochs 30 --learning-rate 0.0005 \
  --consistency-weight 0.1 --validation-interval 3 --seed 443
```

`--init-from` loads adapter weights with a new optimizer; `--resume` loads a full training checkpoint. They are different operations. `--no-encoder-cache` disables the default cache for comparisons. The cache is temporary and process-local; it is not a persistent trained model. B/AB can require substantially more memory and time than A despite training few parameters, because gradients pass through the fusion network.

Each variant directory contains:

- `model_best.pt` and `model.pt`: selected and latest inference adapter exports.
- `model_config.json`: adapter architecture and pinned base model revision.
- `training_config.json`: training settings.
- `checkpoints/best.pt`, `checkpoints/latest.pt`: full training-state checkpoints for resuming.
- `metrics/epoch_*.json`: recorded training/validation metrics and timings.

Share adapter weights **with their configuration**, not a weight file alone. Repeated epochs reuse memory; the number of epochs does not multiply simultaneous GPU memory demand.

## 7. Evaluate held-out data

For existing trained weights, no retraining is needed. Run a preflight first:

```bash
bash scripts/local.sh scripts/tools/run_evaluation_stages.py \
  --train-root checkpoints/staged_20261127_034806/train \
  --split configs/local_mixed_split.json \
  --name paper_test_recheck --device mps --seed 443 --dry-run
```

Then run the same command without `--dry-run`. For your new training run, replace `--train-root` with `checkpoints/my_run/train`.

The runner reads only the split's `test` entries and evaluates baseline, A, B, and AB with single-image and full multi-view input. Here **M0 = baseline/single** and **M1 = baseline/multi**; these are input conditions, not extra trained adapters. It then evaluates subset stability with the same reference endpoints, subset sizes 2 and 3, a maximum of six sampled subsets, and inclusion of the full group.

Outputs are under `outputs/eval/<name>/`:

- `results.csv`: per-pair accuracy and validity.
- `summary.csv`: accuracy by source, model, mode, and distance bin.
- `stability/results.csv`, `stability/stability_scenes.csv`, `stability/stability_summary.csv`: subset predictions and stability summaries.
- `evaluation_inputs.json`: weight/config/split fingerprints and settings.
- `predictions/`: large reusable geometry outputs.

Use a new evaluation name when weights, split, or protocol change. The runner checks fingerprints before reusing results.

**Metric definitions:** relative error is `abs(predicted - true) / true`. Median relative error uses valid predictions. `within_20pct` is the paper's Success@20%; `within_10pct` and legacy `success_10pct` fields report the stricter 10% threshold. Invalid predictions count as failures among processed eligible pairs. Entire failed scenes are reported separately by the summarizer: require `failed_scenes=0` before treating the summary as a complete test-set result. CV uses population standard deviation divided by mean prediction for each endpoint pair, then reports the median across pairs; pairs with fewer than two valid subset predictions are excluded. Low CV means agreement, not necessarily accuracy.

## 8. Main paper results

Multi-view median relative error (%), as reported in the final paper:

| Source | Baseline | A | B | AB |
|---|---:|---:|---:|---:|
| GraspNet | 396.7 | 11.2 | 118.4 | 10.3 |
| Phone | 70.7 | 5.9 | 33.3 | 35.4 |
| TartanAir | 13.3 | 18.0 | 14.6 | 17.5 |

A substantially improves the selected GraspNet and Phone measurements. AB is not uniformly better than A; TartanAir shows negative transfer for A/AB. Stability improvements do not guarantee accuracy improvements. Phone has only nine test scenes, and TartanAir has only one held-out trajectory. These results do not establish general preservation of long-distance geometry.

The main training run is `staged_20261127_034806`; its selected epochs are A/30, B/21, and AB/3. Reproduction requires the matching split, processed images, annotations, base revision, and adapter checkpoints. The paper's additional fixed-scale, learning-rate, and consistency-weight comparisons are separate experiments; the main evaluation runner does not automatically reproduce every paper table. A consistency-weight ablation requires separately trained checkpoints, not changing lambda during evaluation.

## 9. Checks and troubleshooting

```bash
bash scripts/local.sh -m unittest discover -s tests
```

Some checks require installed model dependencies; this is not a substitute for a complete data and checkpoint validation. `scripts/tools/check_encoder_cache.py` provides a dedicated cache comparison entry point.

- **Missing data:** restore all paths referenced by the split and manifests, including annotations.
- **Output exists:** use a new output directory or explicitly resume; do not delete useful checkpoints merely to bypass a guard.
- **Out of memory:** confirm the current trainer is used. Encoder caching and B/AB group recomputation reduce cost but do not guarantee a fit on every GPU. Exiting a previous training subprocess normally releases its GPU allocations.
- **Different results:** compare checkpoint and split hashes, image/annotation versions, input mode, subset seed, validity policy, and software/device versions before comparing metrics.

## 10. Upstream code and attribution

This project builds on MapAnything and UniCeption. Preserve upstream notices and licenses in `third_party/map-anything/LICENSE` and `third_party/uniception/licenses/`. The vendored MapAnything revision is recorded in `third_party/upstream.json`; pretrained weight revision is recorded separately in model configuration. GraspNet and TartanAir retain their original dataset terms. A source archive omits version-control metadata, but does not change code attribution or any course-required disclosure of tool assistance.
