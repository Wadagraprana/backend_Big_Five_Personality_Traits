# Big Five Personality Prediction from Video: Swin Transformer + Multi-Frame + Ada-DF

Code accompanying the paper *[paper title]* ([authors], 2026).

The notebook predicts the Big Five personality traits (extraversion, neuroticism, agreeableness, conscientiousness, openness) from short video clips. Each trait is treated as a classification problem. Five frames are selected per video. Each frame is encoded with a Swin Transformer together with facial emotion features, and the frame features are aggregated into a video-level representation. Classification uses Ada-DF, a dual-branch head with adaptive label distribution fusion.

The model is built up in five cumulative stages and evaluated under two label schemes, which gives 10 experimental configurations.

| Stage | Labels | Model | Purpose |
|---|---|---|---|
| 1 | 4 classes | Swin + Multi-Frame + Mean Pooling | Baseline |
| 2 | 4 classes | + Frame Attention | Weight informative frames |
| 3 | 4 classes | + Quality-Weighted Loss | Emphasise high-quality frames |
| 4 | 4 classes | + Temporal Transformer | Model relations between frames |
| 5 | 4 classes | + ArcFace Integration | Add facial identity features |
| 6–10 | 3 classes | Stages 1–5 repeated | Reduce label ambiguity |

All stages share the same data, seed, training procedure and fixed hyperparameters.

## Folder contents

| File | Description |
|---|---|
| `model_development_10_stages.ipynb` | Complete pipeline: data preparation, training of the 10 stages, evaluation |
| `README.md` | Method, data setup and reproduction guide |

## Method overview

**Labels.** Continuous trait scores in [0, 1] are discretised into 4 classes using the quartiles (Q1/Q2/Q3) of the full dataset. The 3-class scheme merges the two middle classes (`0→0, 1→1, 2→1, 3→2`).

**Frame selection.** Each video is split into 5 equal segments, and candidate frames are sampled every 5 frames. Candidates are scored by `0.8 · sharpness + 0.2 · alignment`:
- sharpness is the variance of the Laplacian, min–max normalised per video;
- alignment is a symmetry score computed from the MTCNN facial landmarks.

The best frame in each segment is cropped to the detected face and resized to 224×224.

**Per-frame features.**
- Swin-Tiny (`swin_tiny_patch4_window7_224`, ImageNet weights, via `timm`)
- DeepFace 7-class emotion probabilities, projected to 128-d
- ArcFace 512-d identity embedding, projected to 128-d (Stages 5 and 10 only)

**Aggregation.** Frame features are combined by mean pooling (Stages 1 and 6) or by learned frame attention (all other stages). Stages 4, 5, 9 and 10 first pass the frame sequence through a Transformer encoder.

**Loss.** The Ada-DF loss combines:
- cross-entropy on the auxiliary branch;
- a KL term on the target branch towards a fused distribution that mixes per-class average predictions with the auxiliary output;
- a rank regularisation term on the attention weights.

From Stage 3 (and Stage 8) onwards, each sample's loss is weighted by its frame-quality score, in the range [0.2, 1.0].

**Metrics.** For each trait: Top-1 accuracy, and support-weighted precision, recall and F1. Models are selected on the validation **Overall Score**, `0.7 · mean F1 + 0.3 · mean accuracy`, with early stopping (patience 10).

## Data

Experiments use the **ChaLearn First Impressions V2** dataset: 10,000 clips of about 15 seconds each, annotated with Big Five scores. The dataset is not redistributed here and must be obtained from its original source under its licence terms.

The notebook supports two data sources (`DATA_SOURCE` in section 1.1):

| `DATA_SOURCE` | Source | Use |
|---|---|---|
| `"kaggle"` | Original videos plus an annotation CSV | Full experiments |
| `"hf"` | Hugging Face `yeray142/first-impressions-v2` | Pipeline testing only (no trait labels) |

For `"kaggle"`, the notebook searches `/kaggle/input` for `*.mp4` files and for an `annotation*.csv` file containing the columns `video_name`, the five trait names and, optionally, `phase` (`train` / `validation` / `test`). You can also set `LABEL_CSV` to point at the file explicitly.

When no labels are available, `ALLOW_SYNTHETIC_LABELS = True` assigns random labels so the pipeline can be run end to end. Results produced this way are stored under the `synthetic` tag and are not meaningful.

## Requirements

The notebook was developed and run on Kaggle (GPU, internet enabled). The first code cell installs the extra packages:

```bash
pip install datasets deepface tf-keras timm optuna
pip install facenet-pytorch --no-deps
```

It also uses PyTorch, OpenCV, NumPy, pandas, Pillow, matplotlib, seaborn and tqdm, all of which are preinstalled on Kaggle. If `facenet-pytorch` cannot be loaded, face detection falls back to an OpenCV Haar cascade.

A CUDA GPU is strongly recommended. Mixed precision is enabled automatically on CUDA.

## Usage

The notebook has three parts. Every step is resumable: on a re-run, videos, frames, emotion and ArcFace features, and Optuna trials that were already processed are skipped.

**Part 1: Data preparation.** Set `DATA_SOURCE` and `DATA_PROFILE`, then run the cells.
- `DATA_PROFILE = "smoke"` processes a stratified subset of 50 videos.
- `DATA_PROFILE = "full"` processes all videos.

**Part 2: Training.** Choose a `MODEL_PROFILE` in section 2.1:

| Profile | Stages | Epochs | Optuna |
|---|---|---|---|
| `smoke` | 1 | 3 | no |
| `smoke_all` | 1–10 | 2 | no |
| `stage1_full` | 1 | 100 | no |
| `stages_1_5` | 1–5 | 100 | no |
| `stages_6_10` | 6–10 | 100 | no |
| `all` | 1–10 | 100 | no |
| `tune_all` | 1–10 | 100 | yes (20 trials per stage) |

When Optuna is off, each stage uses the fixed per-stage values in `TUNED_HPARAMS` for learning rate, dropout and the Ada-DF threshold. When `TUNE = True`, Optuna searches `lr ∈ [1e-5, 1e-4]`, `threshold ∈ [0.5, 0.9]` and `drop_rate ∈ [0, 0.5]`, maximising the validation Overall Score. The test split is never used during tuning.

**Part 3: Evaluation.** This part reads the saved results and produces:
- the comparison table across stages;
- per-trait F1 heatmaps;
- confusion matrices;
- training curves;
- the change in each metric contributed by each added component.

Part 3 can be run on its own once `results/` exists.

A typical full run is `DATA_PROFILE="full"` → `stage1_full` → `stages_1_5` → `stages_6_10` → Part 3.

## Outputs

Outputs are written to `/kaggle/working` on Kaggle, or to the current directory elsewhere. `<tag>` is `kaggle`, `hf` or `synthetic`.

```
artifacts/
  faces/                     selected face crops (5 per video)
  frames_index.jsonl         selected frames and their scores
  samples.csv                labels and face paths per video
  emotions.npy               [N, 5, 7]
  arcface.npy                [N, 5, 512]
  quality.npy                [N, 5]
  meta.json                  data configuration and label quartiles
results/<tag>/
  stage_XX.json              hyperparameters, validation and test metrics
  stage_XX_history.csv       per-epoch training log
  stage_XX_confusion.npz     test confusion matrix per trait
  comparison_table.csv       summary across stages (Part 3)
checkpoints/<tag>/
  stage_XX_best.pt           best model weights
optuna/<tag>/
  stage_XX.db                Optuna study (SQLite)
```

## Reproducibility

- **Fixed settings:** seed 42; AdamW (weight decay 1e-4); ExponentialLR (γ = 0.95); batch size 4 with 4 gradient-accumulation steps (effective batch size 16); horizontal flip as the only augmentation.
- **Label quartiles:** computed on the full dataset before any subsetting, and saved in `meta.json`.
- **Expected variation:** results can vary slightly between runs and hardware because of non-deterministic GPU kernels and mixed precision. Differences between neighbouring stages are small (about 0.005–0.02), so single-run comparisons should be read with this in mind.

## Citation

If you use this code, please cite:

```bibtex
@article{[key],
  title   = {[paper title]},
  author  = {[authors]},
  journal = {[venue]},
  year    = {2026}
}
```

The per-stage hyperparameters in `TUNED_HPARAMS` and the reference results in `REFERENCE` (Part 3) are taken from [source citation].

## License

[license, e.g. MIT]
