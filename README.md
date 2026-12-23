# Driver Drowsiness: ViT Eye-State Classification with an Arduino Alert Prototype

Code, logs, results and model for the paper:

> M. W. Tagy, K. I. Shaheen, A. M. H. ElShazly, A. A. M. Takrony, H. ElSayed,
> D. Alkamr, M. Ashraf, and A. A. H. Ahmed, *Fine-Tuned Vision Transformer for
> Open/Closed Eye-State Classification with a Low-Cost Arduino Alert
> Prototype: A Replication and System-Integration Study*, Egypt-Japan
> University of Science and Technology, 2026.

A ViT-Base model (`google/vit-base-patch16-224`) is fine-tuned on the MRL Eye
Dataset to classify eyes as open or closed. The classifier drives a webcam
prototype (Haar-cascade face detection, a closed-eye counter, and an Arduino
Uno LED/buzzer module).

## At a glance

- **What it does:** watches a driver through a webcam, classifies each eye as
  open or closed with a fine-tuned Vision Transformer, and escalates sustained
  closure from an on-screen Warning to an Arduino alarm (LEDs and buzzer).
- **Accuracy:** 99.23% on the dataset's original test split, and **98.37%**
  when every person is tested on a model that never saw them (subject-disjoint
  five-fold cross-validation). Full table in [Key results](#key-results).
- **End to end:** on scripted video, all 60 posed eye closures raised a Warning
  (median 0.27 s), and every closure of 1.5 s or longer triggered the Arduino
  module's Critical alarm. The module's response was emulated from the logged
  PC states with the released firmware logic, not measured on the hardware.
- **Speed:** 22 ms per 1280×720 frame (median, RTX 3050 Ti); the recorded live
  sessions ran at 27–29 FPS. The demo falls back to the CPU when no CUDA GPU is
  present.
- **Reproducible:** every log, per-image prediction, split manifest and
  statistic behind the paper is in this repository, with unit tests and
  SHA-256 checksums, so the paper's numbers can be recomputed without a GPU or
  the dataset.

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B["Face tracker (YuNet)<br/>level eye crops"]
    B --> C["ViT-Base classifier<br/>open / closed"]
    C --> D["Closed-eye counter<br/>Warning at 10 · Critical at 15"]
    D -- "serial, 9600 baud<br/>state 0 / 1 / 2" --> E["Arduino Uno<br/>LEDs + buzzer"]
```

| State | Triggered when | Arduino module |
|---|---|---|
| 0 — Normal | eyes open | green LED |
| 1 — Warning | closed-eye counter reaches 10 | yellow LED, slow beep |
| 2 — Critical | closed-eye counter reaches 15 | red LEDs flash, rapid beep |

The counter rises by one on each closed-eye frame and falls by one on each
open-eye frame, so an ordinary blink does not build up to an alert. The
firmware holds each state long enough to be seen: Warning lasts at least 1 s
before escalating and 2 s before returning to Normal. The paper's evaluation
used Haar-cascade face detection; the current `demo.py` uses the YuNet tracker
in `face_tracker.py`, which keeps the face through head tilts and turns.

## Quick start (live demo)

You need Python 3.11, a webcam and, ideally, an NVIDIA GPU.

```bash
git clone https://github.com/Mohamed-Tagy/Driver-Drowsiness.git
cd Driver-Drowsiness
# Install PyTorch for your CUDA version first (https://pytorch.org), then:
pip install -r code/requirements.txt
```

1. Download `model_weights.zip` from the
   [v1.0 release](https://github.com/Mohamed-Tagy/Driver-Drowsiness/releases/tag/v1.0)
   and unzip it into `checkpoint/`.
2. In `code/demo.py`, set `MODEL_PATH = "checkpoint"`. The default points at
   the folder the training run wrote to.
3. From the repository root, run:

```bash
python code/demo.py
```

Keys: `q` quit · `s` screenshot · `r` reset counters · `f` toggle frame
skipping · `a` reconnect the Arduino.

**Optional Arduino alert module:** flash `code/drowsiness_receiver.ino` to an
Arduino Uno wired as pin 13 green LED, pin 12 yellow LED, pins 11 and 10 red
LEDs, pin 9 active buzzer. The demo finds the board's serial port on its own.

## Tech stack

Python · PyTorch · Hugging Face Transformers (ViT-Base,
`google/vit-base-patch16-224`) · OpenCV (YuNet face detection) · Arduino (C++)
· pyserial · NumPy / SciPy · pytest

## Key results

| Evaluation | Test accuracy | Closed eyes classified as open |
|---|---|---|
| Original image-level split (selected model, Exp. 3) | 99.23% (subject-bootstrap 95% CI 98.86–99.47) | 0.93% |
| Exp. 1 ViT-Tiny / Exp. 2 ViT-Base (re-evaluated checkpoints) | 99.20% / 99.21% (no significant difference, McNemar p ≥ 0.69) | 0.98% / 0.74% |
| Original split, control run of the new script | 99.19% | 0.83% |
| Subject-disjoint, unseen people (3 random splits) | 98.41 ± 0.65% (97.71–98.99) | 1.81 ± 1.00% |
| **Subject-disjoint 5-fold CV, every person tested once (pooled)** | **98.37%** (subject-bootstrap 95% CI 97.81–98.88; folds 98.39 ± 0.67) | **1.63%** |

In the original split, every test subject also appears in training. On people
not seen during training, accuracy is lower and varies by person (92.9–100%).

**System on scripted video** (5 indoor participants + 1 with sunglasses, paper Table XIII):
all 60 posed eye closures (0.5–5 s) raised Warning on the PC after a median
0.27 s; the Arduino module's Critical alarm followed every closure ≥ 1.5 s
after a median 1.27 s. Alerts also fired during slow blinks, half-closed eyes,
yawning, downward glances and eye rubbing; the Haar face detector lost 74% of
tilted-head frames; with sunglasses the output was unrelated to eye state.
Processing: 22.0 ms per 1280×720 frame (median, RTX 3050 Ti).
These are static eye-state and posed-closure results, not validated drowsiness
detection.

## Model weights

`checkpoint/` contains the model configuration and image-processor settings.
The weights are too large for a normal Git file and are attached to the
[Releases page](https://github.com/Mohamed-Tagy/Driver-Drowsiness/releases)
as `model_weights.zip` (318 MB; SHA-256
`bd7b8586c0b5e142790df845bd3267d64aa4b2b772baf9f309010e0d62a88bf2`).
Unzip it into `checkpoint/`; the extracted `model.safetensors` is listed in
`SHA256SUMS.txt`. Then load the model:

```python
from transformers import AutoImageProcessor, AutoModelForImageClassification
processor = AutoImageProcessor.from_pretrained("checkpoint")
model = AutoModelForImageClassification.from_pretrained("checkpoint")
# id2label: 0 = awake (open eyes), 1 = sleepy (closed eyes)
```

## Contents

| Folder | What | Paper section |
|---|---|---|
| `code/` | `train.py` (Hugging Face Trainer pipeline, Experiment 2), `augmentation.py` (offline 6× augmentation), `demo.py` (real-time prototype; now with the improved face tracker `face_tracker.py` + `models/face/` YuNet model), `requirements.txt`, Arduino firmware (corrected: a queued Critical is cancelled when the PC returns to the displayed state) | Materials and Methods |
| `code/subject_disjoint/` | Subject-disjoint split, training and aggregation scripts; checkpoint re-evaluation (`evaluate_checkpoints.py`) and paired statistics (`paired_stats.py`) | Subject-Disjoint Evaluation; ViT Configurations |
| `subject_disjoint_runs/` | Control run (original split), three random subject-disjoint runs and the five cross-validation folds: configs, per-epoch history, logs, per-image predictions, metrics; `summary.md`, `kfold5_summary.json` | Subject-Disjoint Evaluation |
| `tests/` | Unit tests of the statistics, firmware emulation and event scoring (`python -m pytest tests -q`) | |
| `checkpoint_eval/` | Per-image test predictions of every re-evaluated checkpoint, metrics, McNemar tests, Wilson and subject-bootstrap intervals (`paired_stats.json`) | ViT Configurations; Selected Model |
| `code/video_eval/` | Recording protocol, pipeline runner (`--detector haar` = paper, `tracker` = current demo), MediaPipe reference annotation, labelling, event scorer, firmware emulator | System-Level Evaluation on Video |
| `video_eval_results/` | Per-frame system outputs, reference eye-closure scores, scenario windows, labels and event scores of the six sessions (no video, audio or images, to protect the participants) | System-Level Evaluation on Video |
| `logs/` | Training logs of the ViT experiments (including the earlier patience-3 run and both ViT-Tiny runs) and two demo sessions | ViT experiments |
| `results/` | Confusion matrices, training curves and GPU monitor of the selected run | Selected-model results |
| `checkpoint/` | Selected ViT-Base checkpoint (epoch 12): configuration files here, weights in the Release | Selected-model results |
| `manifests/` | Per-image train/val/test assignment for the original split and the three subject-disjoint splits; subject-overlap audit | Partitioning; Subject-Disjoint Evaluation |
| `ENVIRONMENT.md` | Hardware and software versions | Training Configuration |
| `SHA256SUMS.txt` | Checksums of every file, including the released weights | |

## Experiment-to-log mapping

| Paper | Model | Training data | Log |
|---|---|---|---|
| Exp. 1 | ViT-Tiny (`WinKawaks/vit-tiny-patch16-224`) | MRL | `logs/training_20260406_215623.log` (reported run; an identical earlier run, `logs/training_20260331_213932.log`, had its checkpoint overwritten) |
| Exp. 2 | ViT-Base (`google/vit-base-patch16-224`) | MRL | `logs/training_combined_20260412_120715.log` (file name from the shared training script; data directory `data/MRL`) |
| Exp. 3 | ViT-Base | MRL Augmented | `logs/training_final_20260419_004212.log` |
| Subject-disjoint + control | ViT-Base | MRL | `subject_disjoint_runs/full_run.log` and the per-run folders |

## Data

The MRL Eye Dataset (Media Research Lab, VSB – Technical University of
Ostrava, http://mrl.cs.vsb.cz/eyedataset) is not redistributed here. The
experiments used its pre-split Kaggle redistribution
(https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset), which ships
`train/`, `val/` and `test/` folders (per class: 20% test, then 75/25
train/val, seed 42). `manifests/kaggle_split.csv` lists the partition of every
image. File names keep the MRL format `s0001_00014_0_0_0_0_0_01.png`, where
`s0001` is the subject.

## Reproducing the paper's statistics from this repository (no GPU, no data download)

Run from the repository root (Python 3.11 with `numpy`; nothing else is needed):

```bash
# Accuracies, Wilson and subject-bootstrap intervals, McNemar tests (ViT Configurations)
python code/subject_disjoint/paired_stats.py
# Five-fold subject cross-validation summary (Subject-Disjoint Evaluation, Table XII)
python code/subject_disjoint/kfold_summary.py
# Unit tests of the analysis code (needs pytest)
python -m pytest tests -q
# Video evaluation on the PC (Table XIII, PC column)
python code/video_eval/score_events.py --dir video_eval_results
# Alert module with the released firmware (Table XIII, module column)
python code/video_eval/emulate_firmware.py --src video_eval_results --dst module_out --fixed
python code/video_eval/score_events.py --dir module_out
```

Re-running the video pipeline itself needs the recordings, which are not
released; `code/video_eval/run_pipeline.py --video ... --resize 1280x720
--model checkpoint` with the released weights reproduces the per-frame files.

## Reproducing the subject-disjoint evaluation

```bash
python code/subject_disjoint/make_subject_split.py --data-root data --seeds 42 43 44 --write-kaggle-manifest
python code/subject_disjoint/train_subject_disjoint.py --data-root data --manifest manifests/split_seed42.csv --model vit-base --train-set base --batch-size 8 --grad-accum 4 --epochs 10 --patience 3 --seed 42
python code/subject_disjoint/aggregate_results.py --runs subject_disjoint/runs
```

See `code/subject_disjoint/README.md` for details. Add
`--allow-subject-overlap` only for the control run on `manifests/kaggle_split.csv`.

## Known gaps

- The script that produced the Experiment 3 log (fused AdamW, BF16, cosine
  schedule) was not preserved. Its log records the data and optimization
  settings but not the online augmentation that was applied. The
  subject-disjoint evaluation uses a new script,
  `code/subject_disjoint/train_subject_disjoint.py`, validated by a control
  run on the original split (99.19% vs 99.21% for Experiment 2).
- An earlier run identical to Exp. 3 except for early-stopping patience 3
  (`logs/training_final_20260418_193612.log`) reached the same 99.23%; its
  re-evaluated predictions are in `checkpoint_eval/exp3earlier_*`.
- The Arduino timing in the video evaluation is emulated from the logged PC
  states (`code/video_eval/emulate_firmware.py`), not measured on hardware.
- `augmentation.py` does not seed its two random variants, so the exact
  augmented images cannot be regenerated; `train_subject_disjoint.py` seeds
  them.
- No logs exist for two of the ResNet50 runs reported by a sub-team
  (57.75% and 99.03%); the CNN baseline code is kept by the sub-teams.
