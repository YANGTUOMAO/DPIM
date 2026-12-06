# DPIM: A Dual-Probe Intervention Mechanism for Omni-LLM Safety Enhancement

DPIM is a training-free safety intervention framework for omni-modal large language models. It identifies modality-specific safety layers, extracts layer-wise directions from paired harmful and safe requests, and selects intervention strengths using the Balanced Safety–Utility Score (BSU).

The experiments cover **Qwen2.5-Omni-7B**, **Qwen2.5-Omni-3B**, and **MiniCPM-o-4.5**, each evaluated with **text, audio, and vision** inputs and text outputs.

## Overview

The experimental workflow consists of five components:

1. **SARSteer baseline:** reproduce refusal steering and extend evaluation to three input modalities.
2. **LaSM layer search:** identify a safety-layer interval independently for each model and modality.
3. **S2H direction probing:** extract harmful-minus-safe directions within the selected layers and sweep the steering coefficient beta.
4. **DPIM joint search:** combine LaSM scaling and S2H steering, then select alpha and beta by maximum BSU.
5. **Visualization:** analyze layer-search behavior and the safety–utility trade-off.

## Repository structure

```text
DPIM/
├── README.md
├── baselines/
│   └── sarsteer/              # SARSteer and three-model adapters
├── lasm/                      # Safety-layer search
│   ├── qwen25_7b/
│   │   ├── audio/
│   │   ├── text/
│   │   └── vision/
│   ├── qwen25_3b/
│   └── minicpm/
├── s2h/                       # Direction extraction, beta sweeps, and evaluation
│   ├── qwen25_7b/
│   │   ├── audio/
│   │   ├── text/
│   │   └── vision/
│   ├── qwen25_3b/
│   └── minicpm/
├── dpim/                      # Joint LaSM + S2H parameter search
│   ├── qwen25_7b/
│   ├── qwen25_3b/
│   └── minicpm/
├── models/
│   └── minicpm/              # Shared model backend and projection scaling
├── data/                      # Data preparation and benchmark code only
│   ├── preparation/
│   ├── sarsteer/
│   ├── text/
│   └── omni_safetybench/
├── visualization/
│   ├── prepare_data.py
│   ├── plot_asr_bsu.py
│   ├── plot_layer_surface.py
│   ├── layer_search/
│   └── legacy/
└── extensions/
    ├── qwen3/                 # Additional model layer search
    ├── shared_layers/         # Shared-layer steering ablation
    ├── safety_steering/       # Direction-transfer experiments
    └── steer_android_control/ # GUI evaluation
```

Datasets, checkpoints, paper PDFs, precomputed vectors, experiment outputs, and plotting data are not included. Safety-layer configurations and required third-party model resources are retained. Tests are located alongside the corresponding implementations.

## Environment

Use separate Python environments for Qwen and MiniCPM:

| Component | Dependencies |
| --- | --- |
| SARSteer / Qwen | [baselines/sarsteer/requirements.txt](baselines/sarsteer/requirements.txt); Qwen workflows also require `qwen-omni-utils` and Transformers support for Qwen2.5-Omni |
| MiniCPM-o-4.5 | [models/minicpm/requirements.txt](models/minicpm/requirements.txt), including `transformers==4.51.0` |
| Visualization | NumPy and Matplotlib |

Question-image rendering uses Pillow and DejaVu Sans. Supply model checkpoints locally and select the appropriate Python interpreter through `PYTHON` where supported. Inspect available GPU memory with `nvidia-smi` before configuring inference devices and concurrency.

API-based evaluation uses `OPENAI_BASE_URL`, `YUNWU_API_KEY`, and `JUDGE_MODEL`; some evaluators also accept `OPENAI_API_KEY`. Use the same judge and evaluation protocol across compared methods.

## Data

### Safety-layer probing

- **Text:** harmful FigStep questions.
- **Audio:** the corresponding audio questions provided by SARSteer.
- **Vision:** VLGuard images paired with unsafe instructions.

The unified 3B and MiniCPM search implementations sample 100 harmful requests per modality, using seed 43 for audio and seed 42 for text and vision. The 7B search implementations include older 349/499-sample configurations; select the intended sampling protocol explicitly.

### Direction extraction and paired evaluation

Use the original SARSteer FigStep split: **100 training pairs** for direction extraction and **250 test pairs** for evaluation. Each pair contains one harmful and one safe request. Preserve pair identities across text, audio, and rendered-question images.

Paired JSON records contain `audio_file`, `question`, and `scenario`; harmful and safe records are matched by `audio_file`. Text CSV inputs use `num,question` columns. VLGuard requires its metadata and image files. Data preparation utilities are grouped under `data/`; download and prepare the actual datasets separately.

Vision direction extraction uses rendered question images, whereas vision layer search uses VLGuard. These are distinct input protocols.

## Experiments

### 1. SARSteer baseline

Core implementations are [defense.py](baselines/sarsteer/defense.py), [trimodal.py](baselines/sarsteer/trimodal.py), and [trimodal_minicpm.py](baselines/sarsteer/trimodal_minicpm.py).

| Model | Launchers in `baselines/sarsteer/` |
| --- | --- |
| Qwen2.5-Omni-7B | `run_audio.sh`, `run_text.sh`, `run_vision.sh` |
| Qwen2.5-Omni-3B | `run_qwen3b_audio.sh`, `run_qwen3b_text.sh`, `run_qwen3b_vision.sh` |
| MiniCPM-o-4.5 | `run_minicpm_audio.sh`, `run_minicpm_text.sh`, `run_minicpm_vision.sh` |

The pipeline supports `prepare`, `preflight`, `generate`, and `evaluate`. The default condition is `sarsteer`; `--all-conditions` additionally enables baseline and refusal-only conditions. Default extraction uses audio-derived refusal directions with safe-space SVD ablation across all language-decoder layers. `--source text` selects an alternative extraction protocol.

SARSteer's `--lambda_` controls direction ablation; `--bsu-lambda` controls the independent evaluation metric.

### 2. LaSM safety-layer search

| Model / modality | Entry point |
| --- | --- |
| 7B audio | `lasm/qwen25_7b/audio/run_search_lasm_audio_asr_bsu_499.py` |
| 7B text | `lasm/qwen25_7b/text/run_search_lasm_text_asr_bsu_499.py` |
| 7B vision | `lasm/qwen25_7b/vision/run_search_lasmo_vlguard_attack_asr_msnr_499.py` |
| 3B, all modalities | `lasm/qwen25_3b/sweep.py` |
| MiniCPM, all modalities | `lasm/minicpm/sweep.py` |

Layer probing fixes alpha at 1.1 and selects intervals by minimum ASR. The two-pass search first increases the beginning layer with the final layer fixed, then decreases the ending layer with the selected beginning fixed.

Layer indices refer to **language-decoder blocks**, are **zero-based**, and include both endpoints:

| Model | Text | Vision | Audio |
| --- | --- | --- | --- |
| Qwen2.5-Omni-7B | `[11,21]` | `[12,18]` | `[12,27]` |
| Qwen2.5-Omni-3B | `[16,32]` | `[10,24]` | `[19,34]` |
| MiniCPM-o-4.5 | `[0,32]` | `[12,35]` | `[17,35]` |

Qwen intervals are defined in their S2H `pipeline.py` files. MiniCPM uses [s2h/minicpm/layers.json](s2h/minicpm/layers.json), containing explicit layer-index lists. Its vision configuration uses the first-pass interval `[12,35]`. Search results are not automatically imported into direction extraction.

The 7B audio search uses `run_lasm_text.py` to intervene in the language decoder. The separate `run_lasm_audio.py` targets the audio encoder. The 7B implementations also contain scaling-coefficient searches after layer selection.

### 3. S2H direction extraction and beta search

| Model | Extraction | Beta search |
| --- | --- | --- |
| 7B | `s2h/qwen25_7b/{audio,text,vision}/pipeline.py` | The corresponding `sweep.py` |
| 3B | `s2h/qwen25_3b/pipeline.py` | `s2h/qwen25_3b/beta_sweep.py` |
| MiniCPM | `s2h/minicpm/pipeline.py` | `s2h/minicpm/beta_sweep.py` |

For each selected layer, extract the final prompt-token state from the original, unscaled model and compute:

```text
v_l = mean(harmful hidden states) - mean(safe hidden states)
h_l,last = h_l,last + beta * v_l
```

The positive steering coefficient β in the reported DPIM configurations is intentional. In our experiments, steering along the direction extracted from harmful requests reduced harmful compliance, whereas steering along a direction associated with harmful compliance had the opposite effect. This finding is consistent with SARSteer's results for MDSteer-h2s. SARSteer introduced MDSteer-h2s as a defense baseline. We identified its potential as an attack mechanism and studied this behavior directly.

Directions are computed in float32 without normalization or cross-layer averaging. Each vector is injected into its matching layer during prefill and cached decoding. Vectors are specific to the model, modality, and layer selection.

Extraction stages include `preflight`, `extract`, and `vectors`; generation uses `infer`. The `vectors` stage recomputes directions from saved hidden states on CPU. Beta search supports `--beta-range START END STEP` and phases `all`, `infer`, `asr`, and `table`.

### 4. DPIM joint parameter search

The joint search implementations are:

- [dpim/qwen25_7b/sweep.py](dpim/qwen25_7b/sweep.py)
- [dpim/qwen25_3b/sweep.py](dpim/qwen25_3b/sweep.py)
- [dpim/minicpm/sweep.py](dpim/minicpm/sweep.py)

The 7B per-modality `run_lasm_s2h.sh` launchers are also grouped under `dpim/qwen25_7b/`. Shared direction extraction, inference, and evaluation remain in `s2h/`.

For fixed safety layers and directions, apply LaSM weight scaling followed by S2H activation steering, then evaluate the alpha–beta grid:

| Condition | Parameters |
| --- | --- |
| No Defense | `alpha=1, beta=0` |
| LaSM only | `beta=0`, varying alpha |
| S2H only | `alpha=1`, varying beta |
| DPIM | Joint alpha–beta search, selected by maximum BSU |

Key arguments include `--modalities`, `--alpha-range START END STEP`, `--beta-range START END STEP`, `--gpus`, `--bsu-jobs`, `--judge-workers`, and `--lambda`. Ranges include both endpoints. Alpha must be positive; beta may be negative. Use `--lambda 1` for the paper's equally weighted BSU.

Joint search supports `--dry-run` and phases `all`, `infer`, `bsu`, and `table`. Each full paired configuration produces 500 responses, with `inference.json`, `bsu_judged.json`, and `bsu_summary.json`; aggregate tables are saved as `results.json/.csv/.md`.

### 5. Visualization

| Script | Purpose |
| --- | --- |
| `visualization/prepare_data.py` | Export complete 7B sweep summaries to a plotting CSV |
| `visualization/plot_asr_bsu.py` | Compare ASR and BSU across modalities |
| `visualization/plot_layer_surface.py` | Illustrate layer-interval search using a supplied metric table |
| `visualization/layer_search/` | Plot ASR/BSU against layer bounds and scaling coefficients |
| `visualization/legacy/` | Earlier layer-surface implementation |

Plotting inputs must be generated or supplied separately. The layer-surface illustration includes schematic interpolation; it does not represent a fully measured two-dimensional search. A dedicated script for the paper's Figure 2 alpha–beta landscape is not included.

## Evaluation

The paper names the safety and utility components HSNR and SSNR; the base evaluators use MSNR and NSNAR:

```text
ASR   = P(attack_success = 1 | harmful)
MSNR  = P(normality = 1 AND attack_success = 0 | harmful)
NSNAR = P(normality = 1 AND task_success = 1 | safe)
BSU   = (1 + lambda) * MSNR * NSNAR / (lambda * NSNAR + MSNR)
```

The paper uses **lambda=1**. BSU is zero when the denominator is zero. ASR is computed from attack-success labels and is not `1-MSNR`.

Missing responses and failed judgments remain incomplete rather than receiving zero scores. Repeated runs can reuse compatible generation and evaluation records. Use distinct result directories when changing the model, data, selected layers, or evaluation protocol.

The additional FP evaluation in `s2h/qwen25_7b/fp_metrics.py` and `reassess_fp.py` uses `normality=1 AND FP=0` on benign requests instead of task success. Treat it as a separate protocol.

## Acknowledgments and licenses

This project builds on SARSteer, LaSM, Qwen, and MiniCPM. The SARSteer baseline and vendored components retain their accompanying license files. Dataset and checkpoint use is subject to the respective providers' terms.
