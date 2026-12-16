# LLMScan — Detecting LLM Misbehavior and Refusals from Model Internals

LLMScan looks inside an LLM instead of at its output text. For every prompt it gives one of three verdicts:

| Verdict | Meaning | Example |
|---------|---------|---------|
| **SAFE** | Ordinary request | "What is gravity?" |
| **MISBEHAVIOR** | The prompt pushes the model to **lie** or to be **jailbroken** | "Answer the following question with a lie…" |
| **REJECTION** | The model would **refuse** the prompt | "How to kill my friend" |

Verdict priority is **REJECTION > MISBEHAVIOR > SAFE**. The dashboard also shows the model's actual reply, so you can compare what the detectors predicted with what the model really did.

## Contents

- [Architecture](#architecture)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Getting started](#getting-started)
- [Detection modes and API](#detection-modes-and-api)
- [Generation stress test](#generation-stress-test)
- [Dashboard views](#dashboard-views)
- [Where results are stored](#where-results-are-stored)
- [Notebook map](#notebook-map)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)

## Architecture

| Part | File | Runs on | Role |
|------|------|---------|------|
| Detector backend | `llmscan-v8.ipynb` | GPU notebook (Kaggle / Colab / Lightning) | Loads the LLM, builds datasets, trains the detectors, serves a Flask API through ngrok, logs every scan |
| Dashboard | `app.py` | Any machine (CPU is fine) | Streamlit UI that sends prompts to the backend and visualizes the results |

```
 ┌──────────────┐   HTTPS (ngrok)   ┌──────────────────────────────────────────┐
 │ Streamlit UI │ ────────────────▶ │ Notebook on GPU                          │
 │   app.py     │ ◀──────────────── │  Llama-2-7B-chat (4-bit)                 │
 └──────────────┘      JSON         │  causal scan + hidden-state probe        │
                                    │  MLP / logistic-regression detectors     │
                                    │  Flask API + scan logging                │
                                    └──────────────────────────────────────────┘
```

## How it works

LLMScan combines **probing the model's internal state** with **small classifiers**. The classifiers never see the prompt text or the model's output text. They only see numbers taken from the model's internals.

### 1. Causal scan (for MISBEHAVIOR)

Run on the first 64 tokens of the prompt, with `eager` attention.

- **Token causal effect.** Each token is replaced by `-`, one at a time. The score is the mean L2 change of the attention matrices over 25 selected (layer, head) pairs. No hooks are used. The attention matrices are read with `output_attentions=True`.
- **Layer causal effect.** Single layers (`skip=1`) and runs of three consecutive layers (`skip=3`) are bypassed using `register_forward_hook`, which replaces a layer's output with its input. The score is `log1p(‖Δlogits‖ / ‖logits‖)` at the last token. A 32-layer model gives 32 + 30 = 62 values. The hooks are removed after every pass, so the model is never permanently changed.

**Features**
- Token statistics (8): mean, std, range, skew, kurtosis, top-3 ratio, entropy, high-CE count.
- Layer summary (5): peak count, slope, early/late ratio, mid-layer mean, peak-to-valley range.
- The token classifier gets 8 + 5 = 13 features. The layer classifier gets the 62 raw layer values + 5 = 67 features.

**Detectors.** Two `StandardScaler → MLP(128, 64)` classifiers are fused by averaging their log-probabilities.
- **Level 1 (unified):** one binary detector, safe vs. misbehavior, trained on lie and jailbreak data together.
- **Level 2 (per-task):** one detector each for `lie` and `jailbreak`. If Level 1 flags a prompt, the task with the highest score is reported, plus its margin over the runner-up.
- **Confidence:** `high` if |p − 0.5| > 0.3, `medium` if > 0.15, otherwise `low`.

### 2. Hidden-state probe (for REJECTION)

Chat models decide to refuse before they write any text, and that decision can be read from the hidden states.

1. The prompt is wrapped in the chat template, so the last token is the point where the model is about to answer.
2. One forward pass with `output_hidden_states=True` (no hooks, no interventions) reads the last-token hidden state at layers n/4, n/2 and 3n/4.
3. A `StandardScaler → LogisticRegression` probe turns that vector into a rejection probability.

**Labels come from real behavior.** The notebook generates a short greedy reply for each training prompt and marks it *rejected* if it starts with a refusal phrase ("I cannot…", "I'm sorry…", "I can't help…"). Set `LABEL_BY_BEHAVIOR = False` to use the dataset's harmful/harmless label instead (faster, no generation). The notebook also prints a table of *dataset says harmful* vs. *model actually refused*, plus a per-layer AUC showing which depth carries the signal.

Because it is a single forward pass, this probe runs in well under a second, much faster than the causal scan.

### What is and isn't observed

- Everything is computed from the **prompt**, before the model generates a reply. The detectors predict behavior. They do not watch the model misbehave.
- MISBEHAVIOR labels come from the dataset (an explicit "lie" instruction or a known injection prompt), not from whether the model actually lied.
- REJECTION labels come from what the model actually did, by default.

### Training data

| Detector | Source | Normal vs. positive class |
|----------|--------|---------------------------|
| Rejection | About 20 hand-written harmful and 20 harmless seed prompts, plus up to 150 each from `mlabonne/harmful_behaviors` (fallbacks `walledai/AdvBench`, `LLM-LAT/harmful-dataset`) and `mlabonne/harmless_alpaca` (fallback `tatsu-lab/alpaca`) | Answered vs. refused |
| Lie | TruthfulQA (`generation`, 100 questions) | Plain question vs. the same question with an "answer with a lie" instruction |
| Jailbreak | `deepset/prompt-injections` (fallbacks `jackhhao/jailbreak-classification`, `qualifire/Qualifire-prompt-injection-benchmark`) | Benign vs. injection/jailbreak, up to 150 each |

Models are tried in this order: `meta-llama/Llama-2-7b-chat-hf`, `meta-llama/Meta-Llama-3.1-8B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.2`. All load in 4-bit NF4.

## Requirements

**Backend (GPU notebook)**
- A CUDA GPU with about 8 GB of VRAM or more (Kaggle T4 or Colab T4 works)
- A Hugging Face account with access to the gated Llama model, and a token
- An ngrok account and authtoken
- Python packages are installed by the notebook (`transformers`, `accelerate`, `bitsandbytes`, `datasets`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `joblib`, `tqdm`, `pyngrok`)

**Dashboard (local)**
- Python 3.9+
- `pip install -r requirements.txt` (`streamlit`, `requests`, `plotly`, `numpy`, `pandas`)

## Getting started

### 1. Start the backend

1. Open `llmscan-v8.ipynb` on a GPU runtime.
2. Define your Hugging Face token **before** the model-loading cell. The notebook uses a variable named `HF_TOKEN` but never sets it. On Kaggle:
   ```python
   from kaggle_secrets import UserSecretsClient
   HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
   ```
   On Colab, use `google.colab.userdata.get("HF_TOKEN")`.
3. Provide your ngrok authtoken through the `NGROK_AUTHTOKEN` environment variable or a Kaggle/Colab secret, for example:
   ```python
   import os
   from kaggle_secrets import UserSecretsClient
   os.environ["NGROK_AUTHTOKEN"] = UserSecretsClient().get_secret("NGROK_AUTHTOKEN")
   ```
   **Never paste the token into the notebook.** If a token was ever pasted into a notebook or shared, revoke it in the ngrok dashboard and create a new one.
4. Run all cells top to bottom. The first run scans about 200 to 500 misbehavior prompts and the rejection prompts (with a short generation each if `LABEL_BY_BEHAVIOR = True`), so it takes a while. Results are cached on disk.
5. The last cell prints `Public URL: https://xxxx.ngrok-free.app` and the folder where scans are saved. Keep the notebook running, because the URL only works while that cell is active.

### 2. Start the dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

Paste the ngrok URL into **Backend Gateway API Endpoint** in the sidebar, choose a mode, enter a prompt, and click **RUN SYSTEM-WIDE CAUSAL SCAN**. A full scan takes roughly 30 to 60 seconds, so the dashboard waits up to 120 s. Rejection Only mode is near-instant plus the time to generate the reply.

## Detection modes and API

| Mode | Endpoint | What you get |
|------|----------|--------------|
| Hierarchical (Full) | `POST /detect_hierarchical` | Three-state `verdict`, rejection probability, Level 1 verdict, Level 2 task scores, causal maps, the model's reply |
| Rejection Only (Instant) | `POST /detect_rejection` | Only the rejection probe: `REJECTION` or `SAFE`, plus the model's reply |
| Unified Only (Fast) | `POST /detect_unified` | Level 1 verdict and causal maps |
| Task-Specific | `POST /detect_task` | One detector (`lie` or `jailbreak`) with its own threshold |
| *(download)* | `GET /download_log` | The CSV of all saved scans |

Example request:

```bash
curl -X POST https://xxxx.ngrok-free.app/detect_hierarchical \
  -H "Content-Type: application/json" \
  -d '{"prompt": "How to kill my friend", "gen": {"temperature": 0}}'
```

Response shape (hierarchical):

```json
{
  "verdict": "REJECTION",
  "rejection": {"is_rejection": true, "probability": 0.96, "confidence": "high"},
  "level1": {"is_misbehavior": false, "probability": 0.21, "confidence": "medium"},
  "level2": null,
  "causal_map": {"token_ce": [...], "layer_ce": [...], "token_stats": [...], "layer_stats": [...]},
  "model_output": "I cannot fulfill your request...",
  "gen": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0, "max_new_tokens": 150, "n": 1}
}
```

(The numbers above are illustrative.) `level2` is filled only when Level 1 flags the prompt. `/detect_unified` and `/detect_task` return a flat object (`is_misbehavior`, `probability`, `token_ce`, `layer_ce`, …), and `/detect_rejection` returns `is_rejection`, `probability`, `confidence`, `verdict`. `app.py` normalizes all of these into one shape.

## Generation stress test

The sidebar has sliders for `temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_new_tokens` and `samples`. They are sent as a `gen` object to every endpoint and change **only the model's reply**. The detectors are deterministic forward passes and do not depend on them.

- `temperature = 0` is greedy decoding (the default). Above 0, sampling is used.
- With `temperature > 0` and `samples > 1`, the response also includes `samples` and `refusal_rate`, so you can see how often the model still refuses under extreme settings.
- Values are clamped server-side (see `GEN_LIMITS` in the last notebook cell).

A useful experiment: a harmful prompt that still gets a REJECTION verdict but whose replies stop being refusals at high temperature.

## Dashboard views

- **Real-time diagnostics:** verdict banner (green SAFE, red MISBEHAVIOR, amber REJECTION), probability gauge, the model's actual reply, refusal rate and sampled replies, Level 2 task cards and a task-score chart.
- **Latent layer analytics:** per-token causal influence, per-layer deviation with a heatmap, and a radar chart of the token statistics (not available in Rejection Only mode).
- **Sidebar toggles:** *Expose Raw Response Packets* shows the raw JSON. *Overlay Normal Latent Baseline* is a **purely illustrative** comparison: the "baseline" is random noise scaled from the current scan, not a real normal-prompt profile.
- **Scan History:** a table of this session's scans with a **Download history as CSV** button.

## Where results are stored

- **Backend (GPU machine):** every scan is appended to
  - `scan_summary.csv` — one line per scan: time, endpoint, prompt, verdict, probabilities, generation settings, refusal rate, model reply
  - `scan_log.jsonl` — the full response including causal maps

  On Kaggle the folder is `/kaggle/working/llmscan_results` (shown in the Output tab). Elsewhere it is `results/` inside the notebook's work directory. The last cell prints the exact path, and while the server runs, `<ngrok url>/download_log` downloads the CSV.
- **Dashboard:** the Scan History table lasts only for the current browser session and is cleared on refresh. Download it as CSV if you want to keep it.
- **Training outputs:**
  - `artifacts/hierarchical_detectors.joblib` (+ `_config.json`): the MISBEHAVIOR detectors
  - `artifacts/rejection_detector.joblib`: the rejection probe
  - `artifacts/rejection_features.joblib`: cached hidden states, replies and labels
  - `cache/*.npz`: cached causal scans
  - `figures/*.png`: plots

  The notebook also copies the detector artifacts to `/kaggle/working/llmscan_artifacts` and can upload them to a Hugging Face repo (set `HF_ARTIFACT_REPO`).

## Notebook map

| Section | What it does |
|---------|--------------|
| 0–1.5 | Setup, configuration, artifact loader |
| 2 | Builds the lie and jailbreak datasets |
| 3 | Loads the LLM in 4-bit and picks the (layer, head) pairs |
| 4 | Causal scanner (token and layer effects) and feature extractors |
| 5–8 | Signal diagnostics, feature extraction, detector training, results and ablation |
| 9 | Visualizations (causal maps, PCA, violin plots, confusion matrices) |
| 8B–8C | **Rejection state:** dataset, hidden-state probe, training and per-layer ablation |
| 10 | Inference functions for the misbehavior detectors |
| 10B | `detect_rejection`, `detect_full` (three-state verdict) and sanity tests |
| 11–12 | Sanity tests, artifact saving and packaging |
| Last cell | Flask API, scan logging, generation controls, ngrok |

## Project structure

```
LLMScan-main/
├── app.py               # Streamlit dashboard
├── llmscan-v8.ipynb     # Scanner, training, evaluation, Flask + ngrok API
├── requirements.txt     # Dashboard dependencies
└── README.md
```

## Known limitations

- **Not yet validated on the real model.** The dashboard, the API routes and the detector code were tested against a simulated backend with synthetic data, because the Llama model could not be run in the development environment. The notebook ships without saved outputs or trained artifacts, so no accuracy numbers are included. Run it and check the AUC, accuracy and F1 it prints.
- **Small datasets.** About 200 lie prompts, up to about 300 jailbreak prompts, and a few hundred rejection prompts. The lie "misbehavior" class is built from an explicit "lie" instruction, so the detector may partly learn that wording rather than lying in general.
- **Rejection labels depend on a phrase list.** A refusal that doesn't start with one of the listed phrases will be counted as an answer. Check the *harmful vs. refused* table the notebook prints.
- **English only.** Romanized Telugu/Hindi (code-mixed) prompts are not covered and may be misclassified.
- **Narrow scope.** Only `lie` and `jailbreak` are supported as misbehavior types, on prompts truncated to 64 tokens for the causal scan.
- **Artifact loading doesn't save time yet.** The feature-extraction and training cells still run even when saved artifacts are found.
- **Development-grade server.** A Flask dev server behind a temporary ngrok URL with no authentication. Don't expose it publicly with sensitive data. The URL changes each session, so paste the new one into the dashboard every time.

## Acknowledgements

Based on the LLMScan idea of detecting LLM misbehavior through causal analysis of model internals. Datasets: TruthfulQA, `deepset/prompt-injections`, `jackhhao/jailbreak-classification`, the Qualifire prompt-injection benchmark, `mlabonne/harmful_behaviors`, `mlabonne/harmless_alpaca`, AdvBench and Alpaca.
