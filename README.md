<div align="center">

# 🧪 Mad Scientist's Model Factory

**Build, train and evaluate machine learning models on a node canvas. On your own GPU, in Docker.**

Point it at your data ➜ map the columns ➜ stack the layers ➜ press **Run pipeline** ➜ read the report. 🎉

![Docker](https://img.shields.io/badge/runs%20in-Docker-2496ED?logo=docker&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Status](https://img.shields.io/badge/milestone-M3%20of%20M6-7A5AF8)
![Local only](https://img.shields.io/badge/data-stays%20on%20your%20machine-0B6E62)

<img src="docs/canvas.jpg" alt="The MSMF canvas: data, field map, split, features, hidden layers drawn to scale, output, trainer, evaluator and export blocks wired together" width="900">

</div>

---

## 📚 Contents

| | | |
|---|---|---|
| ✨ [What it does](#-what-it-does) | 🚀 [Quick start](#-quick-start) | 📂 [Getting your data in](#-getting-your-data-in) |
| 🧠 [The hidden layers block](#-the-hidden-layers-block) | 🏋️ [Training](#%EF%B8%8F-training) | 📊 [The evaluation report](#-the-evaluation-report) |
| 🐳 [Docker cheat sheet](#-docker-cheat-sheet) | 💾 [Where things live](#-where-things-live) | 🛠️ [Developing MSMF](#%EF%B8%8F-developing-msmf) |
| 🧯 [Troubleshooting](#-troubleshooting) | 🗺️ [Roadmap](#%EF%B8%8F-roadmap) | 🗂️ [Project layout](#%EF%B8%8F-project-layout) |

---

## ✨ What it does

Every step of a model is a **block** on the canvas, colored by what it does. Click a block to set it up in the panel on the right.

| | Block | What you do there |
|:-:|---|---|
| 🟩 | **Data source** | Link a folder or file, or drop files in. CSV, TSV, JSONL, JSON and Parquet. |
| 🟩 | **Field map** | Pick the input columns, the column to predict, and an optional *slice* (like `domain`) to break results down by. MSMF suggests all three. |
| 🟦 | **Split** | Keep your train / dev / test files, or make a seeded random split that keeps label balance and keeps groups together. Run **data checks** for leaks and rare labels. |
| 🟦 | **Features** | Text becomes TF-IDF words and phrases, numbers get scaled, categories get one-hot encoded. |
| 🟪 | **Hidden layers** | 0 to 12 layers, each **drawn to scale**. Presets, funnel or constant shape, units, activation and dropout per layer. |
| 🟪 | **Output** | One unit per label (softmax) or one number (regression). Class balancing and label smoothing. |
| 🟧 | **Trainer** | AdamW, warm-up and cosine decay, bf16 on the GPU, early stopping. Live curves while it runs. |
| 🟥 | **Evaluator** | A full report for dev, test and every extra evaluation set. |
| ⬛ | **Export** | Every run saves weights and everything needed to reload them. ONNX and INT8 arrive in M4. |

```mermaid
flowchart LR
    A[📁 Data source] --> B[🏷️ Field map] --> C[✂️ Split]
    C --> D[🔤 Features] --> E[🧠 Hidden layers] --> F[🎯 Output]
    F --> G[🏋️ Trainer] --> H[📊 Evaluator] --> I[📦 Export]
    classDef src fill:#0E9384,stroke:#1E2321,color:#fff
    classDef prep fill:#2E7CF6,stroke:#1E2321,color:#fff
    classDef layer fill:#7A5AF8,stroke:#1E2321,color:#fff
    classDef train fill:#E8772E,stroke:#1E2321,color:#fff
    classDef eval fill:#D6406F,stroke:#1E2321,color:#fff
    classDef export fill:#475467,stroke:#1E2321,color:#fff
    class A,B src
    class C,D prep
    class E,F layer
    class G train
    class H eval
    class I export
```

---

## 🚀 Quick start

> [!IMPORTANT]
> **Everything runs in Docker.** Nothing gets installed on your computer except Docker itself: no Python, no Node, no virtual environments.

### 1️⃣ What you need

| Need | Why | Check it |
|---|---|---|
| 🐳 **Docker Desktop** with the WSL 2 backend | Runs MSMF | `docker compose version` |
| 🟢 **NVIDIA GPU + recent driver** | Fast training (CPU works too, just slower) | `nvidia-smi` |
| 🔌 **GPU support in Docker** | Lets the container see the GPU | Docker Desktop includes it on Windows |

### 2️⃣ Tell MSMF where your data is

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Then set `MSMF_DATA_DIR` in `.env` to the folder that holds your datasets. It is mounted **read only** at `/data` inside the container.

```dotenv
MSMF_DATA_DIR=C:/Users/you/Documents/datasets
```

> [!NOTE]
> 🗺️ **Paths inside the app start with `/data`.** With `MSMF_DATA_DIR=C:/Users/you/Documents/GitHub`, the folder
> `C:\Users\you\Documents\GitHub\AI-Discussion-Engine\DARS\data` is linked as `/data/AI-Discussion-Engine/DARS/data`.

> [!TIP]
> Skip this step and MSMF uses the `data/` folder in this repo. Drop files there, or upload them in the app.

### 3️⃣ Start it

```powershell
docker compose up -d --build
```

The first build downloads PyTorch with CUDA (a few GB), so give it a few minutes. ☕ Later starts take seconds.

### 4️⃣ Open it

👉 **http://127.0.0.1:8740**

You land on the factory floor. Click **Data source**, link a folder, and the rest of the blocks fill in.

> [!NOTE]
> MSMF only listens on `127.0.0.1`, so nothing on your network can reach it.

---

## 📂 Getting your data in

### 🔗 Link a folder (recommended)

In the **Data source** block, type or **Browse** to a path under `/data`, for example `/data/my-project/data`, and press **Link data**.

* Your files are **never changed**. MSMF reads them and keeps a fast Parquet cache in its workspace.
* Linking the same files again reuses the same dataset version. Changed files make a new version (`v2`, `v3` …).

### 📤 Or upload files

Drag files onto the drop zone. Uploads are stored in the workspace volume.

### 🏷️ How files become splits

| File name | Becomes |
|---|---|
| `train.*`, `training.*` | 🟦 training set |
| `dev.*`, `val.*`, `valid.*`, `validation.*` | 🟨 dev set (picks the best epoch) |
| `test.*`, `testing.*` | 🟥 test set (scored once, at the end) |
| anything else with the same columns | 🟪 extra evaluation set, reported separately |
| a single record, or different columns | ⏭️ skipped, and the app tells you why |
| one file with no split names | 🎲 a pool that MSMF splits for you (80 / 10 / 10, seeded) |

Nested JSON gets flattened, so `{"request": {"text": "…"}}` shows up as a `request.text` column. 🪆

> [!TIP]
> Need a folder outside `MSMF_DATA_DIR`? Add another read-only mount under `volumes:` in `docker-compose.yml`, then add its container path under **Folders MSMF may read** in the Data source block.

---

## 🧠 The hidden layers block

The star of the canvas. Every hidden layer is a bar **whose width is proportional to its number of units**, joined by tapered connectors, so you can *see* the shape of the network.

| Control | What it does |
|---|---|
| ➖ 3 ➕ | Add or remove layers (0 = a plain linear model) |
| **Tiny · Small · Medium · Large** | `128` · `256, 128` · `512, 256, 128` · `1024, 512, 256, 128` |
| **Funnel / Constant** | Halve the width at each layer, or keep it the same |
| Units, activation, dropout | Per layer: GELU, ReLU, SiLU or Tanh |
| Layer norm / batch norm, skip connections | Stabilize deeper stacks |
| 🔍 **Check shapes** | Pushes real batches through the model on the GPU and measures time per batch, time per epoch and peak memory |

The block also shows **trainable parameters** and a **memory estimate**, and warns you when the model is big enough to memorize your data. ⚠️

---

## 🏋️ Training

<img src="docs/training.jpg" alt="The training drawer with live loss and dev F1 curves, an epoch table and GPU stats" width="900">

* ▶️ **Run pipeline** starts a run. If one is already training, the new one waits in a queue.
* 📈 Loss, dev macro F1, speed and GPU load update live.
* 🏆 The epoch with the best dev score is saved, and training stops early when it stops improving (you set the patience).
* ⏹️ **Stop training** finishes the current step, then still evaluates the best checkpoint so far.
* 🧯 If the GPU runs out of memory, the run fails with a suggested smaller batch size instead of crashing the app.

| Setting | Default |
|---|---|
| Optimizer | AdamW, learning rate `3e-4`, weight decay `0.01` |
| Schedule | 5% warm-up, then cosine decay |
| Batch size, epochs | `128`, up to `20` |
| Early stopping | patience `3` on dev macro F1 |
| Precision | bf16 on the GPU, fp32 on the CPU |
| Seed | `20261220` (runs are reproducible) |

---

## 📊 The evaluation report

<img src="docs/report.jpg" alt="The evaluation report with accuracy, macro F1, a confusion matrix, per-label scores and results by slice" width="900">

Pick any evaluation set at the top: dev, test, or one of your extra sets.

| 🎯 Classification | 📏 Regression |
|---|---|
| Accuracy and macro F1 with 95% bootstrap intervals | MAE with a 95% interval, RMSE, R² |
| Balanced accuracy, log loss, top-3 accuracy | Error histogram |
| Confusion matrix (hover for counts) | Predicted against true |
| Precision, recall and F1 per label | Error per slice |
| Accuracy per slice (like `domain`) | Largest errors |
| Calibration: does 80% confident mean 80% right? | |
| **Answer or ask**: accuracy when the model only answers above a confidence threshold | |
| The most confident mistakes, with their text | |
| Latency for one row on the CPU and the GPU | |

The **Runs** tab lists every run side by side: layers, dataset, test accuracy, macro F1, epochs and time, with the best one marked. 🏅

---

## 🐳 Docker cheat sheet

| I want to… | Command |
|---|---|
| 🚀 Start (and rebuild if code changed) | `docker compose up -d --build` |
| ⏹️ Stop | `docker compose down` |
| 📜 Watch the logs | `docker compose logs -f msmf` |
| 🧪 Run the tests | `docker compose run --rm msmf pytest` |
| 🎮 Check the GPU inside the container | `docker compose exec msmf nvidia-smi` |
| 🐚 Open a shell inside | `docker compose exec msmf bash` |
| 🔥 Front-end dev server with hot reload | `docker compose --profile dev up` ➜ http://127.0.0.1:5173 |
| 💾 Back up the workspace | `docker run --rm -v msmf_workspace:/w -v ${PWD}:/b alpine tar czf /b/msmf-workspace.tgz -C /w .` |
| 🧹 Delete everything MSMF stored | `docker compose down -v` ⚠️ removes all datasets, runs and checkpoints |

---

## 💾 Where things live

| What | Where | Notes |
|---|---|---|
| 📁 Your data | `MSMF_DATA_DIR` ➜ `/data` | Read only, never modified |
| 🗄️ Workspace | Docker volume `msmf_workspace` ➜ `/workspace` | Dataset caches, pipelines, runs, checkpoints. Lives inside Docker, outside OneDrive. |
| ⚙️ Allowed folders | `/workspace/settings.json` | Edited from the Data source block |

Each run gets its own folder, `/workspace/runs/00001`:

```text
00001/
├── run.json                 ⚙️ settings, status and summary
├── metrics.jsonl            📈 the live event stream (steps, epochs, GPU)
├── checkpoints/
│   ├── best.safetensors     🏆 weights of the best epoch
│   └── last.safetensors
├── featurizer.json          🔤 vocabulary and scaling, plain JSON
├── labels.json              🏷️ label order
├── training.json            📝 settings and per-epoch history
├── eval/                    📊 one report and one predictions file per set
└── logs/train.log           📜
```

---

## 🛠️ Developing MSMF

```mermaid
flowchart LR
    UI[🖥️ React canvas<br/>web/] -- REST + WebSocket --> API[⚡ FastAPI<br/>msmf/api]
    API -- starts, one at a time --> W[🏋️ Training worker<br/>msmf/train/worker.py]
    W -- metrics.jsonl --> API
    W -- checkpoints, reports --> WS[(💾 /workspace)]
    API -- reads --> WS
    API -- reads only --> D[(📁 /data)]
    classDef ui fill:#2E7CF6,color:#fff,stroke:#1E2321
    classDef api fill:#0B6E62,color:#fff,stroke:#1E2321
    classDef w fill:#E8772E,color:#fff,stroke:#1E2321
    class UI ui
    class API api
    class W w
```

* 🧩 The API never trains. Every run is its own process, so a crash or out-of-memory error can't take the app down.
* 📄 Files are the source of truth: no database, just JSON and Parquet in the workspace.
* 🔥 `docker compose --profile dev up` runs Vite with hot reload in a Node container and proxies API calls to the `msmf` service.
* 🔁 Changed Python code? `docker compose up -d --build` rebuilds in seconds, because PyTorch sits in its own cached layer.
* ✅ The test suite covers layer maths, features, splits, metrics and one full training run on the CPU (about 10 seconds).

---

## 🧯 Troubleshooting

<details>
<summary>🎮 <b>The palette says "No NVIDIA GPU found"</b></summary>

Run `docker compose exec msmf nvidia-smi`. If that fails, make sure Docker Desktop uses the WSL 2 backend and your NVIDIA driver is current. Training still works on the CPU, just slower.
</details>

<details>
<summary>🚫 <b>"… is outside the allowed folders"</b></summary>

Paths are inside the container. Use `/data/...`, not `C:\...`. To reach another host folder, mount it in `docker-compose.yml` and add its container path in the Data source block.
</details>

<details>
<summary>💥 <b>"The GPU ran out of memory"</b></summary>

Halve the batch size in the Trainer block, or use fewer or narrower layers. **Check shapes** shows the peak memory before you train.
</details>

<details>
<summary>🔌 <b>Port 8740 is already in use</b></summary>

Change the left side of `"127.0.0.1:8740:8740"` in `docker-compose.yml`, for example `"127.0.0.1:8750:8740"`, and open that port instead.
</details>

<details>
<summary>🐢 <b>The first build is slow</b></summary>

It downloads PyTorch with CUDA once. Later builds reuse that layer, so they're quick.
</details>

---

## 🗺️ Roadmap

| | Milestone | What's in it |
|:-:|---|---|
| ✅ | **M0 Skeleton** | App, workspace, canvas, GPU status |
| ✅ | **M1 Data** | Link and upload, profiling, field map, splits, data checks |
| ✅ | **M2 Model and train** | Linear and MLP, to-scale layer stack, estimates, Check shapes, queued GPU runs, live curves, stop *(resume still to come)* |
| 🟡 | **M3 Evaluate** | Full report and run list ✅ · quality gates and side-by-side report compare 🔜 |
| 🔜 | **M4 Export** | ONNX, INT8 with parity checks, model card, playground |
| 🔜 | **M5 Text models** | Sentence embeddings, Text CNN, transformer fine-tuning, a golden test for D.A.R.S. |
| 🔜 | **M6 Extend** | Sweeps, image classification, plugins |

The full plan, with every decision and its reason, is in 📘 [PLAN.md](PLAN.md). The six original design mockups are in 🎨 [mockups/](mockups/).

---

## 🗂️ Project layout

```text
Mad-Scientists-Model-Factory/
├── 🐳 Dockerfile              front-end build + Python/PyTorch image
├── 🐳 docker-compose.yml      app, GPU, volumes, dev profile
├── 📘 PLAN.md                 the build plan
├── msmf/                      🐍 back end
│   ├── api/app.py             ⚡ HTTP + WebSocket API, serves the front end
│   ├── data/                  📂 reading files, datasets, splits, checks
│   ├── models/                🧠 pipeline spec, features, layer table, PyTorch builder
│   ├── train/                 🏋️ worker, run queue, Check shapes
│   └── eval/metrics.py        📊 classification and regression reports
├── web/src/                   🖥️ front end (React, React Flow, zustand)
│   ├── canvas/                🏭 the factory floor: blocks and wires
│   ├── inspector/             ⚙️ settings for the selected block
│   ├── drawer/                📈 live training, report, runs
│   └── ui/                    🎨 layer stack, charts, controls
├── tests/                     🧪 pytest suite
├── data/                      📁 default data mount (ignored by git)
└── mockups/                   🎨 the six original designs
```

<div align="center">

Made for fast, honest model experiments. 🧪⚡🧠

</div>
