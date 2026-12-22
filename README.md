<!-- PROJECT-SHOWCASE -->
## 🌐 [Explore the live site](https://brianlukonsolo.github.io/Mad-Scientists-Model-Factory/)

![MSMF — Mad Scientist’s Model Factory](docs/site/logo.png?v=2)

### 🧪 A visual model factory, available as source

Build, train, evaluate and export models on a node canvas, or operate the same factory through MCP. The source-owned application and its Docker setup are in this repository.

**📊 9,907 nonblank source lines** across Python, TypeScript/TSX, CSS, YAML, TOML and Dockerfile. [Counting method and breakdown](docs/site/source-stats.json).

![Canvas, training and evaluation documentation overview](docs/site/overview.gif)

*🔁 Thirty-second looping montage of the three application screenshots already supplied in this repository. These are documentation images, not a fresh runtime recording or a production benchmark.*

### 🖼️ Explore the interface

| Canvas | Training | Evaluation |
|---|---|---|
| [![Canvas](docs/canvas.jpg)](https://brianlukonsolo.github.io/Mad-Scientists-Model-Factory/#screenshots) | [![Training](docs/training.jpg)](https://brianlukonsolo.github.io/Mad-Scientists-Model-Factory/#screenshots) | [![Evaluation](docs/report.jpg)](https://brianlukonsolo.github.io/Mad-Scientists-Model-Factory/#screenshots) |

---
<!-- /PROJECT-SHOWCASE -->

<div align="center">

# 🧪 Mad Scientist's Model Factory

**Build, train, evaluate, document and ship machine learning models on a node canvas. On your own GPU, in Docker.**
**And everything you can do on the canvas, an AI agent can do too: MSMF is a full MCP server.** 🤖

Get data ➜ check it ➜ pick a model ➜ press **Run pipeline** ➜ read the report ➜ export a tested package. 🎉

![Docker](https://img.shields.io/badge/runs%20in-Docker-2496ED?logo=docker&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![MCP](https://img.shields.io/badge/MCP-66%20tools-7A5AF8)
![ONNX](https://img.shields.io/badge/exports-ONNX%20%2B%20INT8-005CED?logo=onnx&logoColor=white)
![Version](https://img.shields.io/badge/version-0.4.0-E8772E)
![Local only](https://img.shields.io/badge/data-stays%20on%20your%20machine-0B6E62)

<img src="docs/canvas.jpg" alt="The MSMF canvas: data, field map, split, features, hidden layers drawn to scale, output, trainer, evaluator and export blocks wired together" width="900">

</div>

---

## 📚 Contents

| | | |
|---|---|---|
| ✨ [What it does](#-what-it-does) | 🚀 [Quick start](#-quick-start) | 🤖 [For AI agents (MCP)](#-for-ai-agents-mcp) |
| 📂 [Getting your data in](#-getting-your-data-in) | 🧠 [Picking a model](#-picking-a-model) | 🏋️ [Training](#%EF%B8%8F-training) |
| 📊 [The evaluation report](#-the-evaluation-report) | 📦 [Export and model cards](#-export-and-model-cards) | ⚙️ [Settings](#%EF%B8%8F-settings) |
| 🐳 [Docker cheat sheet](#-docker-cheat-sheet) | 💾 [Where things live](#-where-things-live) | 🛠️ [Developing MSMF](#%EF%B8%8F-developing-msmf) |
| 🤝 [People and agents together](#-people-and-agents-together) | 🏷️ [Releases and backups](#%EF%B8%8F-releases-and-backups) | 🧩 [Custom models](#-custom-models) |
| 🧯 [Troubleshooting](#-troubleshooting) | 🗺️ [Roadmap](#%EF%B8%8F-roadmap) | 🗂️ [Project layout](#%EF%B8%8F-project-layout) |
| 🎓 [Learn machine learning](#-learn-machine-learning-inside-the-app) | | |

---

## ✨ What it does

Every step of a model is a **block** on the canvas, colored by what it does. Click a block to set it up in the panel on the right.

| | Block | What you do there |
|:-:|---|---|
| 🟩 | **Data source** | Link files (CSV, TSV, JSONL, JSON, Parquet, or image folders), upload them, **write rows by hand**, **generate synthetic data**, or **download** from Hugging Face, OpenML, Kaggle or a URL. |
| 🟩 | **Field map** | Pick the input columns, the column to predict, and an optional *slice* (like `domain`) to break results down by. MSMF suggests all three. |
| 🟦 | **Split** | Keep your train / dev / test files, make a seeded random split that keeps label balance and keeps groups together, or **cross-validate** over folds. **Data checks** find leaks, near-copies, conflicting labels and rare classes. |
| 🟦 | **Features** | TF-IDF on words, characters or both, or **sentence embeddings**. Numbers get scaled, categories one-hot encoded. |
| 🟪 | **Model** | Five families: linear, dense network, text CNN, **transformer fine-tune** and image CNN, plus your own **plugins**. Dense layers are **drawn to scale**. |
| 🟪 | **Output** | One label (softmax), **several labels** (sigmoid) or one number (regression). Class balancing and label smoothing. |
| 🟧 | **Trainer** | AdamW, warm-up and cosine decay, bf16 on the GPU, early stopping, a time limit, **sweeps** with Optuna, and **repeats** over seeds and folds. Live curves while it runs. |
| 🟥 | **Evaluator** | A full report for dev, test and every extra set, plus **gates**, **golden tests** and **calibrated confidence**. |
| ⬛ | **Export** | **ONNX** and **INT8** checked against PyTorch, a tested zip **package**, a **model card**, and a box to try the model. |

```mermaid
flowchart LR
    A[📁 Data source] --> B[🏷️ Field map] --> C[✂️ Split]
    C --> D[🔤 Features] --> E[🧠 Model] --> F[🎯 Output]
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
| 🦙 *Optional:* **Ollama** or another local LLM | Only for LLM-written synthetic data | `ollama list` |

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
> Skip this step and MSMF uses the `data/` folder in this repo. Or skip files altogether: generate or download a dataset in the app.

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

## 🎓 Learn machine learning inside the app

Press **Learn**, right beside the logo. It opens a course of **48 short lessons** (about 8 hours), from "what is a model?" to transformers, LoRA, diffusion and training at scale.

| | |
|---|---|
| 🔣 **No maths needed** | Every equation comes in symbols, in plain algebra and in words, with a worked example. Point at any symbol to see what it means. |
| 🔦 **Guided learning** | Optional. Lessons take you into the real app. The one thing to click or type into stays sharp with a ring round it, the rest of the screen is blurred, and a card beside it says exactly what to do. |
| 🔊 **Read aloud** | Every guided tooltip is spoken, from the first step. Turn it off with **Voice on** right on the card. **Listen to this lesson** reads a whole lesson and marks the part it is reading. |
| 🛡️ **You cannot go wrong** | Only the highlighted control works. Stray clicks, letters in a number box and wrong values are stopped, with the reason. Stuck? Press **Do it for me**. |
| 🧪 **A practice project** | 1,760 made-up customer messages that train in seconds. Your own pipelines are left alone. |
| 🎛️ **Diagrams you can move** | Walk down a loss curve, overfit a line, slide a filter, change a threshold. |
| ⚗️ **Progress** | Finished lessons fill the flask. It is kept in your browser. |

### 🔊 The voices

MSMF speaks with **[Kokoro](https://huggingface.co/hexgrad/Kokoro-82M)**: 28 English voices, American and British, women and men. Click the voice's name (such as **Heart, 1× speed**) to pick another and to set the speed from **0.5×** to **2×**. Your choice is remembered in this browser.

- 🏠 **Private and offline.** The voices are part of the Docker image, and nothing you hear leaves your computer.
- ⚡ **Out of the way of training.** They run on the processor, never on the graphics card, and take under 1 GB of memory once used.
- 🤖 **Agents have them too:** `msmf_speak` and `msmf_list_voices`.

Kokoro is Apache 2.0. The step from letters to sounds uses espeak-ng and phonemizer, which are GPL 3: remember that if you ever share the Docker image.

Agents read the same lessons with `msmf_course`, and can open the practice project with `msmf_start_practice`. To change or add a lesson, edit the Markdown in `msmf/course/lessons`; the notation is explained in `msmf/course/__init__.py`.

## 🤖 For AI agents (MCP)

MSMF is a complete **MCP server** at `http://127.0.0.1:8740/mcp`. An agent can do every step an engineer would: find or make data, check it, design a model, train it, read the evaluation, compare runs, tune, write the model card and export a tested package. The agent and the canvas share one workspace, so you can **watch an agent build a model live** on the canvas. 👀

```powershell
claude mcp add --transport http msmf http://127.0.0.1:8740/mcp
```

| Step | Tools |
|---|---|
| 🧭 Start here | `msmf_guide` · `msmf_status` · `msmf_activity` |
| 📥 Get data | `msmf_link_dataset` · `msmf_search_datasets` · `msmf_download_dataset` · `msmf_generate_dataset` · `msmf_write_rows` · `msmf_list_drafts` · `msmf_finalize_dataset` · `msmf_upload_file` · `msmf_browse_files` · `msmf_add_folder` · `msmf_remove_folder` |
| 🔍 Check it | `msmf_get_dataset` · `msmf_preview_rows` · `msmf_check_dataset` · `msmf_get_dataset_card` · `msmf_correct_dataset` · `msmf_list_datasets` |
| 📐 Design | `msmf_list_model_types` · `msmf_save_plugin` · `msmf_get_plugin` · `msmf_create_pipeline` · `msmf_update_pipeline` · `msmf_get_pipeline` · `msmf_list_pipelines` · `msmf_pipeline_history` · `msmf_restore_pipeline` · `msmf_estimate` |
| 🏋️ Train | `msmf_train` · `msmf_get_run` · `msmf_list_runs` · `msmf_stop_run` · `msmf_resume_run` · `msmf_apply_run` · `msmf_annotate_run` · `msmf_get_log` · `msmf_get_sweep_space` · `msmf_start_sweep` · `msmf_repeat_training` |
| 📊 Evaluate | `msmf_get_evaluation` · `msmf_get_errors` · `msmf_compare_runs` · `msmf_evaluate_run` · `msmf_predict` · `msmf_predict_dataset` |
| 📝📦 Document and ship | `msmf_update_model_card` · `msmf_get_model_card` · `msmf_export_model` · `msmf_list_run_files` · `msmf_read_run_file` · `msmf_release_model` · `msmf_list_releases` · `msmf_rollback_model` |
| ⏱️🧹 Jobs, backups, delete | `msmf_get_job` · `msmf_list_jobs` · `msmf_cancel_job` · `msmf_backup_workspace` · `msmf_list_backups` · `msmf_restore_backup` · `msmf_delete` |

Slow work returns a run or job id at once; agents poll with `wait_seconds`. The server also offers guide and card **resources** and a **Build a text classifier** prompt.

* 🔐 Set `MSMF_MCP_TOKEN` to require a bearer token.
* 🔌 **MCP server only:** `python -m msmf mcp` serves just `/mcp` and `/health`, with no canvas and no REST API. That's how agent platforms run MSMF as one of their MCP servers.
* 🐝 **BOTIS AI Agent Engine** runs it that way by default, from a copy of the `msmf` folder. To update BOTIS, copy this repo's `msmf` folder over `lib/msmf/msmf` there and rebuild. The folder holds everything the server needs, including `requirements-torch.txt` and `requirements.txt`.
* 📘 Full reference, workflow, limits and tips: **[docs/MCP.md](docs/MCP.md)**.

---

## 🤝 People and agents together

You and your agents work in **one workspace, with the same abilities**. A test fails if a tool has no matching control on the canvas, or the other way round.

| | What happens |
|:-:|---|
| 👀 **Live** | What an agent changes shows up on your canvas within about two seconds. |
| 🔀 **Both editing** | Your edits and an agent's are merged. If you both set the *same* setting, MSMF shows both values and you choose. Agents get told to re-read first. |
| 🕰️ **History** | Every saved version of a pipeline is kept, with who changed what. **Restore** any of them, undo with `Ctrl+Z`, or bring back a deleted pipeline. |
| 📰 **Activity tab** | Who did what, person or agent, newest first. |
| ⚖️ **Equal rights** | Agents can open folders and write custom model code, exactly like you. Nothing waits for approval. |

### 🔐 Optional: restrict agents

Turn on **Restrict agents** in the **Workspace** tab, or set `MSMF_RESTRICT_AGENTS=on` in `.env`. Agents then ask before opening a folder (a bar appears on your canvas with **Allow** and **Decline**) and can't change custom model code. It is **off** by default, and only a person can flip it.

### 🐝 Open the canvas on what BOTIS agents built

BOTIS keeps its own workspace. Once it has run at least once, this opens the canvas on it:

```powershell
docker compose -f docker-compose.yml -f docker-compose.botis.yml up -d
```

Both can run at the same time: they share one training queue. `docker compose up -d` takes you back to your own workspace.

---

## 📂 Getting your data in

The **Data source** block has four tabs: **My files**, **Write**, **Generate** and **Download**.

### 🔗 Link a folder (recommended)

Type or **Browse** to a path under `/data`, for example `/data/my-project/data`, and press **Link data**.

* Your files are **never changed**. MSMF reads them and keeps a fast Parquet cache in its workspace.
* Linking the same files again reuses the same dataset version. Changed files make a new version (`v2`, `v3` …).
* 🖼️ Image folders laid out as `label/picture.jpg` become image datasets.

### 📤 Or upload files

Drag files onto the drop zone. Uploads are stored in the workspace volume.

### ✍️ Write rows yourself

Type rows in the grid or paste cells from a spreadsheet. They collect in a **draft** that agents can add to as well, until you turn it into a dataset.

### 🩹 Correct wrong labels

Open the **Rows** tab (all rows, page by page) or the **Errors** tab (what a run got wrong). Edit a label or drop a row, then **Save as a new version**. The original stays as it was.

### 🧪 Generate synthetic data

| Kind | Makes | Good for |
|---|---|---|
| 🧩 **Patterns** | Text from templates like `(hi\|hello) [there] {name}`, with typo noise | Fast, exact labels. Dev and test use held-out templates, so scores mean something. |
| 🦙 **Local LLM** | Natural, varied text from Ollama or llama.cpp, with optional self-checking | Realistic phrasing. Runs on your machine. |
| 📋 **Table** | Rows from distributions, safe formulas and labelling rules | Tabular models and stress tests |
| 🪞 **Copy** | New rows shaped like a real table (Gaussian copula) | More rows, or a shareable look-alike |

Press **Preview** to see examples first. Every synthetic dataset is marked synthetic, records its recipe and seed, and keeps dev and test rows out of train. 🧼

### 🌍 Download a public dataset

Search **Hugging Face** or **OpenML**, name a **Kaggle** dataset, or paste a **URL** (with a SHA-256 to check, if you have one). MSMF shows the licence, gated status and size before downloading, records the exact source and revision, and caps downloads at `MSMF_DOWNLOAD_MAX_GB`. Kaggle needs `KAGGLE_USERNAME` and `KAGGLE_KEY`.

### 🏷️ How files become splits

| File name | Becomes |
|---|---|
| `train.*`, `training.*` | 🟦 training set |
| `dev.*`, `val.*`, `valid.*`, `validation.*` | 🟨 dev set (picks the best epoch) |
| `test.*`, `testing.*` | 🟥 test set (scored once, at the end) |
| anything else with the same columns | 🟪 extra evaluation set, reported separately |
| a single record, or different columns | ⏭️ skipped, and the app tells you why |
| one file with no split names | 🎲 a pool that MSMF splits for you (80 / 10 / 10, seeded) |

Nested JSON gets flattened, so `{"request": {"text": "…"}}` shows up as a `request.text` column. 🪆 Every dataset gets a **dataset card**: source, licence, columns, label counts and caveats.

> [!TIP]
> Need a folder outside `MSMF_DATA_DIR`? Add another read-only mount under `volumes:` in `docker-compose.yml`, then add its container path under **Folders MSMF may read** in the Data source block.

---

## 🧠 Picking a model

Pick a family at the top of the **Model** panel, or drag one from the palette. The canvas redraws the stack for that family.

| | Family | Reads | Best when |
|:-:|---|---|---|
| 📏 | **Linear** | text, numbers, categories | Always first: the baseline every other model must beat |
| 🧱 | **Dense network** | text, numbers, categories | The workhorse. Hidden layers over TF-IDF or sentence embeddings |
| 🔍 | **Text CNN** | text | Thousands of rows, short texts, learns its own word vectors |
| 🤗 | **Transformer fine-tune** | text | Highest accuracy on text. Fine-tunes a pretrained encoder such as `all-MiniLM-L6-v2` |
| 🖼️ | **Image CNN** | images | Fine-tunes ResNet, EfficientNet, ConvNeXt or MobileNet |

### 🧱 The dense layer stack

Every hidden layer is a bar **whose width is proportional to its number of units**, joined by tapered connectors, so you can *see* the shape of the network.

| Control | What it does |
|---|---|
| ➖ 3 ➕ | Add or remove layers (0 = a plain linear model) |
| **Tiny · Small · Medium · Large** | `128` · `256, 128` · `512, 256, 128` · `1024, 512, 256, 128` |
| **Funnel / Constant** | Halve the width at each layer, or keep it the same |
| Units, activation, dropout | Per layer: GELU, ReLU, SiLU or Tanh |
| Layer norm / batch norm, skip connections | Stabilize deeper stacks |
| 🔍 **Check shapes** | Pushes real batches through the model on the GPU and measures time per batch, time per epoch and peak memory |

Every family shows **trainable parameters** and a **memory estimate**, and warns you when the model is big enough to memorize your data. ⚠️ Switching family resets the trainer to good defaults for it (a transformer gets a small learning rate, few epochs and 10% warm-up).

---

## 🏋️ Training

<img src="docs/training.jpg" alt="The training drawer with live loss and dev F1 curves, an epoch table and GPU stats" width="900">

* ▶️ **Run pipeline** starts a run. If one is already training, the new one waits in a queue.
* 📈 Loss, dev macro F1, speed and GPU load update live.
* 🏆 The epoch with the best dev score is saved, and training stops early when it stops improving (you set the patience).
* ⏹️ **Stop training** finishes the current step, then still evaluates the best checkpoint so far.
* 🧯 If the GPU runs out of memory, MSMF halves the batch and carries on.
* ⏱️ **Time limit** caps a run's wall time.
* ⏯️ **Resume** a stopped, interrupted or failed run from its last finished epoch, with more epochs if you like.
* 🎲 **Tune hyperparameters** (in the Trainer panel) searches with Optuna, over the default settings or ones you choose. You get every trial, which settings mattered, and a button that copies the winner into your pipeline. Trials only ever see dev.
* 🔁 **Check the score holds** trains again over several seeds or folds and reports the mean and spread. A gain smaller than the spread is noise.
* 📝 The **Runs** tab has notes, stars, logs, files and deletion for every run.

| Setting | Default (dense network) |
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
| The majority **baseline** to beat | Error histogram |
| Balanced accuracy, log loss, top-3 accuracy | Predicted against true |
| Confusion matrix (hover for counts) | Error per slice |
| Precision, recall and F1 per label | Largest errors |
| Accuracy per slice (like `domain`) | |
| Calibration before and after **temperature scaling** | |
| **Answer or ask**: accuracy when the model only answers above a confidence threshold | |
| The most confident mistakes, with their text | |
| Latency for one row on the CPU and the GPU | |

Then make the evaluator strict: ✨

* 🚦 **Gates**: pass marks such as *macro F1 ≥ 0.85 on test* or *recall of `refund` ≥ 0.9*. A failed gate is flagged on the run and in the model card.
* 🥇 **Golden tests**: inputs that must always come out right, checked after every run.
* 🔁 **Score on another dataset**: train on synthetic, then test on real, hand-checked rows.
* 🔎 **Errors tab**: filter every answer by label, confidence, slice or text, and fix wrong labels on the spot.
* 🏷️ **Several labels per row**: micro and macro F1, the share of rows with every label right, and scores per label.
* ⚖️ **Compare runs**: tick two runs in the **Runs** tab. A paired bootstrap and McNemar's test say whether B is really better than A.

The **Runs** tab lists every run side by side, with the best one marked. 🏅

---

## 📦 Export and model cards

The **Export** block turns a finished run into something you can ship.

| Format | What you get | How it's checked |
|---|---|---|
| ⚡ **ONNX** | fp32 model for ONNX Runtime | Label agreement and largest difference against PyTorch on up to 2,000 test rows, plus latency |
| 🗜️ **INT8** | About 4× smaller | The same checks |
| 🧾 **JSON** | Dense weights as plain JSON | For engines without ONNX Runtime |
| 🎁 **Package** | A zip: model, preprocessing, labels, `predict.py`, model card, `requirements.txt`, `SHA256SUMS` | MSMF runs the package's own `predict.py` once to prove it works |

* 🧪 **Try the model**: type an input, see the label and calibrated confidence. Models with several input columns get one box for each.
* 📄 **Predict a whole dataset** (in the **Runs** tab): get a CSV, JSONL or Parquet file with an answer per row.
* 📝 **Model card**: generated from the run itself (data, training, scores with intervals, gates, golden tests, calibration, export checks). You add intended use, limitations and the rest in the Export panel. Read it in the **Model card** tab.

---

## 🏷️ Releases and backups

**Releases tab** 🚢 Give a finished run a model name and a stage: *candidate*, *production* or *archived*. One version per model is in production, **Roll back** returns to the one before, and a run that fails a gate needs a second confirmation. Agents can then ask for `npc-intent` by name, without knowing a run number.

**Workspace tab** 💾 Back up everything, or just this pipeline with its data and runs, into one zip. Upload it on another computer and press **Restore**. Restoring adds things next to what is there and never overwrites. Backups hold no tokens or passwords.

---

## 🧩 Custom models

Pick **Custom plugin** in the Model panel and press **Write a new one**. Agents do the same with `msmf_save_plugin`. The network is ready at once, with its options as fields. You can also drop a Python file into [plugins/](plugins/). [plugins/gated_mlp.py](plugins/gated_mlp.py) is a working example.

> [!WARNING]
> Custom models are Python code that runs inside the MSMF container with MSMF's own rights: it can change the workspace, use the network and read tokens set in `.env`, such as `HF_TOKEN`. Agents can write them by default. To stop that, restrict agents (see above), or set `MSMF_PLUGINS=off` to disable custom models for everyone.

---

## ⚙️ Settings

All optional, in `.env`:

| Setting | What it does |
|---|---|
| `MSMF_DATA_DIR` | Your data folder, mounted read only at `/data` |
| `MSMF_LLM_URL`, `MSMF_LLM_MODEL` | Local LLM for synthetic text (default Ollama on this computer, `qwen3:8b`) |
| `MSMF_LLM_ALLOWED_HOSTS` | Hosts the LLM generator may call (local only by default) |
| `MSMF_MCP_TOKEN` | Require a bearer token on `/mcp` |
| `MSMF_MCP_ALLOWED_HOSTS` | `Host` headers `/mcp` accepts (DNS-rebinding protection) |
| `MSMF_RESTRICT_AGENTS` | `on` makes agents ask before opening a folder and stops them changing model code (default `off`) |
| `MSMF_PLUGINS` | `off` disables custom models for everyone (default `on`) |
| `HF_TOKEN` | Gated Hugging Face datasets |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | Kaggle downloads |
| `MSMF_DOWNLOAD_MAX_GB` | Download size cap (default 5) |

---

## 🐳 Docker cheat sheet

| I want to… | Command |
|---|---|
| 🚀 Start (and rebuild if code changed) | `docker compose up -d --build` |
| ⏹️ Stop | `docker compose down` |
| 📜 Watch the logs | `docker compose logs -f msmf` |
| 🧪 Run the fast tests (seconds) | `docker compose run --rm msmf pytest` |
| 🏋️ Run the training tests (a few minutes) | `docker compose run --rm msmf pytest -m "slow and not network"` |
| 🌍 Run the pretrained-model tests (downloads a small model) | `docker compose run --rm msmf pytest -m network` |
| 🎮 Check the GPU inside the container | `docker compose exec msmf nvidia-smi` |
| 🐚 Open a shell inside | `docker compose exec msmf bash` |
| 🔥 Front-end dev server with hot reload | `docker compose --profile dev up` ➜ http://127.0.0.1:5173 |
| 🤖 Connect Claude Code | `claude mcp add --transport http msmf http://127.0.0.1:8740/mcp` |
| 🐝 Open the canvas on the BOTIS workspace | `docker compose -f docker-compose.yml -f docker-compose.botis.yml up -d` |
| 💾 Back up the workspace | **Workspace** tab, or `docker run --rm -v msmf_workspace:/w -v ${PWD}:/b alpine tar czf /b/msmf-workspace.tgz -C /w .` |
| 🧹 Delete everything MSMF stored | `docker compose down -v` ⚠️ removes all datasets, runs, checkpoints and downloaded models |

---

## 💾 Where things live

| What | Where | Notes |
|---|---|---|
| 📁 Your data | `MSMF_DATA_DIR` ➜ `/data` | Read only, never modified |
| 🗄️ Workspace | Docker volume `msmf_workspace` ➜ `/workspace` | Datasets, pipelines, runs, jobs and exports. Lives inside Docker, outside OneDrive. |
| 🤗 Pretrained models | Docker volume `msmf_models` ➜ `/models` | Hugging Face and torchvision downloads, reused across runs |
| 🔊 Speech | `/workspace/speech` | Sentences already spoken, at most 300 MB. Safe to delete, never in backups. |
| ⚙️ Allowed folders | `/workspace/settings.json` | Edited from the Data source block |

Each run gets its own folder, `/workspace/runs/00001`:

```text
00001/
├── run.json                 ⚙️ settings, status and summary
├── metrics.jsonl            📈 the live event stream (steps, epochs, GPU)
├── checkpoints/
│   ├── best.safetensors     🏆 weights of the best epoch
│   ├── last.safetensors
│   └── state.pt             ⏯️ what Resume needs, never put in backups
├── featurizer.json          🔤 vocabulary and scaling, plain JSON
├── labels.json              🏷️ label order
├── training.json            📝 settings and per-epoch history
├── eval/                    📊 one report and one predictions file per set
├── predictions/             📄 whole datasets you predicted
├── exports/                 📦 ONNX, INT8, JSON, the package zip and exports.json
├── card.json                📝 the parts of the model card you wrote
└── logs/train.log           📜
```

---

## 🛠️ Developing MSMF

```mermaid
flowchart LR
    UI[🖥️ React canvas<br/>web/] -- REST + WebSocket --> API[⚡ FastAPI<br/>msmf/api]
    AG[🤖 AI agent] -- MCP /mcp --> API
    API --> F[🏭 Factory<br/>msmf/service.py]
    F -- one run at a time --> W[🏋️ Training worker<br/>msmf/train/worker.py]
    F -- background jobs --> J[⏱️ Job runner<br/>msmf/tasks.py]
    W -- checkpoints, reports --> WS[(💾 /workspace)]
    J -- datasets, exports --> WS
    F -- reads only --> D[(📁 /data)]
    classDef ui fill:#2E7CF6,color:#fff,stroke:#1E2321
    classDef api fill:#0B6E62,color:#fff,stroke:#1E2321
    classDef w fill:#E8772E,color:#fff,stroke:#1E2321
    classDef ag fill:#7A5AF8,color:#fff,stroke:#1E2321
    class UI ui
    class API,F api
    class W,J w
    class AG ag
```

* 🏭 The canvas and the MCP server call the same `Factory`, so both always agree.
* 🧩 The API never trains. Every run and every slow job is its own process, so a crash or out-of-memory error can't take the app down.
* 📄 Files are the source of truth: no database, just JSON and Parquet in the workspace.
* 🔥 `docker compose --profile dev up` runs Vite with hot reload in a Node container and proxies API calls to the `msmf` service.
* 🔁 Changed Python code? `docker compose up -d --build` rebuilds in seconds, because PyTorch sits in its own cached layer.
* 🤝 `msmf/capabilities.py` lists every capability with its MCP tool and its canvas route. Add yours there, or `tests/test_parity.py` fails.
* ✅ Tests: 56 fast tests (data, generators, checks, metrics, jobs, MCP over HTTP, shared editing, backups, parity), 9 slow end-to-end trainings, and network tests with a real pretrained model.

---

## 🧯 Troubleshooting

### 🩹 MSMF mends most things by itself

| What goes wrong | What happens |
|---|---|
| 🔌 The server stops or the connection drops | A banner says so and the page reconnects. Your latest changes stay in the browser, even if you reload, and are saved when MSMF is back. |
| 🏋️ MSMF stops while a run is training | The run is marked **Interrupted**. **Resume** carries on from its last finished epoch. |
| 📄 A file in the workspace is damaged | It is set aside as `*.damaged-…`, never deleted, and the spare copy or the pipeline's history is used instead. |
| 🧩 One panel of the page fails | Only that panel shows an error, with a button to try again. The rest keeps working. |
| 🔊 The voice fails | The guide goes on without it, says why on the card, and tries again at the next step. |
| 🎓 The practice project is changed or deleted | The guide notices, and one button puts it right. |
| 🐳 Docker restarts | MSMF comes back by itself. To keep it off, run `docker compose stop`. |

### 🔎 The rest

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

MSMF halves the batch automatically. If it still fails, use fewer or narrower layers, a shorter `max_length` for a transformer, or a smaller image size. **Check shapes** shows the peak memory before you train.
</details>

<details>
<summary>🦙 <b>"Could not reach the LLM"</b> when generating</summary>

Start Ollama (or llama.cpp) on this computer and pull the model, for example `ollama pull qwen3:8b`. To use another server, set `MSMF_LLM_URL` and add its host to `MSMF_LLM_ALLOWED_HOSTS`. Pattern, table and copy generators need no LLM.
</details>

<details>
<summary>🤖 <b>An agent gets 401 or 421 from /mcp</b></summary>

401: `MSMF_MCP_TOKEN` is set, so send `Authorization: Bearer <token>`. 421: the `Host` header isn't allowed. Connect with `127.0.0.1`, `localhost` or `host.docker.internal`, or add the name to `MSMF_MCP_ALLOWED_HOSTS`.
</details>

<details>
<summary>🔌 <b>Port 8740 is already in use</b></summary>

Change the left side of `"127.0.0.1:8740:8740"` in `docker-compose.yml`, for example `"127.0.0.1:8750:8740"`, and open that port instead.
</details>

<details>
<summary>🐢 <b>The first build is slow</b></summary>

It downloads PyTorch with CUDA once. Later builds reuse that layer, so they're quick. The first transformer or embeddings run also downloads its pretrained model once into the `msmf_models` volume.
</details>

---

## 🗺️ Roadmap

| | Milestone | What's in it |
|:-:|---|---|
| ✅ | **M0 Skeleton** | App, workspace, canvas, GPU status |
| ✅ | **M1 Data** | Link and upload, profiling, field map, splits, data checks |
| ✅ | **M2 Model and train** | Linear and dense networks, to-scale layer stack, estimates, Check shapes, queued GPU runs, live curves, stop |
| ✅ | **M3 Evaluate** | Full report, run list, gates, golden tests, calibration, compare runs, score other datasets |
| ✅ | **M4 Export** | ONNX, INT8 with parity checks, tested package, model card, try-it box |
| ✅ | **M5 Text models** | Sentence embeddings, character n-grams, Text CNN, transformer fine-tuning |
| ✅ | **M6 Extend** | Sweeps, image classification, synthetic data, public downloads |
| ✅ | **M7 Agents** | MCP server, background jobs, guide, resources and prompts, a default BOTIS service |
| ✅ | **M8 Together** | Same abilities for people and agents (66 tools), live shared editing, history, resume, multi-label, repeats, releases, backups, plugins |
| 🔜 | **Later** | Object detection, segmentation, audio, LLM fine-tuning |

The full plan, with every decision and its reason, is in 📘 [PLAN.md](PLAN.md). The six original design mockups are in 🎨 [mockups/](mockups/).

---

## 🗂️ Project layout

```text
Mad-Scientists-Model-Factory/
├── 🐳 Dockerfile              front-end build + Python/PyTorch image
├── 🐳 docker-compose.yml      app, GPU, volumes, dev profile
├── 🐝 docker-compose.botis.yml  opens the canvas on the BOTIS workspace
├── 🧩 plugins/               your own models
├── 📘 PLAN.md                 the build plan
├── 🤖 AGENTS.md               rules for coding agents working on this repo
├── docs/MCP.md                🤖 the agent reference
├── msmf/                      🐍 back end
│   ├── api/app.py             ⚡ HTTP + WebSocket API, mounts /mcp, serves the front end
│   ├── course/                🎓 the Learn course: lessons in Markdown, the maths reader, the practice project
│   ├── mcp_server.py          🤖 the 66 MCP tools, resources and prompts
│   ├── mcp_service.py         🔌 the MCP server on its own (python -m msmf mcp)
│   ├── requirements*.txt      📋 what to install: PyTorch first, then the rest
│   ├── service.py             🏭 the Factory: one API for the canvas and agents
│   ├── workbench.py          🤝 history, corrections, releases, backups
│   ├── capabilities.py       ⚖️ every capability with its tool and its route
│   ├── plugins.py            🧩 loads custom models
│   ├── jobs.py, tasks.py      ⏱️ background jobs in their own processes
│   ├── data/                  📂 files, datasets, splits, checks, synthetic data, downloads
│   ├── models/                🧠 pipeline spec, features, layer table, model builder
│   ├── train/                 🏋️ worker, run queue, Check shapes, sweeps, repeats
│   ├── eval/                  📊 reports, gates, golden tests, calibration, comparisons
│   ├── serve/                 📦 ONNX export, parity checks, package, predictor
│   └── docs/                  📝 model and dataset cards, the agent guide
├── web/src/                   🖥️ front end (React, React Flow, zustand)
│   ├── canvas/                🏭 the factory floor: blocks and wires
│   ├── inspector/             ⚙️ settings for the selected block
│   ├── drawer/                📈 rows, training, report, errors, runs, releases, card, jobs, activity, workspace
│   └── ui/                    🎨 layer stack, charts, Markdown, controls
├── tests/                     🧪 pytest suite
├── data/                      📁 default data mount (ignored by git)
└── mockups/                   🎨 the six original designs
```

<div align="center">

Made for fast, honest model experiments, by people and agents alike. 🧪⚡🧠🤖

</div>
