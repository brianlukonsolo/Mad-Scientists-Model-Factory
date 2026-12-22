# Mad Scientist's Model Factory (MSMF): build plan

A local-first app for building, training and evaluating machine learning models. You give it data (upload a file or point to a folder), choose the model's layers, press **Train**, and get an evaluation report without writing code. Everything runs on this PC and its RTX 4090. Nothing leaves the machine.

It is built for the kind of work D.A.R.S. needs: text classifiers trained from JSONL splits, small compact models next to fine-tuned MiniLM/TinyBERT encoders, INT8 exports, and evaluation broken down by domain. It should be general enough for any tabular or text task.

**Decided on 2026-12-21:** the name is **Mad Scientist's Model Factory (MSMF)**, and the front end is the **node canvas** (mockup 3) with the **to-scale layer stack** from mockup 1 built into it. See [Front-end direction](#11-front-end-direction-the-factory-floor). The six original mockups stay in [`mockups/`](mockups/) for reference.

---

## 1. Goals and non-goals

**Goals**

1. **One clear flow:** Data, Prepare, Model, Train, Evaluate, Export. Every step has defaults, so the shortest path is: choose data, choose the column to predict, set the number of layers, press Train.
2. **Two ways to bring data:** upload from the browser, or point to a file or folder that already sits on disk (for example `DARS/data/*.jsonl`) without copying it.
3. **Layers as a first-class control:** set how many hidden layers there are and their sizes. See the parameter count, memory estimate and expected epoch time before training.
4. **Training with one button:** run in a separate worker process on the GPU, with live curves, stop and resume, and recovery from out-of-memory errors.
5. **Evaluation built in:** every run is evaluated automatically on dev, test and any extra evaluation sets, with per-class, per-slice, calibration, abstention ("clarify") and latency results, plus run-to-run comparison.
6. **Reproducible:** every run records its dataset hash, config, seed, code version and environment, in the same spirit as `models/minilm/training.json` in D.A.R.S.
7. **Exports that plug into other projects:** safetensors, ONNX, INT8 ONNX, compact JSON weights, and a model card.

**Non-goals (for now)**

- Multi-user accounts, cloud training, or a hosted service.
- LLM pre-training or large generative model fine-tuning. Unsloth already covers that.
- Becoming a notebook replacement. Custom code is an escape hatch, not the main path.

---

## 2. The user flow

```mermaid
flowchart LR
  A[1. Data<br/>upload or point to path] --> B[2. Prepare<br/>columns, splits, checks]
  B --> C[3. Model<br/>layers and sizes]
  C --> D[4. Train<br/>one button, live monitor]
  D --> E[5. Evaluate<br/>report, slices, errors]
  E -->|change layers or settings| C
  E --> F[6. Export<br/>ONNX, INT8, JSON, card]
  E -->|try it| G[Playground<br/>type input, see prediction]
```

| Step | What you do | What the app does for you |
|---|---|---|
| 1. Data | Drag a file in, or choose **Use a folder on this PC** and select a path | Detects the format, hashes the files, previews 50 rows, records a dataset version |
| 2. Prepare | Choose the column to predict and, optionally, a slice column (such as `domain`). Accept or change the split | Infers column types, profiles classes and text lengths, finds duplicates and leakage between splits, uses existing `train/dev/test` files when present |
| 3. Model | Choose a template, set **Hidden layers** to a number, adjust widths | Shows the layer stack, trainable parameters, VRAM estimate and a measured epoch time from a 20-batch dry run |
| 4. Train | Press **Train** | Queues the run, starts a worker on the GPU, streams loss, accuracy, learning rate and GPU load, keeps the best checkpoint, stops early when dev stops improving |
| 5. Evaluate | Read the report, open mistakes, compare with earlier runs | Scores every evaluation set, finds the weakest slice and the most confused classes, checks your pass/fail gates |
| 6. Export | Choose formats | Writes files, checks that INT8 matches full precision, writes the model card and `training.json` |

A **Run again with changes** action is always available from Evaluate. It copies the run's config into the Model step, so iterating on layer count is a two-click loop.

---

## 3. Architecture

```mermaid
flowchart TB
  subgraph Browser
    UI[React app<br/>Vite, TypeScript]
  end
  subgraph Local server [Python 3.12, 127.0.0.1 only]
    API[FastAPI<br/>REST + WebSocket]
    DB[(Run index<br/>run folders, SQLite later)]
    Q[Job queue<br/>table in SQLite]
  end
  subgraph Workers
    W1[Training worker<br/>one GPU job at a time]
    W2[Eval and profiling worker<br/>CPU]
  end
  FS[(Workspace folder<br/>datasets, runs, exports)]
  UI <-->|HTTP + WS| API
  API --- DB
  API --> Q
  Q --> W1
  Q --> W2
  W1 -->|metrics.jsonl, checkpoints| FS
  W2 -->|profiles, eval json| FS
  API -->|tails events| FS
```

**Key decisions**

- **The API never trains.** Each run starts as its own subprocess (`python -m msmf.train.worker --run <id>`). A crash or CUDA out-of-memory error cannot take down the server. The worker records its PID, and Stop sends a graceful stop request, then force-ends the process after a timeout.
- **One GPU job at a time** by default (configurable). CPU jobs such as profiling, evaluation and ONNX export run alongside it.
- **Files are the source of truth** for datasets, pipelines and runs. The first build lists them by reading their folders and keeps the run queue in the server process. A SQLite index (`msmf reindex` rebuilds it) is added once folder scans become slow.
- **Live updates:** the worker appends events to `metrics.jsonl` and publishes them on a local queue. The API forwards them over a WebSocket (`/ws/runs/{id}`). After a reload the UI replays from the file, so a refresh never loses the chart.
- **Workspace outside OneDrive.** In Docker the workspace is the named volume `msmf_workspace`, mounted at `/workspace`; `MSMF_WORKSPACE` overrides it. The D.A.R.S. setup notes already keep private data out of cloud sync, and checkpoints are large. The app warns if the workspace is inside a synced folder.

### Tech stack

| Layer | Choice | Why |
|---|---|---|
| Backend | Python 3.12, FastAPI, Uvicorn, Pydantic v2 | Typed request schemas and the same Python as D.A.R.S. |
| Storage | SQLite (SQLModel + Alembic), files on disk | No server to run; easy to back up |
| Training | PyTorch 2.7+ (cu128), bf16 AMP, safetensors | Matches the existing D.A.R.S. setup on the 4090 |
| Data | Polars + PyArrow (Parquet cache), scikit-learn for splits and baselines | Fast profiling of 100k+ row files; lazy loading |
| Text | `tokenizers`, `transformers` (local cache only), sentence encoders | MiniLM/TinyBERT fine-tunes and frozen embeddings |
| Export | ONNX, ONNX Runtime quantization (dynamic INT8) | Same INT8 path D.A.R.S. uses |
| GPU stats | `pynvml` | Utilisation, VRAM and temperature for the monitor |
| Frontend | React 19, TypeScript, Vite, TanStack Router + Query, Zustand | Typed, fast dev loop, URL-addressable screens |
| UI kit | Tailwind CSS v4 with design tokens, Radix primitives | The chosen mockup becomes the token set |
| Charts | uPlot for live curves, visx (or ECharts) for heatmaps and bars | uPlot streams thousands of points without lag |
| Optional | React Flow (canvas design), Monaco (IDE design), react-dropzone | Only included if the chosen design needs it |
| Packaging | Docker Compose only, with the GPU passed through (`docker compose up -d --build`) | Decided 2026-12-21: nothing runs on the host. Docker Desktop on Windows passes the GPU through WSL 2 |

---

## 4. Data

### 4.1 Bringing data in

| Source | How it works |
|---|---|
| **Upload** | Drag and drop or browse. Chunked, resumable upload (8 MB chunks) so a 2 GB file survives a refresh. Stored under `datasets/<id>/v<n>/raw/`. |
| **Folder or file on this PC** | A browser cannot read absolute paths, so the server provides a directory browser limited to **allowed roots** that you set in Settings (for example `C:\Users\brian\OneDrive\Documents\GitHub` and `D:\data`). Choose **Link** (read in place, hash recorded, warns if the file changes) or **Copy** (snapshot into the workspace). |
| **Recipe** | A small registered Python transform that turns nested records into training rows. Example: a D.A.R.S. recipe that wraps `tools/prepare.py` and expands each conversation into per-participant rows labelled `observer`, `recipient`, `mention` and so on. Recipes are versioned and re-runnable. |

**Formats:** CSV/TSV, JSONL, JSON arrays, Parquet, Excel (first sheet), image folders with one subfolder per class (phase 2), and ZIP files of any of these.

**Nested JSON:** a field mapper lets you pick nested fields by path, for example `request.text` as the text input and `family` as the label, and flattens them on import.

### 4.2 Dataset versions

Every import creates an immutable version with a `manifest.json`:

```json
{
  "dataset": "dars-routing",
  "version": 3,
  "source": {"kind": "link", "paths": ["C:/.../DARS/data/train.jsonl", "..."]},
  "files": [{"path": "train.jsonl", "sha256": "…", "rows": 97324}],
  "schema": [{"name": "request.text", "type": "text", "role": "input"},
             {"name": "label", "type": "category", "role": "target"},
             {"name": "domain", "type": "category", "role": "slice"}],
  "splits": {"train": 97324, "dev": 4742, "test": 1200},
  "eval_sets": {"acceptance": 1200, "challenge": 600, "field": 400},
  "created": "2026-12-21T10:42:00Z"
}
```

A run always points to a dataset version, never to "the latest file", so results stay reproducible.

### 4.3 Prepare: column roles, checks and splits

- **Column roles:** `input`, `target`, `slice` (for per-group evaluation), `group` (keeps related rows in the same split, such as a conversation ID), `weight`, `ignore`.
- **Automatic profile:** row counts, missing values, type inference, class balance, text length histogram, numeric distributions.
- **Checks that block or warn:**
  - Exact duplicate rows across train and test (blocks until resolved or acknowledged).
  - Near-duplicate text across splits (MinHash, warns with examples).
  - A group key that appears in more than one split (blocks).
  - Classes with fewer than 10 examples (warns, suggests merging or class weights).
  - Target column that leaks into an input column (perfect correlation, warns).
- **Splits:** use existing files (the D.A.R.S. `train/dev/test.jsonl` pattern), or generate them as random, stratified, grouped or time-based, with a fixed seed. Extra named sets such as `acceptance`, `challenge` and `field` attach as **evaluation sets**.
- **Tuning flag:** an evaluation set can be marked "used for tuning". Reports then label its scores as development scores, the way the D.A.R.S. README separates its first pass from the blind set.

---

## 5. Model builder

### 5.1 Model spec

A model is a declarative JSON document, validated by Pydantic and compiled to a PyTorch `nn.Module` by `msmf/models/builder.py`. The UI edits this document; the advanced view shows it as YAML.

```json
{
  "task": "multiclass",
  "input": {"kind": "text", "encoder": "minilm-l6", "encoder_layers": 6, "freeze": "all", "pooling": "mean"},
  "hidden": [
    {"units": 512, "activation": "gelu", "dropout": 0.1, "norm": "layer"},
    {"units": 256, "activation": "gelu", "dropout": 0.1, "norm": "layer"},
    {"units": 128, "activation": "gelu", "dropout": 0.1, "norm": "layer"}
  ],
  "residual": false,
  "head": {"classes": 11},
  "loss": {"kind": "cross_entropy", "label_smoothing": 0.05, "class_weights": "balanced"}
}
```

### 5.2 Templates

| Template | Input | Layer controls | Good for |
|---|---|---|---|
| **Linear** | Tabular or text (TF-IDF / hashed n-grams) | None (zero hidden layers) | Baselines; exports to compact JSON weights like the five D.A.R.S. weight files |
| **MLP** | Tabular, or text through TF-IDF features (first build) or frozen sentence embeddings (M5) | Hidden layers 0–12, units, activation, dropout, norm, residual | Most tabular and small text tasks |
| **Text CNN / EmbeddingBag** | Tokenised text | Embedding size, filter sizes, hidden layers | Fast text classifiers with no pretrained encoder |
| **Transformer fine-tune** | Text | Encoder layers to keep (truncation), layers to freeze, head hidden layers | MiniLM-L6 and TinyBERT routers, like D.A.R.S. 2.x |
| **Image CNN** (phase 2) | Image folder | Blocks, channels per block, head layers | Vision tasks |

### 5.3 The layer control

- **Hidden layers** is a stepper (0–12) with presets: Tiny (1 × 64), Small (2: 256, 128), Medium (3: 512, 256, 128), Large (4: 1024, 512, 256, 128).
- **Shape mode:** *Funnel* (each layer half the previous one), *Constant*, or *Custom* (edit each width).
- Adding or removing a layer updates the stack immediately and shows:
  - trainable and frozen parameter counts,
  - estimated VRAM for the chosen batch size (activations plus optimizer state),
  - measured time per epoch after a 20-batch dry run on the real data,
  - a warning when the model is large relative to the training set (for example parameters greater than 50× training rows).
- **Shape check:** the builder runs one batch through the model before the Train button is enabled, so shape errors appear in the Model step, not 10 minutes into training.

### 5.4 Advanced escape hatch

A project can register a custom module in `plugins/<name>.py` that implements `build(spec) -> nn.Module`. Plugins run arbitrary code. Since 0.4.0 they are on by default and agents can write them; `MSMF_RESTRICT_AGENTS` and `MSMF_PLUGINS` limit that.

---

## 6. Training

### 6.1 Training config (defaults in brackets)

- Optimizer: AdamW [lr 3e-4 for MLP, 3.5e-5 for encoder fine-tunes], weight decay [0.01].
- Schedule: linear warmup [5%] then cosine, or one-cycle, or constant.
- Batch size [128], with **Find largest batch** that tests what fits in VRAM.
- Epochs [20] with **early stopping** on the monitored dev metric [macro F1, patience 3].
- Precision [bf16 AMP on CUDA, fp32 on CPU], gradient clipping [1.0].
- Imbalance handling: class weights [balanced], focal loss, or oversampling.
- Seed [20261220], deterministic mode toggle (slower, bit-for-bit repeatable).
- Device [auto: CUDA if available, else CPU].

### 6.2 What happens when you press Train

1. The API validates the config and model spec, then writes `runs/<id>/config.json`, `model_spec.json` and `env.json` (Python, PyTorch, CUDA and driver versions, GPU name, git commit of any linked repo, dataset hash).
2. A job enters the queue. If the GPU is busy, the run shows **Queued, position 2** and an estimated start time.
3. The worker subprocess loads the cached Parquet data, builds the model, runs the shape check and starts training.
4. Every 25 steps it emits `step` events (loss, learning rate, samples/s). At each epoch end it evaluates on dev and emits `epoch` events (dev loss, accuracy, macro F1). Every 2 seconds it emits `gpu` events (utilisation, VRAM, temperature, power).
5. It saves `last.safetensors` every epoch and `best.safetensors` when the monitored metric improves.
6. On completion it queues the evaluation job (section 7) automatically.

### 6.3 Controls and recovery

- **Stop** (finishes the current step, saves `last`, marks the run stopped), **Resume** (continues from `last` with the same seed and schedule), **Cancel** (discards).
- **Out of memory:** the worker catches CUDA OOM, saves state and offers **Retry with batch 64**. An option makes this automatic.
- **Crash:** stderr is captured in `logs/train.log` and shown in the run page with the last 200 lines.
- **Sweeps (phase 2):** choose 2–3 settings to vary (for example hidden layers 2–5 and dropout 0.0–0.3). Each trial is a normal run, and the comparison view ranks them. Optuna can come later.

### 6.4 Run folder

```
runs/2026-12-21_1042_mlp-3x/
  config.json          training settings
  model_spec.json      layers
  env.json             versions, GPU, dataset hash, git commit
  metrics.jsonl        step, epoch and gpu events
  training.json        D.A.R.S.-compatible summary (model, base, device, seed, lr, batch, epochs, rows, labels, params, history)
  checkpoints/best.safetensors, last.safetensors
  eval/<set>.<backend>.json
  predictions/<set>.parquet
  logs/train.log
```

---

## 7. Evaluation

Evaluation runs automatically after training. **Evaluate on another dataset** works for any finished run at any time.

### 7.1 Metrics

| Task | Metrics |
|---|---|
| Classification | Accuracy, balanced accuracy, macro, micro and weighted F1, per-class precision, recall, F1 and support, log loss, ROC-AUC and PR-AUC (one-vs-rest), top-k accuracy |
| Regression | MAE, RMSE, R², MAPE, residuals against predicted values, error distribution |
| All | Bootstrap 95% confidence intervals on the main metric; comparison to automatic baselines (majority class and linear) |

### 7.2 Views

1. **Summary:** the main metric with its confidence interval, change from the previous best run, pass/fail gate badges, and a plain-language sentence ("Correct on 1,158 of 1,200 test rows. Weakest group: mixed, 94.4%.").
2. **Confusion matrix:** counts or normalised by row. Clicking a cell opens those examples in the error explorer.
3. **Per class:** precision, recall, F1 and support, sorted by F1, with the worst classes highlighted.
4. **Slices:** metrics for each value of every `slice` column (for D.A.R.S., `assembly`, `experts`, `mixed`, `staff`) with the difference from the overall score.
5. **Calibration:** reliability diagram and expected calibration error (ECE). Optional temperature scaling fitted on dev.
6. **Abstention ("clarify"):** coverage against accuracy as the confidence threshold moves. Pick a threshold and see how many items would be routed and how many would be sent to clarification, the same routed/right/clarified counts D.A.R.S. reports today.
7. **Error explorer:** a table of wrong predictions with input text, true label, predicted label and confidence. Filter by class pair or slice, sort by confidence (confident mistakes first). Tag rows as "label noise" and export them.
8. **Latency:** p50 and p95 milliseconds per item and throughput for PyTorch CUDA, PyTorch CPU, ONNX FP32 and ONNX INT8, plus an accuracy parity check between backends (D.A.R.S. keeps `cpu`, `cuda` and `int8` result files for this reason).

### 7.3 Comparing runs

Select 2–4 runs to see:

- config differences only (for example "hidden layers 3 → 4, dropout 0.1 → 0.2"),
- overlaid training curves,
- metric deltas with confidence intervals and a McNemar test on the shared test set,
- per-slice deltas,
- **flips:** examples that one run gets right and the other gets wrong.

### 7.4 Gates and test-set discipline

- A project can define gates, for example `test macro_f1 >= 0.90`, `no slice below 0.85`, `int8 within 0.5 points of fp32`, `p95 latency <= 8 ms on CPU`. Each run shows Pass or Fail per gate.
- The test set is for final checks. Opening test results for a run that is still being tuned shows a reminder, and every view of test results is logged in the run history.

---

## 8. Export and use

| Format | Contents |
|---|---|
| PyTorch | `model.safetensors`, `model_spec.json`, label map, tokenizer or vectorizer |
| ONNX FP32 | Opset 17, dynamic batch axis, verified against PyTorch outputs |
| ONNX INT8 | Dynamic quantization; export fails if accuracy drops more than the parity gate allows |
| Compact JSON | For linear models and small MLPs: `labels`, `bias`, `terms` or weight matrices, in the same layout as the D.A.R.S. `weights.json` files |
| Model card | Markdown: data, intended use, metrics by slice, limits, training settings, and `training.json` |
| Snippet | Python code to load and predict, with the exact preprocessing |

**Playground:** type an input (or paste a JSON row) and see the predicted label, the top-5 probabilities and the latency. It uses the same exported files, so what you test is what you ship.

**Send to project:** copy an export into a chosen folder, for example `DARS/models/<name>/`, and print the follow-up commands from the D.A.R.S. maintenance notes. MSMF never edits another repository's git history.

---

## 9. API

REST under `/api`, JSON in and out, OpenAPI documentation at `/api/docs`.

| Method and path | Purpose |
|---|---|
| `GET /api/projects`, `POST /api/projects` | List or create projects |
| `POST /api/datasets/upload` (chunked) | Upload files |
| `GET /api/fs/browse?path=` | Browse allowed roots |
| `POST /api/datasets` | Register a dataset from an upload, path or recipe |
| `GET /api/datasets/{id}/versions/{v}/profile` | Profile and checks |
| `PUT /api/datasets/{id}/versions/{v}/schema` | Set column roles and splits |
| `POST /api/models/validate` | Validate a spec and return parameters, VRAM estimate and shape check |
| `POST /api/models/dry-run` | Time 20 batches |
| `POST /api/runs` | Create and queue a run |
| `POST /api/runs/{id}/stop`, `/resume`, `/cancel` | Run control |
| `GET /api/runs/{id}/metrics?since=` | Replay events |
| `WS /ws/runs/{id}` | Live events |
| `POST /api/runs/{id}/evaluate` | Evaluate on a chosen dataset or set |
| `GET /api/runs/{id}/eval/{set}` | Metrics, confusion matrix, slices, calibration |
| `GET /api/runs/{id}/errors?set=&true=&pred=` | Paged mistakes |
| `GET /api/compare?runs=a,b,c` | Comparison payload |
| `POST /api/runs/{id}/export` | Build exports |
| `POST /api/runs/{id}/predict` | Playground prediction |
| `GET /api/system` | GPU, CUDA, disk space, queue |

---

## 10. Front end

### 10.1 App shell

Every design direction shares the same structure, so any of the six mockups can be built on the same components:

- **Navigation** for the flow (Data, Prepare, Model, Train, Evaluate, Export), plus Runs, Playground and Settings.
- **Project switcher** (for example "DARS routing").
- **System status** always visible: GPU name, utilisation and VRAM, and the queue ("1 running, 1 queued").
- **Primary action** in a fixed place: Continue during setup, **Train** in the Model step, Stop while training, Run again with changes after evaluation.
- **URL for every screen,** for example `/p/dars/runs/42/evaluate?set=test&slice=mixed`, so links and the browser Back button work.

### 10.2 Screens

| Screen | Main parts |
|---|---|
| **Home** | Recent projects, recent runs with status and main metric, **New model** button |
| **Data** | Two large choices: **Upload files** (drop zone) and **Use a folder on this PC** (path picker with allowed roots); then format detection, preview table and field mapper |
| **Prepare** | Column list with role selectors; profile charts (class balance, text lengths); checks list with blocking items first; split editor |
| **Model** | Template picker; layer stack with the hidden-layer stepper and width controls; live parameters, VRAM and epoch time; training settings in a collapsed **Advanced** section; **Train** button |
| **Train (live)** | Loss and metric curves (train and dev), epoch progress and ETA, GPU panel, epoch table, log stream, Stop and Resume |
| **Evaluate** | Summary sentence and gates; confusion matrix; per class; slices; calibration; abstention threshold; error explorer; latency |
| **Compare** | Run picker, config diff, overlaid curves, metric deltas, flips |
| **Export** | Format checkboxes, parity results, model card preview, **Send to project** |
| **Playground** | Input box, prediction with probabilities and latency |
| **Runs** | Table of runs, filterable by dataset, template, status and gate result; multi-select to compare |
| **Settings** | Workspace path, allowed roots, device, default seed, plugins, theme |

### 10.3 Interaction rules

- Defaults everywhere. Advanced settings are collapsed but never hidden behind a mode switch.
- The Train button is disabled until the shape check passes, and it says why when it is disabled ("Choose the column to predict").
- Live charts never reset on refresh, because they replay from `metrics.jsonl`.
- Long jobs show what is happening in words ("Epoch 7 of 20, about 3 minutes left"), not only a spinner.
- Keyboard: `T` trains, `S` stops, `E` opens Evaluate, `Ctrl+K` opens the command palette.
- Accessibility: visible focus, keyboard-reachable charts with table fallbacks, colour-blind-safe chart palette, and labels that do not depend on colour alone.

---

## 11. Front-end direction: the factory floor

Chosen on 2026-12-21: the **Pipeline Canvas** (mockup 3) is the structure, and the **layer stack drawn to scale** from **Clear Path** (mockup 1) is built into it.

- **Canvas:** the pipeline is a chain of blocks joined by wires: Data source, Field map, Split, Features, Hidden layers, Output, Trainer, Evaluator and Export. Wires carry what flows along them, such as row counts and tensor shapes (`128 × 20000`).
- **Hidden layers block:** shows the stack drawn to scale. Each layer is a bar whose width is proportional to its units, joined to the next by a tapered connector, with the unit count and parameter count on every layer. A stepper on the block changes the number of layers.
- **Inspector (right):** edits the selected block. For Hidden layers it shows the larger to-scale stack from mockup 1 with editable units, activation and dropout per layer, plus totals, memory and expected epoch time.
- **Block palette (left):** lists the block types and shows which are available yet.
- **Bottom drawer:** the live training monitor while a run is going (curves, epochs, GPU), then the evaluation report (summary, confusion matrix, per class, slices, abstention, calibration, mistakes, speed).
- **Top bar:** pipeline name, run picker, Check shapes and Run pipeline.
- **First build:** one pipeline template whose blocks you configure, move and inspect. Adding, removing and rewiring blocks arrives with the second template (Text CNN), when more than one graph shape is valid.

The other mockups remain useful references: Mission Control for the drawer's training monitor and Focus for the plain-language result summary.

---

## 12. Repository layout

```
Mad-Scientists-Model-Factory/
  PLAN.md
  README.md
  pyproject.toml
  compose.yaml                 CPU and GPU profiles, bound to 127.0.0.1
  msmf/
    api/                       FastAPI routers: projects, datasets, models, runs, eval, export, system
    core/                      settings, workspace, paths and allowed roots, events
    data/                      loaders (csv, jsonl, parquet, images), profiler, checks, splits, recipes
    models/                    spec schema, builder, templates, param and VRAM estimates
    train/                     worker entry point, loop, callbacks, checkpointing, OOM handling
    eval/                      metrics, confusion, slices, calibration, abstention, latency, compare
    export/                    safetensors, onnx, int8, json weights, model card
  recipes/
    dars_routing.py            wraps DARS tools/prepare.py
  web/
    src/
      app/                     shell, routes, command palette
      features/                data, prepare, model, train, evaluate, compare, export, playground, runs, settings
      components/              canvas nodes, inspector panels, charts, layer stack, confusion matrix, path picker
      lib/                     api client, websocket, tokens
  tests/
    unit/  integration/  e2e/  golden/
  mockups/
```

---

## 13. Testing

- **Unit (pytest):** the builder produces the right shapes for 0–12 layers and every template; each metric matches scikit-learn on fixtures; splitters keep groups together; leakage checks catch planted duplicates.
- **Integration:** on CPU, a synthetic 2,000-row dataset goes from import to train to evaluate to export in under 60 seconds, and the INT8 parity check passes.
- **Determinism:** the same seed in deterministic CPU mode gives identical metrics twice.
- **GPU smoke test (local):** a 3-epoch MLP on the 4090 with bf16 and a forced OOM recovery.
- **Front end:** Vitest and Testing Library for components; Playwright end-to-end for upload CSV, set 3 layers, train, see the confusion matrix, export.
- **Golden test:** rebuild a D.A.R.S. model through MSMF (the linear intent model first, then the MiniLM router) and match the published D.A.R.S. metrics within a stated tolerance. This is the acceptance test that proves the tool is useful for real work.

---

## 14. Milestones

Each milestone ends with something usable.

| Milestone | Scope | Done when |
|---|---|---|
| **M0 Skeleton** | Repo, FastAPI, workspace settings, React canvas shell, `msmf up` | The app opens at `http://127.0.0.1:8740` and shows the GPU in the status bar |
| **M1 Data** | Upload, path picker with allowed roots, CSV/JSONL/Parquet, profile, column roles, splits, checks | A D.A.R.S. JSONL split imports by link with a correct profile and no copied data |
| **M2 Model and Train** | Spec schema, Linear and MLP templates, layer control, estimates, dry run, worker, live monitor, stop and resume | Changing hidden layers from 3 to 4 and pressing Train shows live curves on the 4090 |
| **M3 Evaluate** | Metrics, confusion matrix, per class, slices, calibration, abstention, error explorer, compare, gates | A finished run shows a full report and two runs can be compared |
| **M4 Export** | safetensors, ONNX, INT8 with parity, JSON weights, model card, playground, send to project | An INT8 export loads in a fresh Python process and matches the report |
| **M5 Text models** | Text CNN, transformer fine-tune with layer truncation and freezing, D.A.R.S. recipe, golden test | The golden test passes for the D.A.R.S. intent model and the MiniLM router |
| **M6 Extend** | Sweeps, image classification, plugins | As needed |
| **M7 Agents** | MCP server over the same Factory as the canvas, background jobs, synthetic data, public downloads, dataset and model cards, BOTIS proxy | An agent builds, evaluates, documents and exports a model with tools alone |

### Status on 2026-12-21

- **M0 done.** `docker compose up -d --build` serves the app on 127.0.0.1:8740 with the GPU passed through; the palette shows the GPU, its memory and load.
- **M1 done**, with one change: linked data is never modified, but MSMF writes a Parquet cache of it inside the workspace
  (outside OneDrive) so runs load quickly. Folders with mixed files skip single-record and different-column files and say why.
- **M2 done except resume.** Linear and MLP, 0 to 12 layers with the to-scale stack, estimates, Check shapes on the GPU,
  queued worker processes, live curves over a WebSocket, stop with evaluation of the best checkpoint. Resuming a stopped run is not built yet.
- **M3 mostly done.** Full report for every evaluation set and a runs table for comparison. Not built yet: quality gates,
  side-by-side compare of two reports, and a filterable error explorer (the report lists the 30 most confident mistakes).
- Tested end to end in the browser on the D.A.R.S. JSONL data (`request.text` to `mode`, sliced by `domain`): about 12 seconds per run on the RTX 4090.

### Status on 2026-12-21, version 0.2.0

- **M3 done** except the canvas side-by-side report compare. Gates, golden tests and temperature-scaled calibration run at the
  end of every run. `msmf_compare_runs` gives a paired bootstrap interval and McNemar's exact test, `msmf_get_errors` is the
  filterable error explorer (MCP only for now), and `msmf_evaluate_run` scores another dataset.
- **M4 done** except "send to project". ONNX (fp32) and dynamic INT8 with parity checks over up to 2,000 test rows, JSON weights,
  a zip package whose own `predict.py` is run once in a fresh process, a model card regenerated from the run, and a try-it box.
- **M5 done** except the D.A.R.S. recipe. Sentence embeddings, character n-grams, Text CNN, and transformer fine-tuning with
  layer freezing (no layer truncation). The D.A.R.S. golden test still needs a live run on that data, which needs the GPU.
- **M6 done** except plugins: Optuna sweeps (dev only, median pruning) and image classification with five torchvision backbones.
- **M7 done.** 36 MCP tools with annotations, resources, a prompt and a built-in guide; template, LLM, tabular and copula
  generators; Hugging Face, OpenML, Kaggle and URL downloads with licence and size checks; dataset cards; background jobs.
- **Not built then:** resume a stopped run, multi-label classification, LLM fine-tuning, object detection, plugins, stdio transport.
  0.4.0 added the first two and plugins.
- **Tests (Docker):** 24 fast, 5 slow end-to-end trainings and 1 network test with a real pretrained model, all passing; ruff clean.

### Status on 2026-12-21, version 0.3.0

- **MCP server on its own.** `python -m msmf mcp` serves only `/mcp` and `/health`, with a required bearer token beyond loopback,
  token rotation, an optional tenant check and DNS-rebinding protection. The dependency lists moved into the `msmf` folder
  (`requirements.txt`, read by pyproject, and `requirements-torch.txt`), so the folder carries everything the server needs.
- **BOTIS AI Agent Engine** runs a copy of the `msmf` folder as a default MCP server (`lib/msmf/msmf`, port 8067). Updating it
  means copying the folder over and rebuilding.
- **Known issue:** on small datasets the linear template's defaults (learning rate 0.001, batch 128, patience 8) stop before
  the model learns. 300 template rows gave 36% test accuracy at the defaults and 92% dev accuracy with a learning rate of 0.03.
- **Tests (Docker):** 27 fast tests passing; ruff clean.

### Status on 2026-12-22, version 0.4.0

- **Same abilities on both sides.** 66 MCP tools, each paired with a REST route that the canvas calls. `msmf/capabilities.py` is the list
  and `tests/test_parity.py` enforces it. Agents may open folders and write plugin code; an optional
  restriction, off by default, takes both away.
- **Working together.** Revisions, history with restore, a three-way merge on the canvas, an activity log that tells people from agents,
  live refresh, and one run queue and set of file locks for every MSMF process on a workspace.
- **Training.** Resume from the last epoch, multi-label classification, folds, repeats over seeds and folds, custom sweep spaces, plugins that people and agents can write.
- **After training.** Error explorer with label correction, batch prediction, run comparison on the canvas, releases with rollback, backups.
- **BOTIS.** `docker-compose.botis.yml` opens the canvas on the workspace that BOTIS agents use.
- **Not built:** LLM fine-tuning, object detection, segmentation, audio, stdio transport.

---

## 15. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Training data or checkpoints synced to OneDrive | The workspace is a Docker volume; warning when a path is inside a synced folder |
| The path picker exposes the whole disk | Allowed roots only, resolved real paths, symlink escapes refused, read-only access |
| Loading untrusted model files | safetensors only; `torch.load(weights_only=True)` for any legacy file; a restored backup's plugin code does not load until it is saved here |
| Network exposure | Bound to `127.0.0.1`; strict CORS; no telemetry; Hugging Face access in offline mode with a local cache only |
| GPU Docker friction on Windows | Docker Desktop with WSL 2 passes the GPU through; Check shapes and the palette show at once whether the GPU is visible |
| Large files freeze the UI | Server-side paging for previews and errors; Parquet cache; uPlot for streaming |
| Overfitting to the test set through repeated tuning | Test-view logging, tuning flags on evaluation sets, and gates evaluated on dev until a run is marked final |
| Scope creep | MVP is tabular and text classification and regression; images and sweeps come after M5 |

---

## 16. Open questions

1. Should the first golden test be the D.A.R.S. intent model (fast, linear) or the MiniLM router (the harder, more useful proof)?
2. Is image classification needed soon, or can it wait until after M5?
3. Should the repository stay private like D.A.R.S.?

### Learn (2026-12-22)

- **A course inside the app.** 48 lessons in Markdown under `msmf/course/lessons`, served to the canvas and to agents from the same files.
- **Maths without a library.** `msmf/course/maths.py` reads a small LaTeX-like notation into a tree in which every symbol carries its explanation. The tests fail when a symbol has none.
- **Guided mode uses the real app.** Steps point at controls by their visible names and check the real state (a setting, an open tab, a finished run), on a practice project that is created once.

### Spotlight and recovery (2026-12-22)

- **One checkable action per step.** The guide knows the exact control and the wanted value, so it can light it up, refuse anything else, do it for the person, and tell when it is done.
- **A guard, not disabled buttons.** Events are stopped at the window before the app sees them, so the app needs no guided-mode code. It is lifted while a save conflict is open.
- **Nothing is thrown away.** Damaged files are set aside and replaced from a spare or from history. Unsaved edits wait in the browser and are merged when the server is back.

### Reading aloud (2026-12-22)

- **Kokoro inside MSMF, on the processor.** The full ONNX model makes about ten seconds of speech in two, so it needs no second service and never takes memory from training. The files are pinned by revision and checksum in `msmf/voice_files.py`, baked into the image, and downloaded on first use where the image has none (BOTIS).
- **Words first.** `msmf/speech.py` turns Markdown, numbers, signs and formulas into words before anything is spoken, and a test reads all 48 lessons for signs that no voice can say.
- **Speed belongs to the player.** The browser changes the pace and keeps the pitch, so a new speed is heard at once and nothing is made twice.
