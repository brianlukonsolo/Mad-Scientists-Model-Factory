# Front-end mockups

Six directions for the ML Workbench front end. Every mockup uses the same example (a D.A.R.S.-style routing dataset, an MLP with three hidden layers, run 42), so you are comparing layout and look, not content. The numbers are illustrative sample values shaped like D.A.R.S. outputs. They are not real results.

| File | Direction | Screen shown |
|---|---|---|
| [00-overview.png](00-overview.png) | All six side by side | |
| [01-clear-path.png](01-clear-path.png) | Clear Path: guided stepper, light | Model step: layer stack drawn to scale, Train button in a summary rail |
| [02-mission-control.png](02-mission-control.png) | Mission Control: dark training monitor | Live training: loss trace, GPU instruments, epochs, domain scores, queue, log |
| [03-pipeline-canvas.png](03-pipeline-canvas.png) | Pipeline Canvas: node graph | Whole pipeline as blocks; hidden layers drawn as neurons; inspector on the right |
| [04-lab-notebook.png](04-lab-notebook.png) | Lab Notebook: one long page | Numbered cells from Data to Export, outputs under each, margin notes (full-page image) |
| [05-workbench-ide.png](05-workbench-ide.png) | Workbench IDE: three panes, dark | Layer table synced with the YAML spec; evaluation in the bottom panel |
| [06-focus.png](06-focus.png) | Focus: one step per screen | Results in plain language; every test message drawn as a dot |

## Re-render

The HTML sources are in `src/`, with shared sample data in `src/shared/data.js`. They load Google Fonts, so rendering needs a network connection.

```bash
./render.sh                 # all six
./render.sh 02-mission-control
```

`render.sh` uses `npx playwright screenshot` at 1600 × 1000 and 2× scale. The notebook is captured as a full page.
