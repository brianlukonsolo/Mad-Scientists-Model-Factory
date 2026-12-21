// Shared mock data for all six mockups: one D.A.R.S.-style routing dataset, one model, one run.
(function () {
  const labels = ["observer", "recipient", "mention", "named", "topic", "follow", "everyone", "none", "clarify", "task", "roundup"];
  const support = [214, 236, 98, 121, 104, 92, 77, 68, 83, 62, 45];
  // off-diagonal errors: [true, pred, count]
  const errors = [
    ["topic", "follow", 7], ["follow", "topic", 6],
    ["mention", "named", 4], ["named", "mention", 3],
    ["clarify", "none", 4], ["none", "clarify", 3],
    ["recipient", "observer", 4], ["observer", "recipient", 3],
    ["task", "recipient", 2], ["roundup", "everyone", 2], ["everyone", "roundup", 1],
    ["clarify", "topic", 1], ["named", "recipient", 1], ["follow", "clarify", 1]
  ];
  const n = labels.length;
  const cm = labels.map(() => new Array(n).fill(0));
  const idx = Object.fromEntries(labels.map((l, i) => [l, i]));
  support.forEach((s, i) => (cm[i][i] = s));
  errors.forEach(([t, p, c]) => { cm[idx[t]][idx[t]] -= c; cm[idx[t]][idx[p]] += c; });
  const perClass = labels.map((l, i) => {
    const tp = cm[i][i];
    const predCol = cm.reduce((a, r) => a + r[i], 0);
    const precision = tp / predCol, recall = tp / support[i];
    return { label: l, support: support[i], precision, recall, f1: (2 * precision * recall) / (precision + recall) };
  });

  // seeded random
  let seed = 20261220;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296);
  const stepsPerEpoch = 760;
  const stepLoss = [];
  for (let s = 0; s <= 11 * stepsPerEpoch; s += 25) {
    const base = 0.07 + 1.55 * Math.exp(-s / 340) + 0.36 * Math.exp(-s / 2600);
    stepLoss.push([s / stepsPerEpoch, base * (1 + (rnd() - 0.5) * 0.22)]);
  }

  window.WB = {
    project: "DARS routing",
    dataset: { name: "dars-routing", version: 3, train: 97324, dev: 4742, test: 1200, classes: 11,
      path: "C:\\Users\\brian\\OneDrive\\Documents\\GitHub\\AI-Discussion-Engine\\DARS\\data",
      files: ["train.jsonl", "dev.jsonl", "test.jsonl", "acceptance.jsonl", "challenge.jsonl", "field.jsonl"] },
    model: {
      name: "Router MLP",
      encoder: "MiniLM-L6 sentence encoder",
      inputDim: 384,
      hidden: [ { units: 512 }, { units: 256 }, { units: 128 } ],
      outputs: 11, activation: "GELU", dropout: 0.1,
      trainable: 362763, frozen: 22713216, vramGb: 3.1, epochSeconds: 18
    },
    run: { id: 42, epoch: 7, epochs: 20, bestEpoch: 8, stoppedAt: 11, elapsed: "2:14", eta: "about 3 min" },
    gpu: { name: "RTX 4090", util: 86, vramUsed: 5.8, vramTotal: 24, temp: 61, power: 287 },
    history: {
      trainLoss: [1.08, 0.42, 0.27, 0.20, 0.16, 0.135, 0.118, 0.105, 0.095, 0.088, 0.083],
      devLoss:   [0.52, 0.31, 0.24, 0.205, 0.188, 0.179, 0.174, 0.172, 0.175, 0.178, 0.181],
      devF1:     [0.842, 0.896, 0.917, 0.928, 0.934, 0.939, 0.941, 0.943, 0.942, 0.941, 0.940],
      devAcc:    [0.871, 0.917, 0.936, 0.946, 0.951, 0.955, 0.958, 0.960, 0.959, 0.959, 0.958],
      lr:        [1.2e-4, 3.0e-4, 2.95e-4, 2.83e-4, 2.64e-4, 2.4e-4, 2.12e-4, 1.81e-4, 1.5e-4, 1.19e-4, 0.9e-4],
      epochSec:  [21, 18, 18, 18, 18, 19, 18, 18, 18, 18, 18]
    },
    stepLoss,
    labels, support, cm, perClass,
    test: { n: 1200, correct: 1158, acc: 0.965, macroF1: 0.943, ci: 0.010, ece: 0.018,
      routed: 1039, right: 1027, clarified: 161, threshold: 0.62 },
    slices: [
      { name: "assembly", n: 300, correct: 293 },
      { name: "experts", n: 321, correct: 311 },
      { name: "mixed", n: 269, correct: 254 },
      { name: "staff", n: 310, correct: 300 }
    ],
    abstain: { coverage: [1.0, 0.98, 0.95, 0.92, 0.89, 0.866, 0.83, 0.78, 0.70, 0.58],
               accuracy: [0.965, 0.970, 0.976, 0.981, 0.985, 0.988, 0.991, 0.994, 0.996, 0.998] },
    latency: [
      { backend: "PyTorch CUDA", p50: 0.9, p95: 1.4, acc: 96.5 },
      { backend: "PyTorch CPU", p50: 6.8, p95: 9.1, acc: 96.5 },
      { backend: "ONNX FP32", p50: 6.1, p95: 8.2, acc: 96.5 },
      { backend: "ONNX INT8", p50: 5.4, p95: 7.2, acc: 96.3 }
    ],
    runs: [
      { id: 42, name: "MLP, 3 hidden layers", shape: "512, 256, 128", acc: 96.5, f1: 0.943, time: "3m 41s", status: "done", gate: true },
      { id: 41, name: "MLP, 2 hidden layers", shape: "256, 128", acc: 95.6, f1: 0.931, time: "2m 58s", status: "done", gate: true },
      { id: 40, name: "MLP, 4 hidden layers", shape: "1024, 512, 256, 128", acc: 96.3, f1: 0.940, time: "4m 12s", status: "done", gate: true },
      { id: 39, name: "Linear baseline", shape: "TF-IDF", acc: 89.2, f1: 0.861, time: "0m 41s", status: "done", gate: false },
      { id: 38, name: "MiniLM fine-tune", shape: "6 encoder layers", acc: 96.1, f1: 0.938, time: "1m 22s", status: "done", gate: true }
    ],
    mistakes: [
      { text: "Can you go back to what you said about the bus depot?", truth: "follow", pred: "topic", conf: 0.71 },
      { text: "Rowan, what do you make of Noor's report?", truth: "named", pred: "mention", conf: 0.66 },
      { text: "Sorry, which one?", truth: "clarify", pred: "none", conf: 0.58 },
      { text: "And the display, is it still blank?", truth: "follow", pred: "topic", conf: 0.64 },
      { text: "Could someone pull the ticket archive for Friday?", truth: "task", pred: "recipient", conf: 0.61 }
    ],
    // helpers
    fmt: (x) => x.toLocaleString("en-US"),
    pct: (x, d = 1) => (x * 100).toFixed(d) + "%",
    linePath(points, x0, x1, y0, y1, X0, X1, Y0, Y1) {
      const sx = (x) => X0 + ((x - x0) / (x1 - x0)) * (X1 - X0);
      const sy = (y) => Y0 + ((y - y0) / (y1 - y0)) * (Y1 - Y0);
      return points.map(([x, y], i) => (i ? "L" : "M") + sx(x).toFixed(1) + " " + sy(y).toFixed(1)).join(" ");
    }
  };
})();
