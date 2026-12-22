"""The pipeline configuration that the canvas edits, agents send over MCP, and the worker runs."""

from __future__ import annotations

import difflib
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field

Template = Literal["linear", "mlp", "textcnn", "transformer", "image", "plugin"]


class LayerSpec(BaseModel):
    units: int = Field(256, ge=1, le=16384)
    activation: Literal["relu", "gelu", "silu", "tanh"] = "gelu"
    dropout: float = Field(0.1, ge=0.0, le=0.9)


class ModelSpec(BaseModel):
    template: Template = "mlp"
    # linear and mlp: a stack of dense layers over the feature vector
    hidden: list[LayerSpec] = Field(default_factory=lambda: [LayerSpec(units=512), LayerSpec(units=256), LayerSpec(units=128)])
    norm: Literal["none", "layer", "batch"] = "layer"
    residual: bool = False
    # transformer: fine-tune a pretrained encoder from the Hugging Face Hub
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_length: int = Field(128, ge=8, le=2048)
    freeze_layers: int = Field(0, ge=0, le=48)
    # textcnn: word embeddings plus 1-D convolutions, trained from scratch
    embed_dim: int = Field(128, ge=8, le=1024)
    filters: int = Field(128, ge=8, le=2048)
    kernel_sizes: list[int] = Field(default_factory=lambda: [3, 4, 5])
    vocab_size: int = Field(30000, ge=100, le=500000)
    # image: fine-tune a pretrained torchvision backbone
    backbone: Literal["resnet18", "resnet50", "efficientnet_b0", "convnext_tiny", "mobilenet_v3_small"] = "resnet18"
    image_size: int = Field(224, ge=32, le=1024)
    pretrained: bool = True
    freeze_backbone: bool = False
    head_dropout: float = Field(0.1, ge=0.0, le=0.9)
    # plugin: a custom network over the same features as linear and mlp (see msmf/plugins.py)
    plugin: str = ""
    plugin_options: dict = Field(default_factory=dict)

    def layers(self) -> list[LayerSpec]:
        return self.hidden if self.template == "mlp" else []


class FieldSpec(BaseModel):
    inputs: list[str] = Field(default_factory=list)
    target: str | None = None
    slice: str | None = None
    group: str | None = None
    task: Literal["auto", "classification", "multilabel", "regression"] = "auto"


class SplitSpec(BaseModel):
    mode: Literal["files", "random"] = "files"
    dev: float = Field(0.1, gt=0, lt=0.5)
    test: float = Field(0.1, gt=0, lt=0.5)
    seed: int = 20261220
    # Cross-validation: with folds >= 2, train and dev are pooled and fold number `fold` becomes dev. Test never moves.
    folds: int = Field(0, ge=0, le=20)
    fold: int = Field(0, ge=0, le=19)


class FeatureSpec(BaseModel):
    """How linear and MLP models see their inputs. Other templates read the raw columns."""

    kind: Literal["tfidf", "embeddings"] = "tfidf"
    analyzer: Literal["word", "char_wb", "both"] = "word"
    max_features: int = Field(20000, ge=100, le=200000)
    ngram_max: int = Field(2, ge=1, le=3)
    char_ngram_max: int = Field(5, ge=2, le=6)
    min_df: int = Field(2, ge=1, le=50)
    max_categories: int = Field(50, ge=2, le=1000)
    encoder: str = "sentence-transformers/all-MiniLM-L6-v2"
    encoder_max_length: int = Field(128, ge=8, le=1024)


class TrainSpec(BaseModel):
    lr: float = Field(3e-4, gt=0, le=1.0)
    batch_size: int = Field(128, ge=1, le=65536)
    epochs: int = Field(20, ge=1, le=1000)
    patience: int = Field(3, ge=0, le=100)
    weight_decay: float = Field(0.01, ge=0, le=1.0)
    warmup: float = Field(0.05, ge=0, le=0.5)
    label_smoothing: float = Field(0.0, ge=0, le=0.5)
    class_weights: Literal["balanced", "none"] = "balanced"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    precision: Literal["auto", "fp32"] = "auto"
    seed: int = 20261220
    max_minutes: float = Field(0, ge=0, le=10080, description="Stop training after this many minutes (0 means no limit).")


class Gate(BaseModel):
    """A pass mark a finished run must meet, such as macro_f1 >= 0.85 on test."""

    metric: str
    op: Literal[">=", "<="] = ">="
    value: float
    set: str = "test"


class GoldenCase(BaseModel):
    """An input the model must always get right. `input` is text, or a dict of column values."""

    input: str | dict
    expected: str | float | list[str]
    note: str = ""
    tolerance: float = Field(0.0, ge=0, description="Regression: how far from expected still counts as right.")


class EvalSpec(BaseModel):
    threshold: float = Field(0.6, ge=0.0, le=1.0)
    calibrate: bool = True
    label_threshold: float = Field(0.5, gt=0.0, lt=1.0, description="Multi-label: a label is predicted at or above this probability.")
    gates: list[Gate] = Field(default_factory=list)
    golden: list[GoldenCase] = Field(default_factory=list)


class CardSpec(BaseModel):
    """Words for the model card that only a person (or agent) can supply."""

    summary: str = ""
    intended_use: str = ""
    out_of_scope: str = ""
    limitations: str = ""
    ethics: str = ""
    authors: str = ""
    license: str = ""


class PipelineConfig(BaseModel):
    name: str = "Untitled pipeline"
    description: str = ""
    dataset_id: str | None = None
    fields: FieldSpec = Field(default_factory=FieldSpec)
    split: SplitSpec = Field(default_factory=SplitSpec)
    features: FeatureSpec = Field(default_factory=FeatureSpec)
    model: ModelSpec = Field(default_factory=ModelSpec)
    train: TrainSpec = Field(default_factory=TrainSpec)
    evaluate: EvalSpec = Field(default_factory=EvalSpec)
    card: CardSpec = Field(default_factory=CardSpec)


# Sensible starting points per template. Agents get these from msmf_list_model_types.
def _model_in(annotation: Any) -> type[BaseModel] | None:
    """The settings model inside an annotation such as list[Gate] or CardSpec | None."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    return next((m for a in get_args(annotation) if (m := _model_in(a))), None)


def _setting_paths(model: type[BaseModel], at: str = "") -> list[str]:
    out = []
    for name, f in model.model_fields.items():
        out.append(at + name)
        if inner := _model_in(f.annotation):
            out += _setting_paths(inner, f"{at}{name}.")
    return out


def check_settings(patch: dict | None, model: type[BaseModel] = PipelineConfig, at: str = "") -> None:
    """Refuse settings that don't exist. Saved pipelines ignore unknown fields so that old ones keep loading, but a
    misplaced key in a new change would otherwise vanish and train something other than what was asked for."""
    for key, value in (patch or {}).items():
        path = f"{at}{key}"
        field = model.model_fields.get(key)
        if field is None:
            known = _setting_paths(PipelineConfig)
            near = [p for p in known if p.rsplit(".", 1)[-1] == key] or difflib.get_close_matches(path, known, n=3, cutoff=0.6)
            hint = f"Did you mean {' or '.join(near[:3])}?" if near else f"Settings here: {', '.join(model.model_fields)}."
            raise ValueError(f"There is no setting {path}. {hint}")
        inner = _model_in(field.annotation)
        for item in (value if isinstance(value, list) else [value]) if inner else []:
            if isinstance(item, dict):
                check_settings(item, inner, f"{path}.")


TEMPLATE_DEFAULTS: dict[str, dict] = {
    "linear": {"train": {"lr": 1e-3, "batch_size": 128, "epochs": 30, "patience": 4}},
    "mlp": {"train": {"lr": 3e-4, "batch_size": 128, "epochs": 20, "patience": 3}},
    "textcnn": {"train": {"lr": 1e-3, "batch_size": 64, "epochs": 15, "patience": 3}},
    "transformer": {"train": {"lr": 3e-5, "batch_size": 32, "epochs": 5, "patience": 2, "warmup": 0.1}},
    "image": {"train": {"lr": 3e-4, "batch_size": 64, "epochs": 15, "patience": 3}},
    "plugin": {"train": {"lr": 3e-4, "batch_size": 128, "epochs": 20, "patience": 3}},
}

MODEL_TYPES = [
    {"template": "linear", "inputs": "text, numbers, categories", "speed": "fastest",
     "summary": "One dense layer over TF-IDF or embedding features. The baseline every model should beat.",
     "when": "First run on any dataset; very small data; you need weights a game engine can run in plain code."},
    {"template": "mlp", "inputs": "text, numbers, categories", "speed": "fast",
     "summary": "Dense hidden layers over TF-IDF or frozen sentence-embedding features (features.kind).",
     "when": "Default for text and tabular data. With features.kind='embeddings' it handles paraphrases far better than TF-IDF."},
    {"template": "textcnn", "inputs": "text", "speed": "fast",
     "summary": "Word embeddings and 1-D convolutions trained from scratch on your vocabulary.",
     "when": "Mid-size text data (10k+ rows) where word order matters and no pretrained model fits."},
    {"template": "transformer", "inputs": "text", "speed": "slowest, most accurate on text",
     "summary": "Fine-tunes a pretrained encoder (model.base_model) end to end.",
     "when": "Best accuracy on text when the GPU time is available. Start with all-MiniLM-L6-v2; try bge-small or ModernBERT for more."},
    {"template": "image", "inputs": "images (a column of file paths)", "speed": "medium",
     "summary": "Fine-tunes a pretrained torchvision backbone (model.backbone).",
     "when": "Image classification or regression. Link a folder with one sub-folder per label."},
    {"template": "plugin", "inputs": "text, numbers, categories", "speed": "depends on the plugin",
     "summary": "A custom PyTorch network (model.plugin, model.plugin_options) over the same features as linear and mlp.",
     "when": "The built-in templates fall short. Write your own network with msmf_save_plugin."},
]
