"""The pipeline configuration that the canvas edits and the worker runs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LayerSpec(BaseModel):
    units: int = Field(256, ge=1, le=16384)
    activation: Literal["relu", "gelu", "silu", "tanh"] = "gelu"
    dropout: float = Field(0.1, ge=0.0, le=0.9)


class ModelSpec(BaseModel):
    template: Literal["linear", "mlp"] = "mlp"
    hidden: list[LayerSpec] = Field(default_factory=lambda: [LayerSpec(units=512), LayerSpec(units=256), LayerSpec(units=128)])
    norm: Literal["none", "layer", "batch"] = "layer"
    residual: bool = False

    def layers(self) -> list[LayerSpec]:
        return [] if self.template == "linear" else self.hidden


class FieldSpec(BaseModel):
    inputs: list[str] = Field(default_factory=list)
    target: str | None = None
    slice: str | None = None
    group: str | None = None
    task: Literal["auto", "classification", "regression"] = "auto"


class SplitSpec(BaseModel):
    mode: Literal["files", "random"] = "files"
    dev: float = Field(0.1, gt=0, lt=0.5)
    test: float = Field(0.1, gt=0, lt=0.5)
    seed: int = 20261220


class FeatureSpec(BaseModel):
    max_features: int = Field(20000, ge=100, le=200000)
    ngram_max: int = Field(2, ge=1, le=3)
    min_df: int = Field(2, ge=1, le=50)
    max_categories: int = Field(50, ge=2, le=1000)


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


class EvalSpec(BaseModel):
    threshold: float = Field(0.6, ge=0.0, le=1.0)


class PipelineConfig(BaseModel):
    name: str = "Untitled pipeline"
    dataset_id: str | None = None
    fields: FieldSpec = Field(default_factory=FieldSpec)
    split: SplitSpec = Field(default_factory=SplitSpec)
    features: FeatureSpec = Field(default_factory=FeatureSpec)
    model: ModelSpec = Field(default_factory=ModelSpec)
    train: TrainSpec = Field(default_factory=TrainSpec)
    evaluate: EvalSpec = Field(default_factory=EvalSpec)
