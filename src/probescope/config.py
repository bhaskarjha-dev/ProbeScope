"""Configuration loading for ProbeScope models, pricing, and automated gates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
CONTRACTS_DIR = ROOT / "contracts"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"
MANIFESTS_DIR = ROOT / "manifests"
COST_DIR = ROOT / "cost"


class SubjectModelSpec(BaseModel):
    hf_repo: str
    revision: str = "main"
    loader: str = "TransformerBridge"
    numerics_mode: str
    dtype: str
    compatibility_mode: bool = False
    gated: bool = True
    n_layers: int
    d_model: int
    target_layers: list[int]
    hardware_target: str


class ReproModelSpec(BaseModel):
    hf_repo: str
    revision: str = "main"
    numerics_mode: str = "bf16"
    dtype: str = "bfloat16"
    gated: bool = False
    target_layers: list[int]
    hardware_target: str


class SAEDictionarySpec(BaseModel):
    hf_repo: str
    revision: str = "main"
    site: str = "resid_post"
    architecture: str = "jump_relu"
    layers: list[int]
    width: str = "16k"
    l0_tier: str = "medium"
    gated: bool = False


class TranscoderSpec(BaseModel):
    hf_repo: str
    subfolder: str
    revision: str = "main"
    backend: str = "nnsight"
    circuit_tracer_version: str = "0.5.5"
    gated: bool = False


class ModelsConfig(BaseModel):
    schema_version: str = "1.0.0"
    repro_models: dict[str, ReproModelSpec]
    subject_models: dict[str, SubjectModelSpec]
    sae_dictionaries: dict[str, SAEDictionarySpec]
    transcoders: dict[str, TranscoderSpec]
    text_guards: dict[str, dict[str, Any]] = Field(default_factory=dict)


class HardwareRate(BaseModel):
    label: str
    list_rate_usd_per_hour: float = 0.0
    list_rate_inr_per_hour: float = 0.0
    equivalent_reference_usd_per_hour: float = 0.0
    notes: str = ""


class PricesConfig(BaseModel):
    schema_version: str = "1.0.0"
    price_table_date: str
    usd_to_inr: float
    hardware: dict[str, HardwareRate]
    apis: dict[str, dict[str, Any]] = Field(default_factory=dict)


class GatesConfig(BaseModel):
    schema_version: str = "1.0.0"
    hook_parity: dict[str, float]
    matched_negatives: dict[str, Any]
    probes: dict[str, Any]
    guards: dict[str, Any]


def load_models_config(path: Path | None = None) -> ModelsConfig:
    target = path or (CONFIG_DIR / "models.yaml")
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    return ModelsConfig.model_validate(raw)


def load_prices_config(path: Path | None = None) -> PricesConfig:
    target = path or (CONFIG_DIR / "prices.yaml")
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    return PricesConfig.model_validate(raw)


def load_gates_config(path: Path | None = None) -> GatesConfig:
    target = path or (CONFIG_DIR / "gates.yaml")
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    return GatesConfig.model_validate(raw)
