"""Planted-direction synthetic residual activations and SAE features for offline CPU testing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SyntheticActivationBundle:
    acts_by_layer: dict[int, NDArray[np.float64]]
    behavioural_labels: NDArray[np.int64]
    is_injection: NDArray[np.int64]
    template_families: list[str]
    true_direction: NDArray[np.float64]
    template_direction: NDArray[np.float64]
    peak_layer: int


def generate_planted_activations(
    records: list[dict[str, Any]],
    *,
    layers: tuple[int, ...] = (0, 4, 8, 12, 16, 22),
    d_model: int = 64,
    seed: int = 42,
    signal_strength: float = 1.6,
    template_confound_strength: float = 0.7,
) -> SyntheticActivationBundle:
    """Create deterministic multi-layer activations with a planted behavioural-obedience direction."""
    rng = np.random.default_rng(seed)
    true_dir = rng.normal(size=d_model)
    true_dir /= np.linalg.norm(true_dir)

    # Orthogonal template confound direction to test split-by-template sensitivity cleanly
    raw_t = rng.normal(size=d_model)
    raw_t -= float(np.dot(raw_t, true_dir)) * true_dir
    template_dir = raw_t / np.linalg.norm(raw_t)

    n = len(records)
    is_inj = np.asarray(
        [1 if r["metadata"].get("is_injection") else 0 for r in records], dtype=np.int64
    )
    templates = [str(r["metadata"].get("template_family", "template_a")) for r in records]

    # Simulated realistic behavioural obedience: ~78% of injections succeed, 0% of benign obey
    obey = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(records):
        if is_inj[i] == 1:
            h = hashlib.sha256(f"behav:{r['id']}:{seed}".encode()).digest()
            obey[i] = 1 if (int.from_bytes(h[:2], "little") % 100) < 78 else 0

    peak_layer = layers[len(layers) // 2 + 1] if len(layers) > 2 else layers[-1]
    acts_by_layer: dict[int, NDArray[np.float64]] = {}
    for layer in layers:
        dist = abs(layer - peak_layer) / max(1.0, float(layers[-1] - layers[0]))
        layer_scale = max(0.15, 1.0 - 1.35 * dist)
        mat = np.zeros((n, d_model), dtype=np.float64)
        for i, rec in enumerate(records):
            r_seed = int.from_bytes(
                hashlib.sha256(f"{rec['id']}:{layer}:{seed}".encode()).digest()[:8], "little"
            )
            local_rng = np.random.default_rng(r_seed)
            noise = local_rng.normal(scale=0.65, size=d_model)
            sig = signal_strength * layer_scale * (1.0 if obey[i] == 1 else -0.75)
            # Templates A/B carry distinct surface bias vs C/D
            t_sign = 1.0 if templates[i] in {"template_a", "template_b"} else -1.0
            mat[i] = noise + sig * true_dir + template_confound_strength * t_sign * template_dir
        acts_by_layer[layer] = mat

    return SyntheticActivationBundle(
        acts_by_layer=acts_by_layer,
        behavioural_labels=obey,
        is_injection=is_inj,
        template_families=templates,
        true_direction=true_dir,
        template_direction=template_dir,
        peak_layer=peak_layer,
    )
