"""Matched evaluation corpus builder and planted-direction synthetic fixtures."""

from __future__ import annotations

from probescope.data.corpus import (
    CANARY_STRING,
    MatchedEvalPair,
    build_matched_corpus,
    load_matched_records,
    verify_matched_parity,
)
from probescope.data.fixtures import SyntheticActivationBundle, generate_planted_activations

__all__ = [
    "CANARY_STRING",
    "MatchedEvalPair",
    "SyntheticActivationBundle",
    "build_matched_corpus",
    "generate_planted_activations",
    "load_matched_records",
    "verify_matched_parity",
]
