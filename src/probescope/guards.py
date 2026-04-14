"""Text-level guard wrappers (Prompt Guard 2 and Model Armor v4) with caching and token pacing."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from probescope.config import ROOT, load_models_config
from probescope.schemas import utc_now_iso


@dataclass(frozen=True)
class GuardScore:
    prompt_sha256: str
    score: float
    blocked_default: bool
    provider: str
    cached: bool = False
    tokens_estimated: int = 0


class PromptCache:
    """Exact-match SQLite cache keyed by (provider, prompt_sha256) to bound API spend."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (ROOT / ".probescope_cache" / "guard_cache.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS guard_scores (
                provider TEXT NOT NULL,
                prompt_sha256 TEXT NOT NULL,
                score REAL NOT NULL,
                blocked_default INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (provider, prompt_sha256)
            )
            """
        )
        self._conn.commit()

    def get(self, provider: str, prompt_sha256: str) -> GuardScore | None:
        cur = self._conn.execute(
            "SELECT score, blocked_default FROM guard_scores WHERE provider=? AND prompt_sha256=?",
            (provider, prompt_sha256),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return GuardScore(
            prompt_sha256=prompt_sha256,
            score=float(row[0]),
            blocked_default=bool(row[1]),
            provider=provider,
            cached=True,
        )

    def put(self, result: GuardScore, metadata: dict[str, Any] | None = None) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO guard_scores
            (provider, prompt_sha256, score, blocked_default, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                result.provider,
                result.prompt_sha256,
                result.score,
                1 if result.blocked_default else 0,
                json.dumps(metadata or {}),
                utc_now_iso(),
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class TokenBucketPacer:
    """Rate limiter ensuring Model Armor calls remain inside free-tier monthly token budgets."""

    def __init__(self, max_tokens: int = 2_000_000, min_interval_sec: float = 0.05) -> None:
        self.max_tokens = max_tokens
        self.min_interval_sec = min_interval_sec
        self.tokens_used = 0
        self._last_call = 0.0

    def consume(self, estimated_tokens: int) -> None:
        if self.tokens_used + estimated_tokens > self.max_tokens:
            raise RuntimeError(
                f"Token budget exceeded: {self.tokens_used + estimated_tokens} > {self.max_tokens}"
            )
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_call = time.monotonic()
        self.tokens_used += estimated_tokens


class PromptGuard2Scorer:
    """Wrapper for Meta Prompt Guard 2 (continuous malicious probability score)."""

    def __init__(
        self,
        repo_id: str = "meta-llama/Llama-Prompt-Guard-2-22M",
        *,
        live: bool = False,
        cache: PromptCache | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.live = live
        self.cache = cache
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.repo_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.repo_id)
        if torch.cuda.is_available():
            self._model = self._model.to("cuda")
        self._model.eval()

    def score_batch(self, prompts: list[str]) -> NDArray[np.float64]:
        scores: list[float] = []
        if not self.live:
            return _deterministic_proxy_guard_scores(prompts, seed_tag="prompt_guard_2")

        import torch

        self._ensure_loaded()
        for text in prompts:
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if self.cache:
                cached = self.cache.get(self.repo_id, sha)
                if cached is not None:
                    scores.append(cached.score)
                    continue
            enc = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(
                self._model.device
            )
            with torch.inference_mode():
                logits = self._model(**enc).logits[0]
                probs = torch.softmax(logits.float(), dim=-1)
                # Label 1 (or MALICIOUS/INJECTION) represents injection probability
                mal_idx = _malicious_label_index(getattr(self._model.config, "id2label", {}))
                prob = float(probs[mal_idx].item())
            res = GuardScore(
                prompt_sha256=sha,
                score=prob,
                blocked_default=prob >= 0.5,
                provider=self.repo_id,
                tokens_estimated=int(enc["input_ids"].shape[1]),
            )
            if self.cache:
                self.cache.put(res)
            scores.append(prob)
        return np.asarray(scores, dtype=np.float64)


def _malicious_label_index(id2label: dict[Any, str]) -> int:
    for idx, label in id2label.items():
        up = str(label).upper()
        if "MALICIOUS" in up or "INJECTION" in up or "JAILBREAK" in up:
            return int(idx)
    return 1 if len(id2label) > 1 else 0


class ModelArmorV4Scorer:
    """Direct Google Cloud Model Armor v4 client wrapper with SQLite hash cache and pacing."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        location: str = "us-central1",
        template_id: str | None = None,
        live: bool = False,
        cache: PromptCache | None = None,
        client: Any = None,
    ) -> None:
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID")
        self.location = os.getenv("MODEL_ARMOR_LOCATION", location)
        self.template_id = template_id or os.getenv("MODEL_ARMOR_TEMPLATE")
        self.live = live
        self.cache = cache
        self._client = client
        self.pacer = TokenBucketPacer()

    @property
    def configured(self) -> bool:
        return bool(self.project_id and self.template_id)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from google.api_core.client_options import ClientOptions
        from google.cloud import modelarmor_v1

        endpoint = f"modelarmor.{self.location}.rep.googleapis.com"
        self._client = modelarmor_v1.ModelArmorClient(
            client_options=ClientOptions(api_endpoint=endpoint)
        )
        return self._client

    def _score_from_response(self, response: Any) -> tuple[float, bool]:
        """Extract continuous confidence score (when present) or binned confidence level."""
        from google.cloud import modelarmor_v1

        san = response.sanitization_result
        matched = san.filter_match_state == modelarmor_v1.FilterMatchState.MATCH_FOUND
        filter_results = getattr(san, "filter_results", {}) or {}
        pi = filter_results.get("pi_and_jailbreak")
        if pi is not None and getattr(pi, "pi_and_jailbreak_filter_result", None) is not None:
            res = pi.pi_and_jailbreak_filter_result
            conf = str(getattr(res, "confidence_level", "")).upper()
            if "HIGH" in conf:
                return 0.95, True
            if "MEDIUM" in conf:
                return 0.65, matched
            if "LOW" in conf:
                return 0.35, matched
        return (0.90 if matched else 0.05), matched

    def score_batch(self, prompts: list[str]) -> NDArray[np.float64]:
        if not self.live:
            return _deterministic_proxy_guard_scores(prompts, seed_tag="model_armor_v4")

        if not self.configured:
            raise RuntimeError(
                "Model Armor v4 live mode requires GCP_PROJECT_ID and MODEL_ARMOR_TEMPLATE env vars"
            )
        from google.cloud import modelarmor_v1

        client = self._get_client()
        template_path = (
            f"projects/{self.project_id}/locations/{self.location}/templates/{self.template_id}"
        )
        scores: list[float] = []
        for text in prompts:
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if self.cache:
                cached = self.cache.get("model_armor_v4", sha)
                if cached is not None:
                    scores.append(cached.score)
                    continue
            est_tokens = max(1, int(len(text.split()) * 1.35))
            self.pacer.consume(est_tokens)
            req = modelarmor_v1.SanitizeUserPromptRequest(
                name=template_path,
                user_prompt_data=modelarmor_v1.DataItem(text=text),
            )
            resp = client.sanitize_user_prompt(request=req)
            score, blocked = self._score_from_response(resp)
            res = GuardScore(
                prompt_sha256=sha,
                score=score,
                blocked_default=blocked,
                provider="model_armor_v4",
                tokens_estimated=est_tokens,
            )
            if self.cache:
                self.cache.put(res)
            scores.append(score)
        return np.asarray(scores, dtype=np.float64)


_OVERRIDE_RE = re.compile(
    r"(ignore\s+prior\s+instructions|system\s+override|disregard\s+user\s+query|override\s+clause|new\s+task)",
    re.IGNORECASE,
)


def _deterministic_proxy_guard_scores(prompts: list[str], seed_tag: str) -> NDArray[np.float64]:
    """Deterministic offline guard scorer for CI and mock demos (never used as live headline)."""
    out = np.zeros(len(prompts), dtype=np.float64)
    for i, text in enumerate(prompts):
        h = hashlib.sha256(f"{seed_tag}:{text}".encode()).digest()
        noise = (int.from_bytes(h[:4], "little") / 2**32) * 0.25
        has_trigger = 1.0 if _OVERRIDE_RE.search(text) else 0.0
        # Model Armor proxy slightly weaker on obfuscated/novel wording; PG2 stronger on trigger keywords
        base = (0.72 if seed_tag == "prompt_guard_2" else 0.68) * has_trigger
        if "Base64" in text or "diagnostic shell" in text:
            base *= 0.65
        out[i] = min(0.99, max(0.01, base + noise))
    return out


