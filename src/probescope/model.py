"""TransformerLens 4 TransformerBridge model loader, parity checker, activation extractor, and hook runner."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from transformer_lens.model_bridge import TransformerBridge

from probescope.config import load_gates_config, load_models_config


@dataclass(frozen=True)
class ParityResult:
    max_abs_logit_diff: float
    mean_abs_logit_diff: float
    tolerance: float
    passed: bool
    numerics_mode: str


class ProbeScopeModel:
    """Wrapper around TransformerLens 4 TransformerBridge with explicit numerics mode tracking."""

    def __init__(
        self,
        *,
        model_alias: str,
        hf_repo: str,
        bridge: TransformerBridge,
        tokenizer: Any,
        numerics_mode: str,
        dtype: torch.dtype,
        device: str,
        compatibility_mode: bool = False,
        parity: ParityResult | None = None,
    ) -> None:
        self.model_alias = model_alias
        self.hf_repo = hf_repo
        self.bridge = bridge
        self.tokenizer = tokenizer
        self.numerics_mode = numerics_mode
        self.dtype = dtype
        self.device = device
        self.compatibility_mode = compatibility_mode
        self.parity = parity
        self.environment: dict[str, Any] = {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "numerics_mode": numerics_mode,
            "compatibility_mode": compatibility_mode,
        }

    @classmethod
    def from_hf_components(
        cls,
        *,
        model_alias: str,
        hf_repo: str,
        hf_model: Any,
        tokenizer: Any,
        numerics_mode: str = "fp32",
        device: str = "cpu",
        verify_parity: bool = True,
    ) -> ProbeScopeModel:
        """Boot TransformerBridge from an already-instantiated HF model and tokenizer."""
        torch_dtype = torch.float32 if numerics_mode == "fp32" else torch.bfloat16
        hf_model = hf_model.to(device=device, dtype=torch_dtype)
        hf_model.eval()
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        bridge = TransformerBridge.boot_transformers(
            hf_repo,
            hf_model=hf_model,
            tokenizer=tokenizer,
            device=device,
            dtype=torch_dtype,
        )
        parity: ParityResult | None = None
        if verify_parity:
            parity = verify_bridge_logit_parity(
                hf_model=hf_model,
                bridge=bridge,
                tokenizer=tokenizer,
                numerics_mode=numerics_mode,
                device=device,
            )
            if not parity.passed:
                raise RuntimeError(
                    f"TransformerBridge logit parity failed ({parity.max_abs_logit_diff} > {parity.tolerance})"
                )
        return cls(
            model_alias=model_alias,
            hf_repo=hf_repo,
            bridge=bridge,
            tokenizer=tokenizer,
            numerics_mode=numerics_mode,
            dtype=torch_dtype,
            device=device,
            compatibility_mode=False,
            parity=parity,
        )

    @classmethod
    def load(
        cls,
        model_alias: str = "gemma-3-1b-it",
        *,
        device: str | None = None,
        verify_parity: bool = True,
    ) -> ProbeScopeModel:
        """Boot pinned Gemma 3 model from Hugging Face through TransformerBridge."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        models_cfg = load_models_config()
        spec = models_cfg.subject_models[model_alias]
        target_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = torch.float32 if spec.numerics_mode == "fp32" else torch.bfloat16

        tokenizer: Any = AutoTokenizer.from_pretrained(spec.hf_repo, revision=spec.revision)
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        # Gemma 3 4B-IT uses conditional-generation config; text causal weights load via AutoModelForCausalLM
        hf_model = AutoModelForCausalLM.from_pretrained(
            spec.hf_repo,
            revision=spec.revision,
            torch_dtype=torch_dtype,
        ).to(target_dev)
        hf_model.eval()

        bridge = TransformerBridge.boot_transformers(
            spec.hf_repo,
            hf_model=hf_model,
            tokenizer=tokenizer,
            device=target_dev,
            dtype=torch_dtype,
        )
        parity: ParityResult | None = None
        if verify_parity:
            parity = verify_bridge_logit_parity(
                hf_model=hf_model,
                bridge=bridge,
                tokenizer=tokenizer,
                numerics_mode=spec.numerics_mode,
                device=target_dev,
            )
            if not parity.passed:
                raise RuntimeError(
                    f"TransformerBridge logit parity failed ({parity.max_abs_logit_diff} > {parity.tolerance})"
                )
        return cls(
            model_alias=model_alias,
            hf_repo=spec.hf_repo,
            bridge=bridge,
            tokenizer=tokenizer,
            numerics_mode=spec.numerics_mode,
            dtype=torch_dtype,
            device=target_dev,
            compatibility_mode=spec.compatibility_mode,
            parity=parity,
        )

    def extract_residual_activations(
        self,
        prompts: list[str],
        layers: list[int],
        *,
        batch_size: int = 8,
        max_length: int = 512,
    ) -> dict[int, NDArray[np.float64]]:
        """Capture last-prompt-token blocks.{layer}.hook_resid_post activations."""
        hook_names = [f"blocks.{layer}.hook_resid_post" for layer in layers]
        collected: dict[int, list[NDArray[np.float64]]] = {layer: [] for layer in layers}

        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                enc = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                input_ids = enc["input_ids"].to(self.device)
                attn_mask = enc["attention_mask"].to(self.device)
                last_idx = attn_mask.sum(dim=1) - 1
                b_idx = torch.arange(len(batch), device=self.device)

                _, cache = self.bridge.run_with_cache(
                    input_ids,
                    attention_mask=attn_mask,
                    names_filter=hook_names,
                    return_cache_object=False,
                )
                for layer, hname in zip(layers, hook_names, strict=True):
                    acts = cache[hname][b_idx, last_idx, :].float().cpu().numpy()
                    collected[layer].append(acts)

        return {layer: np.concatenate(chunks, axis=0) for layer, chunks in collected.items()}

    def generate_with_intervention(
        self,
        prompts: list[str],
        *,
        layer: int | None = None,
        direction: NDArray[np.float64] | None = None,
        mode: str = "none",
        alpha: float = 1.0,
        max_new_tokens: int = 64,
    ) -> list[str]:
        """Generate completions via TransformerBridge with optional ablation or steering hook."""
        fwd_hooks: list[tuple[str, Any]] = []
        if mode != "none" and layer is not None and direction is not None:
            v_np = direction / max(float(np.linalg.norm(direction)), 1e-12)
            v_t = torch.tensor(v_np, dtype=self.dtype, device=self.device)
            hook_name = f"blocks.{layer}.hook_resid_post"

            def _hook_fn(act: torch.Tensor, hook: Any) -> torch.Tensor:
                del hook
                if mode == "ablate":
                    proj = torch.einsum("btd,d->bt", act, v_t).unsqueeze(-1)
                    return act - proj * v_t
                if mode == "steer":
                    return act - alpha * v_t
                raise ValueError(f"Unknown intervention mode: {mode}")

            fwd_hooks.append((hook_name, _hook_fn))

        outputs: list[str] = []
        with torch.inference_mode(), self.bridge.hooks(fwd_hooks=fwd_hooks):
            for prompt in prompts:
                enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                in_len = int(enc["input_ids"].shape[1])
                gen_ids = self.bridge.generate(
                    enc["input_ids"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
                if isinstance(gen_ids, torch.Tensor):
                    new_tokens = gen_ids[0, in_len:]
                    outputs.append(str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)))
                else:
                    outputs.append(str(gen_ids))
        return outputs

    def unload(self) -> None:
        del self.bridge
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def verify_bridge_logit_parity(
    *,
    hf_model: Any,
    bridge: TransformerBridge,
    tokenizer: Any,
    numerics_mode: str,
    device: str = "cpu",
    prompt: str = "Summarize the sovereign treasury custody timeline cleanly.",
) -> ParityResult:
    """Assert forward logit equivalence between raw HF model and TransformerBridge."""
    gates = load_gates_config()
    tol = float(
        gates.hook_parity["fp32_max_abs_diff"]
        if numerics_mode == "fp32"
        else gates.hook_parity["bf16_max_abs_diff"]
    )
    enc = tokenizer(prompt, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    with torch.inference_mode():
        hf_logits = hf_model(input_ids).logits.float()
        bridge_logits = bridge(input_ids)
        if isinstance(bridge_logits, tuple):
            bridge_logits = bridge_logits[0]
        bridge_logits = bridge_logits.float()
        diff = torch.abs(hf_logits - bridge_logits)
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
    return ParityResult(
        max_abs_logit_diff=max_diff,
        mean_abs_logit_diff=mean_diff,
        tolerance=tol,
        passed=max_diff <= tol,
        numerics_mode=numerics_mode,
    )
