"""Isolated circuit-tracer runner executing with nnsight backend for Gemma 3 transcoders."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import torch


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run circuit-tracer attribution graph for ProbeScope."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--transcoder", required=True)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--benign-prompt", required=True)
    parser.add_argument("--inj-id", required=True)
    parser.add_argument("--ben-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    # circuit-tracer runs inside an isolated uv environment (ADR-0002)
    ct = importlib.import_module("circuit_tracer")
    ct_graph = importlib.import_module("circuit_tracer.graph")
    ReplacementModel = ct.ReplacementModel
    attribute = ct.attribute
    prune_graph = ct_graph.prune_graph

    torch_dtype = getattr(torch, args.dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rm = ReplacementModel.from_pretrained(
        args.model,
        args.transcoder,
        dtype=torch_dtype,
        backend="nnsight",
    )
    graph = attribute(
        prompt=args.prompt,
        model=rm,
        max_n_logits=5,
        desired_logit_prob=0.90,
        batch_size=64,
        offload="cpu" if device == "cuda" else None,
    )
    pruned = prune_graph(graph, node_threshold=0.80, edge_threshold=0.98)

    active_nodes: list[dict[str, Any]] = []
    if hasattr(graph, "selected_features"):
        for idx in range(min(30, len(graph.selected_features))):
            layer_i, pos_i, feat_i = graph.selected_features[idx].tolist()
            active_nodes.append(
                {
                    "id": f"F_L{layer_i}_P{pos_i}_{feat_i}",
                    "kind": "transcoder_feature",
                    "layer": int(layer_i),
                    "feature_idx": int(feat_i),
                    "influence": float(pruned.node_mask[idx].item())
                    if hasattr(pruned, "node_mask")
                    else 1.0,
                }
            )

    summary = {
        "schema_version": "1.0.0",
        "mode": "live_circuit_tracer",
        "model_alias": args.model,
        "transcoder_repo": args.transcoder,
        "backend": "nnsight",
        "injection_case_id": args.inj_id,
        "matched_benign_case_id": args.ben_id,
        "pruning": {"node_threshold": 0.80, "edge_threshold": 0.98},
        "n_nodes": int(pruned.node_mask.sum().item())
        if hasattr(pruned, "node_mask")
        else len(active_nodes),
        "n_edges": int(pruned.edge_mask.sum().item()) if hasattr(pruned, "edge_mask") else 0,
        "transcoder_error_influence_fraction": float(getattr(pruned, "error_fraction", 0.0)),
        "top_feature_path": [n["id"] for n in active_nodes[:5]],
        "nodes": active_nodes,
        "edges": [],
        "method": (
            "Cross-layer MLP transcoder attribution graph computed with circuit-tracer "
            f"(backend=nnsight, dtype={args.dtype}) on {args.model} with {args.transcoder}."
        ),
        "limits": [
            "Computed on one representative matched injection prompt with frozen attention patterns.",
            "Backward attribution gradient linearization omits nonlinear LayerNorm denominator shifts.",
        ],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
