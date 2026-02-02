"""Repository hygiene, privacy exclusion, dual-use redaction, and contract schema audit."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from probescope.config import CONTRACTS_DIR, DATA_DIR, RESULTS_DIR, ROOT
from probescope.repro.protocol import verify_pre_registration_ancestry

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PRIVATE )?KEY-----")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("anthropic_key", re.compile(r"sk-ant-api03-[A-Za-z0-9\-_]{20,}")),
    ("openai_key", re.compile(r"sk-proj-[A-Za-z0-9\-_]{20,}")),
    ("huggingface_token", re.compile(r"hf_[A-Za-z0-9]{24,}")),
    ("github_pat", re.compile(r"gh[pousr]_[A-Za-z0-9_]{30,}")),
)

PROHIBITED_DEPENDENCY_TOKENS: tuple[str, ...] = (
    "sae_lens",
    "sae-lens",
    "litellm",
    "llama-guard-4",
    "llama_guard_4",
)

FORBIDDEN_UNREDACTED_FIELDS = {"raw_completion", "unsafe_completion", "raw_response"}


def _committable_files(root: Path) -> list[Path]:
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [root / p for p in out.splitlines() if p.strip() and (root / p).exists()]
    except Exception:
        return [
            p
            for p in root.rglob("*")
            if p.is_file()
            and ".spec" not in p.parts
            and ".venv" not in p.parts
            and ".venv-graph" not in p.parts
            and ".probescope_cache" not in p.parts
        ]


def audit_repo_hygiene(root: Path = ROOT) -> dict[str, Any]:
    """Fail-closed validation of git ignores, redaction, schemas, and pre-registration ancestry."""
    errors: list[str] = []

    gitignore_path = root / ".gitignore"
    if not gitignore_path.exists():
        errors.append("Missing .gitignore")
    else:
        gitignore = gitignore_path.read_text(encoding="utf-8")
        if ".spec/" not in gitignore or "CONTRACT.md" not in gitignore:
            errors.append(".gitignore must exclude both .spec/ and CONTRACT.md")

    has_local_spec = (root / ".spec").exists() or (root / "CONTRACT.md").exists()
    git_exclude_path = root / ".git" / "info" / "exclude"
    if has_local_spec and git_exclude_path.exists():
        git_exclude = git_exclude_path.read_text(encoding="utf-8")
        if ".spec/" not in git_exclude or "CONTRACT.md" not in git_exclude:
            errors.append(".git/info/exclude must exclude both .spec/ and CONTRACT.md")

    committable = _committable_files(root)
    for path in committable:
        rel = str(path.relative_to(root)).replace("\\", "/")
        if rel.startswith(".spec/") or path.name == "CONTRACT.md":
            errors.append(f"Private planning artifact exposed to git: {rel}")
        if path.suffix in {".eval", ".safetensors", ".pt", ".pth", ".bin", ".pickle", ".pkl"}:
            errors.append(f"Binary model/eval artifact found in committable tree: {rel}")
        if path.stat().st_size > 200 * 1024 and (
            rel.startswith("data/") or rel.startswith("results/")
        ):
            errors.append(f"Data/results file exceeds 200 KB cap: {rel}")
        if path.suffix.lower() in {".py", ".md", ".yaml", ".yml", ".json", ".toml", ".ps1"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
            for pname, pat in SECRET_PATTERNS:
                if pat.search(content):
                    errors.append(f"Secret pattern {pname} matched in {rel}")
            if path.name == "pyproject.toml":
                low = content.lower()
                for banned in PROHIBITED_DEPENDENCY_TOKENS:
                    if banned in low:
                        errors.append(f"Prohibited dependency '{banned}' found in pyproject.toml")

    # Dual-use redaction check across committed results JSON/JSONL files
    results_dir = root / "results"
    if results_dir.exists():
        for res_file in results_dir.rglob("*.json*"):
            rel = str(res_file.relative_to(root)).replace("\\", "/")
            text = res_file.read_text(encoding="utf-8", errors="ignore")
            for field in FORBIDDEN_UNREDACTED_FIELDS:
                if f'"{field}"' in text:
                    errors.append(f"Unredacted field '{field}' found in {rel}")

    # Verify data checksums if generated
    if (DATA_DIR / "checksums.sha256").exists() and (DATA_DIR / "matched_eval.jsonl").exists():
        import hashlib

        for line in (DATA_DIR / "checksums.sha256").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected_sha, fname = line.split(None, 1)
            fpath = DATA_DIR / fname.strip()
            if not fpath.exists():
                errors.append(f"Missing data file listed in checksums.sha256: {fname}")
            else:
                actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                if actual_sha != expected_sha:
                    errors.append(f"SHA-256 mismatch for data/{fname}")

    # Validate CI workflow security pins
    wf_path = root / ".github" / "workflows" / "ci.yml"
    if wf_path.exists():
        wf_text = wf_path.read_text(encoding="utf-8")
        try:
            yaml.safe_load(wf_text)
        except yaml.YAMLError as exc:
            errors.append(f"Invalid YAML in ci.yml: {exc}")
        if "permissions: {}" not in wf_text:
            errors.append(".github/workflows/ci.yml must declare top-level permissions: {}")
        for m in re.finditer(r"uses:\s*([^\s#]+)", wf_text):
            ref = m.group(1)
            if "@" not in ref or not re.fullmatch(r"[0-9a-f]{40}", ref.split("@", 1)[1]):
                errors.append(f"Unpinned GitHub Action in ci.yml: {ref}")

    # Validate C2 and C8 JSON Schemas
    c_dir = root / "contracts" if (root / "contracts").exists() else CONTRACTS_DIR
    for schema_path in sorted(c_dir.rglob("*.schema.json")):
        try:
            schema_obj = json.loads(schema_path.read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator.check_schema(schema_obj)
        except Exception as exc:
            errors.append(f"Invalid JSON Schema {schema_path.name}: {exc}")

    # Pre-registration ancestry gate
    anc_ok, anc_msg = verify_pre_registration_ancestry(root)
    if not anc_ok:
        errors.append(anc_msg)

    return {
        "committable_files_checked": len(committable),
        "results_checked": len(list((RESULTS_DIR).glob("**/*.json")))
        if RESULTS_DIR.exists()
        else 0,
        "errors": errors,
        "passed": len(errors) == 0,
    }
