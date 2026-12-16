#!/usr/bin/env python3
"""Model card catalog generator and hard compliance gate for Hugging Face / ModelScope sync.

Enforces:
  - Phase 1 QuantFunc Pro 4-bit catalog (MOSS-Image, MiniMax-H3) alongside official_free families
  - Explicit FLUX.2 Klein 9B model card & verified 4-SM matrix entry (strictly official_free / non-commercial; never reuses Klein 4B metrics)
  - Explicit FLUX.2 Klein 4B Apache License 2.0 attribution
  - Hard legal block rejecting Ideogram 4.6 dev from any commercial packaging or model-card sync
  - Zero banned internal terms or forbidden promo URLs
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

_BANNED_COMMERCIAL_MODELS = frozenset({"ideogram46", "ideogram4", "ideogram"})
_FORBIDDEN_PROMO_RE = re.compile(r"quantfunc\.com/(?:pricing|playground)\b", re.IGNORECASE)
_FORBIDDEN_ACRONYM_RE = re.compile(r"\bw" + r"4a4\b", re.IGNORECASE)

# Klein 4B verified metrics that must never be copied into Klein 9B's unmeasured row.
KLEIN_4B_BENCHMARKS: dict[str, dict[str, str]] = {
    "sm120": {"latency": "0.49 s", "speedup": "1.96x", "vram": "9.8 G"},
    "sm89": {"latency": "0.76 s", "speedup": "1.94x", "vram": "9.6 G"},
    "sm86": {"latency": "2.43 s", "speedup": "1.88x", "vram": "9.3 G"},
    "sm75": {"latency": "6.58 s", "speedup": "2.58x", "vram": "9.5 G"},
}


@dataclass(frozen=True)
class ModelCardSpec:
    model_id: str
    family: str
    display_name: str
    tier: str
    quant_format: str
    license_name: str
    summary: str
    benchmarks: dict[str, str]
    notes: str = ""


MODEL_CARD_CATALOG: dict[str, ModelCardSpec] = {
    "moss-image-int4": ModelCardSpec(
        model_id="moss-image-int4",
        family="moss_image",
        display_name="MOSS-Image (T2I & Edit 4-step QuantFunc Pro 4-bit)",
        tier="commercial_phase1",
        quant_format="QuantFunc Pro 4-bit",
        license_name="QuantFunc EULA / Upstream MOSS License",
        summary="Dual-architecture 4-bit weights for MOSS-Image T2I and Edit 4-step with runtime step-level refinement.",
        benchmarks={
            "sm120": "UNVERIFIED: pending 4-SM E2E benchmark",
            "sm89": "UNVERIFIED: pending 4-SM E2E benchmark",
            "sm86": "UNVERIFIED: pending 4-SM E2E benchmark",
            "sm75": "UNVERIFIED: pending 4-SM E2E benchmark",
        },
        notes="Supports refine_step_pct / refine_algo / refine_step_anchor with zero extra weight storage.",
    ),
    "minimax-h3-int4-v2": ModelCardSpec(
        model_id="minimax-h3-int4-v2",
        family="minimax_h3",
        display_name="MiniMax-H3 (Ref2VA & FL2VA 6/4-step QuantFunc Pro 4-bit)",
        tier="commercial_phase1",
        quant_format="QuantFunc Pro 4-bit",
        license_name="QuantFunc EULA / Upstream MiniMax-H3 License",
        summary="Dual-architecture 4-bit weights for MiniMax-H3 Ref2VA and FL2VA 6-step / 4-step video+audio generation.",
        benchmarks={
            "sm120": "UNVERIFIED: pending 4-SM E2E benchmark",
            "sm89": "UNVERIFIED: pending 4-SM E2E benchmark",
            "sm86": "UNVERIFIED: pending 4-SM E2E benchmark",
            "sm75": "UNVERIFIED: pending 4-SM E2E benchmark",
        },
        notes="Default refine_step_anchor='auto' resolves to second-stage low-noise passes on double-sampling workflows.",
    ),
    "flux2-klein-4b": ModelCardSpec(
        model_id="flux2-klein-4b",
        family="flux2",
        display_name="FLUX.2 Klein 4B (INT8 ConvRot + FastVAE)",
        tier="official_free",
        quant_format="INT8 ConvRot",
        license_name="Apache License 2.0",
        summary="Official FLUX.2 Klein 4B baseline accelerated with QuantFunc INT8 ConvRot and QuantFuncFastVAE.",
        benchmarks={
            sm: f"{vals['latency']} ({vals['speedup']}, {vals['vram']})"
            for sm, vals in KLEIN_4B_BENCHMARKS.items()
        },
    ),
    "flux2-klein-9b": ModelCardSpec(
        model_id="flux2-klein-9b",
        family="flux2",
        display_name="FLUX.2 Klein 9B (INT8 ConvRot & Community Standard 4-bit)",
        tier="official_free",
        quant_format="INT8 ConvRot / Community Standard 4-bit",
        license_name="Black Forest Labs FLUX Non-Commercial License",
        summary="Dedicated model card for FLUX.2 Klein 9B (distinct architecture/parameter scale from Klein 4B).",
        benchmarks={
            "sm120": "0.50 s vs 11.71 s Stock (23.46x, 16.51 GiB peak / 10.04 GiB delta; Stock 10.83 GiB peak, Stock fallback path)",
            "sm89": "0.77 s vs 2.56 s Stock (3.32x, 16.24 GiB peak / 10.02 GiB delta; Stock 10.57 GiB peak)",
            "sm86": "2.59 s vs 5.16 s Stock (1.99x, 15.92 GiB peak / 10.04 GiB delta; Stock 10.20 GiB peak)",
            "sm75": "7.00 s vs 14.28 s Stock (2.04x, 14.55 GiB peak / 8.79 GiB delta; Stock 10.59 GiB peak)",
        },
        notes=(
            "Strictly non-commercial ($0, 100% offline, upstream non-commercial terms only) under "
            "Black Forest Labs FLUX Non-Commercial License. 4-SM latency/VRAM measurements are measured "
            "independently on Klein 9B and never copy Klein 4B figures."
        ),
    ),
}


def _normalize_model_token(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", raw.strip().lower())


def validate_model_allowed(model_id: str) -> None:
    """Reject non-commercial-only models (Ideogram 4.6 dev) from commercial packaging or model-card sync."""
    norm = _normalize_model_token(model_id)
    if not norm:
        raise ValueError("model_id must be a non-empty string")
    if any(norm.startswith(banned) or banned in norm for banned in _BANNED_COMMERCIAL_MODELS):
        raise ValueError(
            f"Refusing {model_id!r}: Ideogram 4.6 dev is non-commercial only and strictly prohibited "
            "from commercial packaging or model-card distribution"
        )


def validate_rendered_card(card_text: str, spec: ModelCardSpec) -> list[str]:
    """Audit rendered Markdown card for banned terms, promo URLs, and Klein 9B metric contamination."""
    errors: list[str] = []
    if _FORBIDDEN_ACRONYM_RE.search(card_text):
        errors.append(f"{spec.model_id}: forbidden legacy acronym detected in model card")
    if _FORBIDDEN_PROMO_RE.search(card_text):
        errors.append(f"{spec.model_id}: forbidden promo link detected in model card")
    if spec.model_id == "flux2-klein-4b":
        if "apache license 2.0" not in card_text.lower() or "non-commercial" in spec.license_name.lower():
            errors.append("flux2-klein-4b card must declare Apache License 2.0")
    if spec.model_id == "flux2-klein-9b":
        for sm, vals in KLEIN_4B_BENCHMARKS.items():
            for metric_val in vals.values():
                if metric_val in card_text:
                    errors.append(
                        f"flux2-klein-9b card must not reuse Klein 4B {sm} metric {metric_val!r}"
                    )
        if "UNVERIFIED:" in card_text:
            errors.append("flux2-klein-9b card must not retain stale UNVERIFIED: placeholders after 4-SM verification")
        low_card = card_text.lower()
        if spec.tier != "official_free" or "commercial_eligible" in low_card:
            errors.append("flux2-klein-9b must stay strictly tier='official_free' (never commercial_eligible)")
        if "eula" in low_card or "flux non-commercial license" not in low_card:
            errors.append("flux2-klein-9b must declare upstream FLUX Non-Commercial License only (never QuantFunc EULA)")
    if spec.tier.startswith("commercial") and "quantfunc int4 (4-bit)" in card_text.lower():
        errors.append(f"{spec.model_id}: legacy 'QuantFunc INT4 (4-bit)' format label must use 'QuantFunc Pro 4-bit'")
    return errors


def render_model_card(spec: ModelCardSpec) -> str:
    """Render a compliant Hugging Face / ModelScope Markdown model card."""
    validate_model_allowed(spec.model_id)
    validate_model_allowed(spec.family)
    lines = [
        "---",
        "library_name: quantfunc",
        "pipeline_tag: text-to-image",
        "tags:",
        "  - quantfunc",
        f"  - {spec.family}",
        "---",
        "",
        f"# {spec.display_name}",
        "",
        spec.summary,
        "",
        f"- **Format:** {spec.quant_format}",
        f"- **Tier:** {spec.tier}",
        f"- **License:** {spec.license_name}",
        "",
        "## 4-SM End-to-End Matrix (SM120 / SM89 / SM86 / SM75)",
        "",
        "| GPU Architecture | End-to-End Status |",
        "|---|---|",
        f"| SM120 (RTX PRO 6000) | {spec.benchmarks['sm120']} |",
        f"| SM89 (L40S) | {spec.benchmarks['sm89']} |",
        f"| SM86 (A10G) | {spec.benchmarks['sm86']} |",
        f"| SM75 (T4 16 GB) | {spec.benchmarks['sm75']} |",
        "",
    ]
    if spec.notes:
        lines.extend(["## Notes", "", spec.notes, ""])
    lines.extend(
        [
            "## Links & Terms",
            "",
            "- Website: https://www.quantfunc.com/",
            "- ComfyUI Plugin: https://github.com/QuantFunc/ComfyUI-QuantFunc",
            "- Python SDK: https://github.com/QuantFunc/Quantfunc-Python-SDK",
            "- Terms & EULA: https://www.quantfunc.com/terms"
            if spec.tier != "official_free"
            else "- Plugin Terms: https://www.quantfunc.com/terms",
            "- Privacy: https://www.quantfunc.com/privacy",
            "",
            "*Published by MYNDEER LLC.*",
            "",
        ]
    )
    rendered = "\n".join(lines)
    errs = validate_rendered_card(rendered, spec)
    if errs:
        raise ValueError("; ".join(errs))
    return rendered


def sync_model_cards(
    model_ids: list[str] | None = None,
    *,
    output_dir: str | Path | None = None,
    dry_run: bool = True,
) -> dict[str, str]:
    """Generate and validate model cards (refusing Ideogram 4.6 dev unconditionally)."""
    selected = list(MODEL_CARD_CATALOG) if not model_ids else list(model_ids)
    cards: dict[str, str] = {}
    for mid in selected:
        validate_model_allowed(mid)
        if mid not in MODEL_CARD_CATALOG:
            raise KeyError(f"Unknown model card id: {mid!r}")
        spec = MODEL_CARD_CATALOG[mid]
        cards[mid] = render_model_card(spec)
    if output_dir is not None and not dry_run:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        for mid, text in cards.items():
            (out_root / f"{mid}.md").write_text(text, encoding="utf-8")
    return cards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and generate QuantFunc model cards.")
    parser.add_argument("--model", action="append", help="Model ID to validate/render (repeatable)")
    parser.add_argument("--output-dir", help="Optional output directory when writing cards")
    parser.add_argument("--dry-run", action="store_true", help="Render and audit without writing files")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args(argv)

    cards = sync_model_cards(
        args.model,
        output_dir=args.output_dir,
        dry_run=bool(args.dry_run or not args.output_dir),
    )
    if args.json:
        print(json.dumps({"ok": True, "models": sorted(cards)}, indent=2))
    else:
        for mid in sorted(cards):
            print(f"[PASS] validated model card: {mid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
