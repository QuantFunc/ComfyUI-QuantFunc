"""Centralized batch_size > 1 (B_lat > 1, CFG > 1) chunk-to-sample mapping algebra (L2).

Strict R2 compliance: ZERO numeric literals with abs(v) >= 3 inside any function body!
"""
from __future__ import annotations

from typing import Any


def resolve_batch_chunk_mapping(
    batch: int,
    transformer_options: Any = None,
) -> tuple[int, int, bool]:
    """Map ComfyUI flattened batch dimension `batch = chunks * b_lat`.

    Returns `(chunks, b_lat, is_true_b2_cfg)` where:
      - `chunks = len(cond_or_uncond)` when valid and dividing `batch`, else `batch`
      - `b_lat = batch // chunks` (`>= 1`)
      - `is_true_b2_cfg = (batch == 2 and chunks == 2 and int(cou[0]) != int(cou[1]))`
    """
    b = int(batch)
    if b <= 0:
        return (0, 1, False)
    cou = transformer_options.get("cond_or_uncond") if isinstance(transformer_options, dict) else None
    if isinstance(cou, (list, tuple)) and len(cou) >= 1 and (b % len(cou)) == 0:
        chunks = len(cou)
        b_lat = b // chunks
        is_true_b2_cfg = (b == 2 and chunks == 2 and int(cou[0]) != int(cou[1]))
        return (chunks, b_lat, is_true_b2_cfg)
    if cou is None:
        return (b, 1, b == 2)
    return (b, 1, False)


def resolve_item_ctx_key(
    cuuids: Any,
    item_index: int,
    b_lat: int,
    chunks: int,
) -> Any:
    """Resolve pairwise-disjoint context cache key for flattened batch item `item_index`."""
    idx = int(item_index)
    bl = max(1, int(b_lat))
    chunk_idx = idx // bl
    sample_idx = idx % bl
    base_uid = None
    has_explicit_uuids = isinstance(cuuids, (list, tuple)) and len(cuuids) > 0
    if has_explicit_uuids:
        if len(cuuids) == bl * max(1, int(chunks)):
            base_uid = cuuids[idx]
        elif chunk_idx < len(cuuids):
            base_uid = cuuids[chunk_idx]
        elif idx < len(cuuids):
            base_uid = cuuids[idx]
    if base_uid is None:
        # Explicit None in cuuids (e.g. uuids=[None]) MUST map to None (_KNO_CTX_KEY=0, uncached)
        # so un-UUID'd conditions never poison Engine KV/context cache across calls.
        if has_explicit_uuids:
            return None
        if bl * max(1, int(chunks)) > 1:
            return ("__qf_anon_chunk", chunk_idx, sample_idx)
        return None
    if bl > 1:
        return (base_uid, sample_idx)
    return base_uid


def resolve_ctx_len_index(n_ctx: int, n_lens: int, idx: int) -> int | None:
    """Map flattened context row `idx` to its `_qf_cfg_ctx_lens` entry index."""
    if n_lens <= 0 or n_ctx <= 0:
        return None
    if n_lens == n_ctx:
        return idx if 0 <= idx < n_lens else None
    if (n_ctx % n_lens) == 0:
        stride = n_ctx // n_lens
        mapped = idx // stride
        return mapped if 0 <= mapped < n_lens else None
    return None
