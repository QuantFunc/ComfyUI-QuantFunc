"""L3 enhance submodule `tracker_kpts`."""
from ..capi import abi_helpers as _cabi
import json
import math
import numpy as np

from .. import _facade as _qf_fac_enh
from ..runtime_policy import _engine_facade as _qfe_for_log
_log = _qfe_for_log.logger(__name__)

from . import detector as _det

def _prepare_sahi_tile_batch_cpu(frames_rgb_f32, tile_specs, *, in_h, in_w, backend):
    """Slice and normalize a bounded SAHI tile batch into contiguous float32 [B, 3, in_h, in_w]."""
    cur_b = len(tile_specs)
    pad_fill = _det._onnx_pad_fill(backend)
    is_tensor = hasattr(frames_rgb_f32, "detach") and callable(getattr(frames_rgb_f32, "detach", None))
    torch_mod = None
    f_nn = None
    try:
        import torch as torch_mod  # noqa: PLC0415
        import torch.nn.functional as f_nn  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        torch_mod = None
        f_nn = None

    batch_blob = np.full((cur_b, 3, in_h, in_w), float(pad_fill), dtype=np.float32)
    scales = []
    src_t = frames_rgb_f32.detach() if is_tensor else None
    for bi, (fidx, (tx0, ty0, tx1, ty1)) in enumerate(tile_specs):
        th = max(1, int(ty1 - ty0))
        tw = max(1, int(tx1 - tx0))
        scale = min(float(in_w) / float(tw), float(in_h) / float(th))
        new_w = max(1, int(round(tw * scale)))
        new_h = max(1, int(round(th * scale)))
        scales.append(scale)
        if torch_mod is not None and f_nn is not None and is_tensor:
            with torch_mod.no_grad():
                t_nhwc = src_t[fidx, ty0:ty1, tx0:tx1, :3].unsqueeze(0).to(dtype=torch_mod.float32)
                if not bool(torch_mod.isfinite(t_nhwc).all().item()):
                    raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
                t_nchw = t_nhwc.permute(0, 3, 1, 2)
                if new_h != th or new_w != tw:
                    t_res = f_nn.interpolate(t_nchw, size=(new_h, new_w), mode="bilinear", align_corners=False)
                else:
                    t_res = t_nchw
                if backend == "onnx_yunet":
                    t_res = t_res[:, [2, 1, 0], :, :] * 255.0
                elif backend == "onnx_scrfd":
                    t_res = (t_res * 255.0 - 127.5) / 128.0
                batch_blob[bi, :, :new_h, :new_w] = t_res[0].to(device="cpu", dtype=torch_mod.float32).numpy()
        else:
            raw_tile = (
                src_t[fidx, ty0:ty1, tx0:tx1, :3].to("cpu").numpy()
                if is_tensor
                else frames_rgb_f32[fidx, ty0:ty1, tx0:tx1, :3]
            )
            tile_np = np.asarray(raw_tile, dtype=np.float32)
            if not np.all(np.isfinite(tile_np)):
                raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
            tile_blob, _ = _det._normalize_resize_single_tile_np(tile_np, in_h, in_w, backend, pad_fill)
            batch_blob[bi] = tile_blob
    return np.ascontiguousarray(batch_blob, dtype=np.float32), scales


def _process_sahi_tile_group_gpu(
    t_nchw,
    g_indices,
    *,
    th,
    tw,
    new_h,
    new_w,
    backend,
    gpu_blob,
    all_finite,
    dev,
    torch_mod,
    f_nn,
):
    """Finite-check, batch-interpolate, normalize, and scatter a uniform-size SAHI tile group."""
    all_finite = all_finite & torch_mod.isfinite(t_nchw).all()
    if new_h != th or new_w != tw:
        t_res = f_nn.interpolate(t_nchw, size=(new_h, new_w), mode="bilinear", align_corners=False)
    else:
        t_res = t_nchw
    if backend == "onnx_yunet":
        t_res = t_res[:, [2, 1, 0], :, :] * 255.0
    elif backend == "onnx_scrfd":
        t_res = (t_res * 255.0 - 127.5) / 128.0
    if len(g_indices) == 1:
        bi = g_indices[0]
        gpu_blob[bi : bi + 1, :, :new_h, :new_w] = t_res
    elif g_indices == list(range(g_indices[0], g_indices[0] + len(g_indices))):
        lo = g_indices[0]
        gpu_blob[lo : lo + len(g_indices), :, :new_h, :new_w] = t_res
    else:
        idx_out = torch_mod.as_tensor(g_indices, dtype=torch_mod.long, device=dev)
        gpu_blob[idx_out, :, :new_h, :new_w] = t_res
    del t_res
    return all_finite


def _prepare_sahi_tile_batch_gpu(
    frames_rgb_f32,
    tile_specs,
    *,
    in_h,
    in_w,
    backend,
    device_id=0,
    device=None,
    torch_mod=None,
):
    """Slice and normalize a bounded SAHI tile batch on GPU (<= 96 MiB upload & blob)."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    import torch.nn.functional as f_nn  # noqa: PLC0415

    cur_b = len(tile_specs)
    pad_fill = _det._onnx_pad_fill(backend)
    is_tensor = hasattr(frames_rgb_f32, "detach") and callable(getattr(frames_rgb_f32, "detach", None))
    dev = torch_mod.device(device) if device is not None else torch_mod.device(f"cuda:{int(device_id)}")
    if cur_b == 0:
        return torch_mod.empty((0, 3, in_h, in_w), dtype=torch_mod.float32, device=dev), []

    scales = []
    meta = []
    for bi, (fidx, (tx0, ty0, tx1, ty1)) in enumerate(tile_specs):
        fi = int(fidx)
        x0, y0, x1, y1 = int(tx0), int(ty0), int(tx1), int(ty1)
        th = max(1, y1 - y0)
        tw = max(1, x1 - x0)
        scale = min(float(in_w) / float(tw), float(in_h) / float(th))
        new_w = max(1, int(round(tw * scale)))
        new_h = max(1, int(round(th * scale)))
        scales.append(scale)
        meta.append((bi, fi, x0, y0, x1, y1, th, tw, new_h, new_w))

    src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
    frame_bytes = max(1, src_h * src_w * 3 * 4)
    sub_f = int(_det._GPU_PREP_MAX_UPLOAD_BYTES) // frame_bytes

    with torch_mod.no_grad():
        gpu_blob = torch_mod.full((cur_b, 3, in_h, in_w), float(pad_fill), dtype=torch_mod.float32, device=dev)
        all_finite = torch_mod.ones((), dtype=torch_mod.bool, device=dev)
        src_t = frames_rgb_f32.detach() if is_tensor else None

        if is_tensor and src_t.device == dev:
            groups = {}
            for item in meta:
                groups.setdefault((item[6], item[7], item[8], item[9]), []).append(item)
            for (th, tw, new_h, new_w), items in groups.items():
                t_nhwc = torch_mod.stack(
                    [src_t[it[1], it[3] : it[5], it[2] : it[4], :3] for it in items],
                    dim=0,
                ).to(dtype=torch_mod.float32)
                t_nchw = t_nhwc.permute(0, 3, 1, 2)
                all_finite = _process_sahi_tile_group_gpu(
                    t_nchw,
                    [it[0] for it in items],
                    th=th,
                    tw=tw,
                    new_h=new_h,
                    new_w=new_w,
                    backend=backend,
                    gpu_blob=gpu_blob,
                    all_finite=all_finite,
                    dev=dev,
                    torch_mod=torch_mod,
                    f_nn=f_nn,
                )
                del t_nhwc, t_nchw
        elif sub_f >= 1:
            unique_fidxs = list(dict.fromkeys(it[1] for it in meta))
            for s0 in range(0, len(unique_fidxs), sub_f):
                u_chunk = unique_fidxs[s0 : s0 + sub_f]
                u_pos = {fi: pos for pos, fi in enumerate(u_chunk)}
                if is_tensor:
                    idx_t = torch_mod.as_tensor(u_chunk, dtype=torch_mod.long, device=src_t.device)
                    u_nhwc = src_t.index_select(0, idx_t)[..., :3].to(
                        device=dev, dtype=torch_mod.float32, non_blocking=True
                    )
                else:
                    if len(u_chunk) == 1:
                        fi0 = u_chunk[0]
                        u_raw = frames_rgb_f32[fi0 : fi0 + 1, ..., :3]
                    else:
                        u_raw = frames_rgb_f32[u_chunk, ..., :3]
                    u_nhwc = torch_mod.from_numpy(_det._writable_contiguous_f32(u_raw)).to(device=dev, non_blocking=True)
                u_nchw = u_nhwc.permute(0, 3, 1, 2)
                del u_nhwc
                groups = {}
                for item in meta:
                    if item[1] in u_pos:
                        groups.setdefault((item[6], item[7], item[8], item[9]), []).append(item)
                for (th, tw, new_h, new_w), items in groups.items():
                    t_nchw = torch_mod.stack(
                        [u_nchw[u_pos[it[1]], :, it[3] : it[5], it[2] : it[4]] for it in items],
                        dim=0,
                    )
                    all_finite = _process_sahi_tile_group_gpu(
                        t_nchw,
                        [it[0] for it in items],
                        th=th,
                        tw=tw,
                        new_h=new_h,
                        new_w=new_w,
                        backend=backend,
                        gpu_blob=gpu_blob,
                        all_finite=all_finite,
                        dev=dev,
                        torch_mod=torch_mod,
                        f_nn=f_nn,
                    )
                    del t_nchw
                del u_nchw
        else:
            groups = {}
            for item in meta:
                groups.setdefault((item[6], item[7], item[8], item[9]), []).append(item)
            for (th, tw, new_h, new_w), items in groups.items():
                tile_bytes = max(1, th * tw * 3 * 4)
                sub_t = max(1, int(_det._GPU_PREP_MAX_UPLOAD_BYTES) // tile_bytes)
                for t0 in range(0, len(items), sub_t):
                    sub_items = items[t0 : t0 + sub_t]
                    if is_tensor:
                        t_nhwc = torch_mod.stack(
                            [src_t[it[1], it[3] : it[5], it[2] : it[4], :3] for it in sub_items],
                            dim=0,
                        ).to(device=dev, dtype=torch_mod.float32, non_blocking=True)
                    else:
                        np_tiles = np.stack(
                            [frames_rgb_f32[it[1], it[3] : it[5], it[2] : it[4], :3] for it in sub_items],
                            axis=0,
                        )
                        t_nhwc = torch_mod.from_numpy(_det._writable_contiguous_f32(np_tiles)).to(
                            device=dev, non_blocking=True
                        )
                    t_nchw = t_nhwc.permute(0, 3, 1, 2)
                    del t_nhwc
                    all_finite = _process_sahi_tile_group_gpu(
                        t_nchw,
                        [it[0] for it in sub_items],
                        th=th,
                        tw=tw,
                        new_h=new_h,
                        new_w=new_w,
                        backend=backend,
                        gpu_blob=gpu_blob,
                        all_finite=all_finite,
                        dev=dev,
                        torch_mod=torch_mod,
                        f_nn=f_nn,
                    )
                    del t_nchw

        if not bool(all_finite.item()):
            del gpu_blob
            raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
    return gpu_blob, scales


def _run_sahi_pass2(entry, frames_rgb_f32, sample_indices, confidence):
    """Run streaming <= 96 MiB overlapping SAHI Pass 2 over sampled frames and return (dets, any_kpts)."""
    if not sample_indices or entry.get("kind") == "cv2_yunet":
        return [], False
    src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
    tiles = _det._build_sahi_tiles(src_w, src_h)
    if len(tiles) <= 1:
        return [], False

    sess = entry["session"]
    input_name = entry["input_name"]
    input_shape = entry["input_shape"]
    backend = entry["backend"]
    tile_w = max(1, int(tiles[0][2] - tiles[0][0]))
    tile_h = max(1, int(tiles[0][3] - tiles[0][1]))
    in_h, in_w = _det._resolve_onnx_input_hw(input_shape, tile_h, tile_w, backend)

    using_cuda = bool(entry.get("using_cuda", False))
    cuda_dev_id = int(entry.get("cuda_device_id", 0))
    output_names = entry.get("output_names")
    if not output_names and callable(getattr(sess, "get_outputs", None)):
        try:
            output_names = [o.name for o in sess.get_outputs()]
        except Exception:  # noqa: BLE001
            output_names = None

    torch_mod = None
    if using_cuda:
        try:
            import torch as torch_mod  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            torch_mod = None

    can_use_gpu_iob, _free_vram = _det._can_use_gpu_iobinding(entry, sess, output_names, torch_mod)
    total_vram = _det._cuda_total_bytes(torch_mod, cuda_dev_id) if can_use_gpu_iob else None
    batch_cap = _det._compute_sahi_batch_cap(tile_w, tile_h, in_h, in_w, total_vram_bytes=total_vram)
    can_batch = _det._onnx_supports_dynamic_batch(input_shape) and (entry.get("dynamic_batch_ok") is not False)
    eff_cap = batch_cap if can_batch else 1

    # Lazy streaming iterator over (frame_idx, tile_box) -- never materializes full-video tile arrays.
    def _tile_spec_iter():
        for fidx in sample_indices:
            fi = int(fidx)
            for tbox in tiles:
                yield (fi, tbox)

    sahi_dets = []
    any_kpts = False
    it = _tile_spec_iter()
    while True:
        chunk_specs = []
        for _ in range(eff_cap):
            try:
                chunk_specs.append(next(it))
            except StopIteration:
                break
        if not chunk_specs:
            break

        cur_b = len(chunk_specs)
        per_item_outs = None
        scales = None

        if can_use_gpu_iob:
            gpu_blob = None
            try:
                gpu_blob, scales = _prepare_sahi_tile_batch_gpu(
                    frames_rgb_f32,
                    chunk_specs,
                    in_h=in_h,
                    in_w=in_w,
                    backend=backend,
                    device_id=cuda_dev_id,
                    torch_mod=torch_mod,
                )
                if torch_mod is not None and getattr(gpu_blob, "is_cuda", False):
                    if hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "current_stream"):
                        torch_mod.cuda.current_stream(cuda_dev_id).synchronize()
                if cur_b > 1 and can_batch:
                    try:
                        raw_outs = _det._run_ort_session_iobinding(
                            sess,
                            input_name,
                            output_names,
                            gpu_blob,
                            cuda_dev_id=cuda_dev_id,
                            torch_mod=torch_mod,
                            pre_synced=True,
                        )
                        per_item_outs = _det._split_batched_onnx_outputs(raw_outs, cur_b, backend, input_hw=(in_h, in_w))
                    except Exception:  # noqa: BLE001
                        per_item_outs = None
                if per_item_outs is None:
                    per_item_outs = []
                    for bi in range(cur_b):
                        per_item_outs.append(
                            _det._run_ort_session_iobinding(
                                sess,
                                input_name,
                                output_names,
                                gpu_blob[bi : bi + 1],
                                cuda_dev_id=cuda_dev_id,
                                torch_mod=torch_mod,
                                pre_synced=True,
                            )
                        )
                    if cur_b > 1 and can_batch:
                        entry["dynamic_batch_ok"] = False
                        can_batch = False
                        eff_cap = 1
            except ValueError:
                raise
            except Exception:  # noqa: BLE001
                per_item_outs = None
                can_use_gpu_iob = False
            finally:
                gpu_blob = None

        if per_item_outs is None:
            batch_blob, scales = _prepare_sahi_tile_batch_cpu(
                frames_rgb_f32,
                chunk_specs,
                in_h=in_h,
                in_w=in_w,
                backend=backend,
            )
            try:
                if cur_b > 1 and can_batch:
                    try:
                        raw_outs = sess.run(None, {input_name: batch_blob})
                        per_item_outs = _det._split_batched_onnx_outputs(raw_outs, cur_b, backend, input_hw=(in_h, in_w))
                    except Exception:  # noqa: BLE001
                        per_item_outs = None
                    if per_item_outs is None:
                        entry["dynamic_batch_ok"] = False
                        can_batch = False
                        eff_cap = 1
                        per_item_outs = [
                            sess.run(None, {input_name: batch_blob[bi : bi + 1]}) for bi in range(cur_b)
                        ]
                else:
                    per_item_outs = [
                        sess.run(None, {input_name: batch_blob[bi : bi + 1]}) for bi in range(cur_b)
                    ]
            finally:
                batch_blob = None

        pol = _det._detect_v2_policy()
        for bi, (fidx, tbox) in enumerate(chunk_specs):
            tx0, ty0, tx1, ty1 = tbox
            tw = max(1.0, float(tx1 - tx0))
            th = max(1.0, float(ty1 - ty0))
            is_subtile = (tw < float(src_w) - 0.5) or (th < float(src_h) - 0.5)
            parsed = _det._decode_onnx_single_frame(
                per_item_outs[bi],
                backend=backend,
                input_hw=(in_h, in_w),
                scale=scales[bi],
                frame_index=fidx,
                confidence=confidence,
            )
            for item in parsed:
                bw = float(item["x1"]) - float(item["x0"])
                bh = float(item["y1"]) - float(item["y0"])
                if is_subtile and (bw >= pol.sahi_max_tile_fill * tw or bh >= pol.sahi_max_tile_fill * th):
                    continue
                translated = dict(item)
                translated["x0"] = float(item["x0"]) + float(tx0)
                translated["y0"] = float(item["y0"]) + float(ty0)
                translated["x1"] = float(item["x1"]) + float(tx0)
                translated["y1"] = float(item["y1"]) + float(ty0)
                if item.get("kpts") is not None:
                    k_arr = np.asarray(item["kpts"], dtype=np.float32).copy()
                    k_arr[0::2] += float(tx0)
                    k_arr[1::2] += float(ty0)
                    translated["kpts"] = k_arr
                    any_kpts = True
                translated["_tile_box"] = tbox
                sahi_dets.append(translated)

    return sahi_dets, any_kpts


def _suppress_sahi_internal_seams(frame_dets, frame_w, frame_h):
    """Suppress partial face fragments cut by internal SAHI tile seams when covered by a full box (IoS >= 0.55)."""
    if len(frame_dets) <= 1:
        return frame_dets
    pol = _det._detect_v2_policy()
    edge_px = pol.sahi_seam_edge_px
    ios_thresh = pol.sahi_seam_ios
    w_f = float(frame_w)
    h_f = float(frame_h)

    def _near_internal_seam(d):
        tbox = d.get("_tile_box")
        if tbox is None:
            return False
        tx0, ty0, tx1, ty1 = (float(v) for v in tbox)
        return (
            (tx0 > 0.0 and abs(float(d["x0"]) - tx0) < edge_px)
            or (ty0 > 0.0 and abs(float(d["y0"]) - ty0) < edge_px)
            or (tx1 < w_f and abs(float(d["x1"]) - tx1) < edge_px)
            or (ty1 < h_f and abs(float(d["y1"]) - ty1) < edge_px)
        )

    keep = []
    for idx, d in enumerate(frame_dets):
        if not _near_internal_seam(d):
            keep.append(d)
            continue
        x0, y0, x1, y1 = float(d["x0"]), float(d["y0"]), float(d["x1"]), float(d["y1"])
        area_d = max(1e-6, (x1 - x0) * (y1 - y0))
        suppressed = False
        for oidx, other in enumerate(frame_dets):
            if oidx == idx:
                continue
            ox0, oy0, ox1, oy1 = float(other["x0"]), float(other["y0"]), float(other["x1"]), float(other["y1"])
            area_o = max(0.0, (ox1 - ox0) * (oy1 - oy0))
            if area_o <= area_d * 1.02:
                continue
            iw = max(0.0, min(x1, ox1) - max(x0, ox0))
            ih = max(0.0, min(y1, oy1) - max(y0, oy0))
            if (iw * ih) / area_d >= ios_thresh:
                suppressed = True
                break
        if not suppressed:
            keep.append(d)
    return keep


def _merge_pass1_and_sahi_dets(pass1_dets, sahi_dets, frame_w, frame_h):
    """Merge Pass 1 global detections with SAHI Pass 2 detections via internal seam suppression + NMS."""
    if not sahi_dets:
        return pass1_dets, any(d.get("kpts") is not None for d in pass1_dets)
    pol = _det._detect_v2_policy()
    by_frame = {}
    for d in pass1_dets:
        by_frame.setdefault(int(d["frame_index"]), []).append(dict(d))
    for d in sahi_dets:
        by_frame.setdefault(int(d["frame_index"]), []).append(dict(d))

    merged = []
    any_kpts = False
    for fidx in sorted(by_frame.keys()):
        f_dets = _suppress_sahi_internal_seams(by_frame[fidx], frame_w, frame_h)
        if not f_dets:
            continue
        boxes = np.asarray(
            [[d["x0"], d["y0"], d["x1"], d["y1"]] for d in f_dets],
            dtype=np.float32,
        )
        scores = np.asarray([float(d["confidence"]) for d in f_dets], dtype=np.float32)
        keep_idx = _det._nms_xyxy(boxes, scores, iou_thresh=pol.sahi_nms_iou)
        for ki in keep_idx.tolist():
            item = dict(f_dets[int(ki)])
            item.pop("_tile_box", None)
            if item.get("kpts") is not None:
                any_kpts = True
            merged.append(item)
    return merged, any_kpts


# -- Native planning invocation --

def _validate_images_view(images):
    """Validate 4D IMAGE [N, H, W, C] returning a zero-copy RGB view without full-video CPU conversion."""
    is_tensor = hasattr(images, "detach") and callable(getattr(images, "detach", None))
    if is_tensor:
        arr = images.detach()
    elif isinstance(images, np.ndarray):
        arr = images
    else:
        raise ValueError(
            f"QuantFuncFaceDetect: images must be a 4D IMAGE tensor/array [N, H, W, C], got {type(images).__name__}"
        )
    if arr.ndim != 4:
        raise ValueError(f"QuantFuncFaceDetect: images must be 4D [N, H, W, C], got shape {tuple(arr.shape)}")
    n_frames, h, w, c = (int(d) for d in arr.shape)
    if n_frames < 1 or h < 16 or w < 16 or c < 3:
        raise ValueError(
            f"QuantFuncFaceDetect: invalid images shape {tuple(arr.shape)} "
            f"(requires N>=1, H>=16, W>=16, C>=3)"
        )
    return arr[..., :3]


def _images_to_rgb_f32(images):
    """Convert ComfyUI IMAGE [N, H, W, C] (torch.Tensor or np.ndarray) to contiguous float32 RGB."""
    if hasattr(images, "detach") and callable(getattr(images, "detach", None)):
        arr = images.detach().to("cpu").numpy()
    elif isinstance(images, np.ndarray):
        arr = images
    else:
        raise ValueError(
            f"QuantFuncFaceDetect: images must be a 4D IMAGE tensor/array [N, H, W, C], got {type(images).__name__}"
        )
    if arr.ndim != 4:
        raise ValueError(f"QuantFuncFaceDetect: images must be 4D [N, H, W, C], got shape {tuple(arr.shape)}")
    n_frames, h, w, c = (int(d) for d in arr.shape)
    if n_frames < 1 or h < 16 or w < 16 or c < 3:
        raise ValueError(
            f"QuantFuncFaceDetect: invalid images shape {tuple(arr.shape)} "
            f"(requires N>=1, H>=16, W>=16, C>=3)"
        )
    rgb = np.ascontiguousarray(arr[..., :3], dtype=np.float32)
    if not np.all(np.isfinite(rgb)):
        raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
    return rgb


def _encode_plan_options_json(options_json, *, enable_v2=False, num_frames=1):
    """Normalize planning options_json into UTF-8 bytes with default roll-smoothing and v0.0.28 guardrails."""
    if options_json is None:
        payload = {
            "smooth_roll_window": int(_det.KPTS_ROLL_SMOOTH_WINDOW),
            "max_roll_deg": float(_det.KPTS_MAX_ROLL_DEG),
        }
        if enable_v2:
            pol = _det._detect_v2_policy()
            payload.update({
                "min_track_frames": int(_det._resolve_min_track_frames(num_frames)),
                "single_frame_conf_floor": float(pol.single_frame_conf_floor),
                "max_scale_ratio": float(pol.max_scale_ratio),
                "reach_frame_floor_frac": float(pol.reach_frame_floor_frac),
                "min_roll_eye_px": float(pol.min_roll_eye_px),
                "rep_area_p90_weight": float(pol.rep_area_p90_weight),
                "small_face_crop_px": float(pol.small_face_crop_px),
                "small_face_crop_factor": float(pol.small_face_crop_factor),
            })
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if isinstance(options_json, dict):
        return json.dumps(options_json, separators=(",", ":")).encode("utf-8")
    if isinstance(options_json, str):
        return options_json.encode("utf-8") if options_json else None
    if isinstance(options_json, (bytes, bytearray)):
        return bytes(options_json) if options_json else None
    raise ValueError(
        f"QuantFuncFaceDetect: options_json must be dict/str/bytes/None, got {type(options_json).__name__}"
    )


def _attach_kpts_and_small_roll_gate(detections, out_crop_boxes, out_frame_weights, out_roll_angles, k, n_frames):
    """Gate tiny-face roll alignment (eye_dist < 6.0) and build aligned crop-normalized kpts_norm [K, N, 10]."""
    if k <= 0 or not detections:
        return None
    by_frame = {}
    for d in detections:
        if d.get("kpts") is not None:
            by_frame.setdefault(int(d["frame_index"]), []).append(d)
    if not by_frame:
        return None
    det_frames = sorted(by_frame.keys())
    min_roll_eye = _det._detect_v2_policy().min_roll_eye_px
    kpts_norm = np.full((k, n_frames, 10), np.nan, dtype=np.float32)
    any_valid = False

    for ti in range(k):
        for f in range(n_frames):
            if float(out_frame_weights[ti, f]) <= 1e-4:
                continue
            bx, by, bw, bh = (float(v) for v in out_crop_boxes[ti, f])
            if bw <= 1e-3 or bh <= 1e-3:
                continue
            cx = bx + 0.5 * bw
            cy = by + 0.5 * bh
            cand_frames = [f] if f in by_frame else sorted(det_frames, key=lambda df: abs(df - f))[:2]
            best_det = None
            best_d2 = None
            for df in cand_frames:
                for d in by_frame.get(df, ()):
                    dcx = 0.5 * (float(d["x0"]) + float(d["x1"]))
                    dcy = 0.5 * (float(d["y0"]) + float(d["y1"]))
                    if not (bx <= dcx <= bx + bw and by <= dcy <= by + bh):
                        continue
                    d2 = (dcx - cx) ** 2 + (dcy - cy) ** 2
                    if best_d2 is None or d2 < best_d2:
                        best_d2 = d2
                        best_det = d
                if best_det is not None:
                    break
            if best_det is None:
                continue
            dk = np.asarray(best_det["kpts"], dtype=np.float32).reshape(-1)
            if dk.shape != (10,) or not np.all(np.isfinite(dk)):
                continue
            if _det._kpts_eye_dist(dk) < min_roll_eye and out_roll_angles is not None:
                out_roll_angles[ti, f] = 0.0
            roll_rad = float(out_roll_angles[ti, f]) if out_roll_angles is not None else 0.0
            cos_r = math.cos(roll_rad)
            sin_r = math.sin(roll_rad)
            for p_idx in range(5):
                dx = float(dk[2 * p_idx]) - cx
                dy = float(dk[2 * p_idx + 1]) - cy
                du = dx * cos_r + dy * sin_r
                dv = -dx * sin_r + dy * cos_r
                kpts_norm[ti, f, 2 * p_idx] = 0.5 + du / bw
                kpts_norm[ti, f, 2 * p_idx + 1] = 0.5 + dv / bh
            any_valid = True

    return np.ascontiguousarray(kpts_norm, dtype=np.float32) if any_valid else None


def plan_region_tracks_native(
    *,
    detections,
    num_frames,
    frame_width,
    frame_height,
    max_faces=4,
    crop_factor=2.0,
    min_face_px=24,
    max_face_ratio=1.0,
    confidence=0.35,
    align_face=True,
    detector_name=_det.DEFAULT_DETECTOR,
    backend_name="onnx_scrfd",
    detect_stride=4,
    has_kpts=False,
    options_json=None,
    lib=None,
):
    """Call native `qf_enhance_plan_regions` with explicit buffer capacities and assemble QF_REGION_TRACK."""
    qf_ok = 0
    flag_align_roll = 1
    det_cls, params_cls = _det._get_plan_structs()
    native = _det._require_enhance_lib(lib)

    n_frames = int(num_frames)
    w = int(frame_width)
    h = int(frame_height)
    max_k = int(max_faces)
    if max_k < 1 or max_k > 16:
        raise ValueError(f"QuantFuncFaceDetect: max_faces must be in [1, 16], got {max_k}")

    det_count = len(detections)
    if det_count > 0:
        det_arr = (det_cls * det_count)()
        for idx, d in enumerate(detections):
            item = det_arr[idx]
            item.x0 = float(d["x0"])
            item.y0 = float(d["y0"])
            item.x1 = float(d["x1"])
            item.y1 = float(d["y1"])
            item.confidence = float(d["confidence"])
            item.frame_index = int(d["frame_index"])
            kpts = d.get("kpts")
            if kpts is not None:
                item.has_kpts = 1
                for j in range(10):
                    item.kpts[j] = float(kpts[j])
            else:
                item.has_kpts = 0
        det_ptr = _cabi.cast(det_arr, _cabi.POINTER(det_cls))
    else:
        det_arr = None
        det_ptr = None

    out_crop_boxes = np.zeros((max_k, n_frames, 4), dtype=np.float32)
    out_region_rects = np.zeros((max_k, n_frames, 4), dtype=np.float32)
    out_frame_weights = np.zeros((max_k, n_frames), dtype=np.float32)
    out_roll_angles = np.zeros((max_k, n_frames), dtype=np.float32) if align_face else None
    out_track_areas = np.zeros((max_k,), dtype=np.float32)
    out_num_tracks = _cabi.c_int32(0)

    supports_v2 = _det._engine_supports_enhance_v2(native)
    opts_bytes = _encode_plan_options_json(options_json, enable_v2=supports_v2, num_frames=n_frames)
    v2_flags = _det._detect_v2_policy().v2_flag_tracker if supports_v2 else 0

    params = params_cls()
    _cabi.memset(_cabi.byref(params), 0, _cabi.sizeof(params))
    params.struct_size = _cabi.sizeof(params)
    params.num_frames = n_frames
    params.frame_width = w
    params.frame_height = h
    params.detections = det_ptr
    params.num_detections = det_count
    params.max_regions = max_k
    params.crop_factor = float(crop_factor)
    params.min_region_px = float(min_face_px)
    params.max_region_ratio = float(max_face_ratio)
    params.min_confidence = float(confidence)
    params.smooth_pos_window = 0 if n_frames == 1 else 5
    params.smooth_size_window = 0 if n_frames == 1 else 7
    params.smooth_weight_window = 0 if n_frames == 1 else 5
    params.flags = (flag_align_roll if align_face else 0) | v2_flags
    params.options_json = opts_bytes

    f_ptr = _cabi.POINTER(_cabi.c_float)
    params.out_crop_boxes = out_crop_boxes.ctypes.data_as(f_ptr)
    params.out_crop_boxes_capacity = int(out_crop_boxes.nbytes)
    params.out_region_rects_norm = out_region_rects.ctypes.data_as(f_ptr)
    params.out_region_rects_capacity = int(out_region_rects.nbytes)
    params.out_frame_weights = out_frame_weights.ctypes.data_as(f_ptr)
    params.out_frame_weights_capacity = int(out_frame_weights.nbytes)
    if out_roll_angles is not None:
        params.out_roll_angles = out_roll_angles.ctypes.data_as(f_ptr)
        params.out_roll_angles_capacity = int(out_roll_angles.nbytes)
    else:
        params.out_roll_angles = None
        params.out_roll_angles_capacity = 0
    params.out_track_areas = out_track_areas.ctypes.data_as(f_ptr)
    params.out_track_areas_capacity = int(out_track_areas.nbytes)
    params.out_num_tracks = _cabi.pointer(out_num_tracks)

    st = int(native.qf_enhance_plan_regions(_cabi.pointer(params)))
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncFaceDetect: qf_enhance_plan_regions failed (status {st}): {_det._last_err_text(native)}"
        )

    k = int(out_num_tracks.value)
    if k < 0 or k > max_k:
        raise RuntimeError(
            f"QuantFuncFaceDetect: qf_enhance_plan_regions returned invalid track count {k} (max {max_k})"
        )

    # Keep det_arr and opts_bytes alive across C call above.
    _ = (det_arr, opts_bytes)

    roll_slice = (
        np.ascontiguousarray(out_roll_angles[:k], dtype=np.float32)
        if out_roll_angles is not None
        else None
    )
    kpts_norm = _attach_kpts_and_small_roll_gate(
        detections, out_crop_boxes, out_frame_weights, roll_slice, k, n_frames
    )

    return {
        "schema_version": 1,
        "kind": "face",
        "num_frames": n_frames,
        "src_size": (w, h),
        "num_tracks": k,
        "crop_boxes": np.ascontiguousarray(out_crop_boxes[:k], dtype=np.float32),
        "region_rects_norm": np.ascontiguousarray(out_region_rects[:k], dtype=np.float32),
        "frame_weights": np.ascontiguousarray(out_frame_weights[:k], dtype=np.float32),
        "roll_angles": roll_slice,
        "kpts_norm": kpts_norm,
        "track_areas": [float(v) for v in out_track_areas[:k].tolist()],
        "meta": {
            "detector": str(detector_name),
            "backend": str(backend_name),
            "detect_stride": int(detect_stride),
            "has_kpts": bool(has_kpts),
        },
    }


def _validate_shot_segments(shot_segments, num_frames):
    """Validate that shot_segments is a contiguous disjoint partition of [0, num_frames)."""
    if not isinstance(shot_segments, (list, tuple)) or len(shot_segments) == 0:
        raise ValueError("QuantFuncFaceDetect: shot_segments must be a non-empty list of (start, end) tuples")
    n = int(num_frames)
    norm = []
    expected_start = 0
    for seg in shot_segments:
        if not isinstance(seg, (list, tuple)) or len(seg) != 2:
            raise ValueError(f"QuantFuncFaceDetect: malformed shot segment {seg!r}")
        s, e = seg
        if isinstance(s, bool) or isinstance(e, bool) or not isinstance(s, int) or not isinstance(e, int):
            raise ValueError(f"QuantFuncFaceDetect: shot segment bounds must be int, got {seg!r}")
        if s != expected_start or e <= s or e > n:
            raise ValueError(
                f"QuantFuncFaceDetect: non-contiguous or out-of-range shot segment {seg!r} "
                f"(expected start={expected_start}, num_frames={n})"
            )
        norm.append((int(s), int(e)))
        expected_start = int(e)
    if expected_start != n:
        raise ValueError(
            f"QuantFuncFaceDetect: shot_segments ended at {expected_start}, expected num_frames={n}"
        )
    return norm


def plan_region_tracks_by_shots(
    *,
    detections,
    shot_segments,
    num_frames,
    frame_width,
    frame_height,
    max_faces=4,
    crop_factor=2.0,
    min_face_px=24,
    max_face_ratio=1.0,
    confidence=0.35,
    align_face=True,
    detector_name=_det.DEFAULT_DETECTOR,
    backend_name="onnx_scrfd",
    detect_stride=4,
    has_kpts=False,
    options_json=None,
    lib=None,
):
    """Plan region tracks per shot segment.

    Schema contract:
      - Single shot (len(shot_segments) == 1): strictly returns schema_version == 1
        with all legacy top-level fields intact (zero downstream regression).
      - Multi-shot (len(shot_segments) >= 2): plans each [s, e) independently via native
        qf_enhance_plan_regions so distant shots keep full max_faces quota and zero
        cross-cut box smear, returning schema_version == 2 with `shot_segments` and
        `segments` (0-face segments cleanly represented with num_tracks == 0).
    """
    n_frames = int(num_frames)
    w = int(frame_width)
    h = int(frame_height)
    norm_segs = _validate_shot_segments(shot_segments, n_frames)
    native = _det._require_enhance_lib(lib)

    if len(norm_segs) == 1:
        filtered = _det._filter_roll_spikes_per_shot(detections)
        surviving_kpts = bool(has_kpts and any(d.get("kpts") is not None for d in filtered)) if filtered else False
        return plan_region_tracks_native(
            detections=filtered,
            num_frames=n_frames,
            frame_width=w,
            frame_height=h,
            max_faces=max_faces,
            crop_factor=crop_factor,
            min_face_px=min_face_px,
            max_face_ratio=max_face_ratio,
            confidence=confidence,
            align_face=align_face,
            detector_name=detector_name,
            backend_name=backend_name,
            detect_stride=detect_stride,
            has_kpts=surviving_kpts,
            options_json=options_json,
            lib=native,
        )

    segments_out = []
    total_tracks = 0
    any_surviving_kpts = False
    for seg_start, seg_end in norm_segs:
        seg_len = seg_end - seg_start
        seg_dets = []
        for d in detections:
            fidx = int(d["frame_index"])
            if seg_start <= fidx < seg_end:
                item = dict(d)
                item["frame_index"] = fidx - seg_start
                seg_dets.append(item)
        seg_dets = _det._filter_roll_spikes_per_shot(seg_dets)
        seg_has_kpts = any(d.get("kpts") is not None for d in seg_dets)
        if seg_has_kpts:
            any_surviving_kpts = True
        seg_plan = plan_region_tracks_native(
            detections=seg_dets,
            num_frames=seg_len,
            frame_width=w,
            frame_height=h,
            max_faces=max_faces,
            crop_factor=crop_factor,
            min_face_px=min_face_px,
            max_face_ratio=max_face_ratio,
            confidence=confidence,
            align_face=align_face,
            detector_name=detector_name,
            backend_name=backend_name,
            detect_stride=detect_stride,
            has_kpts=seg_has_kpts,
            options_json=options_json,
            lib=native,
        )
        seg_k = int(seg_plan["num_tracks"])
        total_tracks += seg_k
        segments_out.append({
            "frame_start": int(seg_start),
            "frame_end": int(seg_end),
            "num_tracks": seg_k,
            "crop_boxes": seg_plan["crop_boxes"],
            "region_rects_norm": seg_plan["region_rects_norm"],
            "frame_weights": seg_plan["frame_weights"],
            "roll_angles": seg_plan["roll_angles"],
            "kpts_norm": seg_plan.get("kpts_norm"),
            "track_areas": seg_plan["track_areas"],
        })

    return {
        "schema_version": 2,
        "kind": "face",
        "num_frames": n_frames,
        "src_size": (w, h),
        "num_tracks": int(total_tracks),
        "shot_segments": norm_segs,
        "segments": segments_out,
        "meta": {
            "detector": str(detector_name),
            "backend": str(backend_name),
            "detect_stride": int(detect_stride),
            "has_kpts": bool(any_surviving_kpts),
            "shot_cut_detect": True,
            "num_shots": len(segments_out),
        },
    }


def _validate_numeric_arg(val, name, lo, hi, *, as_int=False):
    if isinstance(val, bool):
        raise ValueError(f"QuantFuncFaceDetect: {name} must be numeric, got bool {val!r}")
    if as_int:
        if not isinstance(val, int):
            raise ValueError(f"QuantFuncFaceDetect: {name} must be an integer, got {val!r}")
        out = int(val)
    else:
        if not isinstance(val, (int, float)):
            raise ValueError(f"QuantFuncFaceDetect: {name} must be a number, got {val!r}")
        out = float(val)
        if not math.isfinite(out):
            raise ValueError(f"QuantFuncFaceDetect: {name} must be finite, got {val!r}")
    if out < lo or out > hi:
        raise ValueError(f"QuantFuncFaceDetect: {name}={out!r} must be in [{lo}, {hi}]")
    return out


class QuantFuncFaceDetect:
    """Model-agnostic face detection and region-track planning node."""

    @classmethod
    def INPUT_TYPES(cls):
        choices = _det.detector_choices()
        default_det = _det._pick_default_detector(choices)
        return {
            "required": {
                "images": (
                    "IMAGE",
                    {"tooltip": "Input video frames or image batch [N, H, W, C]."},
                ),
                "detector": (
                    choices,
                    {
                        "default": default_det,
                        "tooltip": (
                            f"Local face detector file from ComfyUI/models/facedetection/ or "
                            f"ComfyUI/models/ultralytics/bbox/ (zero automatic downloads). "
                            f"Download {_det.DEFAULT_DETECTOR} (~3.3 MB ONNX) from "
                            f"{_det.DEFAULT_DETECTOR_DOWNLOAD_URL} (fallback: det_2.5g.onnx in "
                            f"{_det.DEFAULT_DETECTOR_FALLBACK_URL}) and save to "
                            f"ComfyUI/models/facedetection/{_det.DEFAULT_DETECTOR}. "
                            f"InsightFace code is MIT; default SCRFD-2.5G pretrained ONNX weights "
                            f"are strictly Non-Commercial Research Only (obtain upstream licensing "
                            f"or substitute commercially licensed weights for commercial production). "
                            f"Also supports scrfd_2.5g*.onnx, YuNet, YOLO-face ONNX, and legacy local .pt files."
                        ),
                    },
                ),
            },
            "optional": {
                "max_faces": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Maximum number of faces to keep, ranked strictly from largest area to smallest.",
                    },
                ),
                "detect_stride": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Run detection every N frames plus the final frame; intermediate frames are smoothly tracked.",
                    },
                ),
                "confidence": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.05,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Minimum face detection confidence score.",
                    },
                ),
                "crop_factor": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 1.4,
                        "max": 3.5,
                        "step": 0.1,
                        "tooltip": "Context expansion ratio around each detected face box.",
                    },
                ),
                "align_face": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Use 5-point landmarks (when provided by the detector) to align tilted faces and invert on stitch.",
                    },
                ),
                "min_face_px": (
                    "INT",
                    {
                        "default": 24,
                        "min": 0,
                        "max": 256,
                        "step": 4,
                        "tooltip": "Minimum face box side length in pixels to ignore tiny background false positives.",
                    },
                ),
                "max_face_ratio": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.1,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Maximum face-height / frame-height ratio. Default 1.0 disables skipping large close-up faces.",
                    },
                ),
                "shot_cut_detect": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Detect hard shot cuts and plan face tracks independently per shot "
                            "to prevent cross-cut box smear and keep distant faces within quota."
                        ),
                    },
                ),
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {
                        "tooltip": (
                            "Optional QuantFuncMultiGPUConfig for multi-GPU architecture validation "
                            "(zero overhead when disconnected or world==1)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("QF_REGION_TRACK",)
    RETURN_NAMES = ("region_track",)
    FUNCTION = "detect"
    CATEGORY = "image/postprocessing"
    DESCRIPTION = (
        f"Detects faces across images or video frames using a local ONNX (recommended) or legacy PT "
        f"detector and plans area-prioritized, temporally smoothed region tracks for QuantFuncRegionRefine. "
        f"Download {_det.DEFAULT_DETECTOR} from {_det.DEFAULT_DETECTOR_DOWNLOAD_URL} and place it in "
        f"ComfyUI/models/facedetection/. Note: InsightFace default pretrained weights "
        f"({_det.DEFAULT_DETECTOR} / det_2.5g.onnx) are strictly Non-Commercial Research Only; "
        f"commercial production requires upstream licensing or commercially licensed detector weights."
    )

    def detect(
        self,
        images,
        detector=_det.DEFAULT_DETECTOR,
        max_faces=4,
        detect_stride=4,
        confidence=0.35,
        crop_factor=2.0,
        align_face=True,
        min_face_px=24,
        max_face_ratio=1.0,
        shot_cut_detect=True,
        parallel_config=None,
    ):
        max_faces_i = _validate_numeric_arg(max_faces, "max_faces", 1, 16, as_int=True)
        stride_i = _validate_numeric_arg(detect_stride, "detect_stride", 1, 16, as_int=True)
        conf_f = _validate_numeric_arg(confidence, "confidence", 0.05, 0.95, as_int=False)
        crop_f = _validate_numeric_arg(crop_factor, "crop_factor", 1.1, 6.0, as_int=False)
        min_px_i = _validate_numeric_arg(min_face_px, "min_face_px", 0, 16384, as_int=True)
        max_ratio_f = _validate_numeric_arg(max_face_ratio, "max_face_ratio", 0.1, 10.0, as_int=False)
        align_b = bool(align_face)
        shot_cut_b = bool(shot_cut_detect)

        norm_parallel = None
        _qf_mg = None
        if parallel_config is not None:
            try:
                _qf_mg = _qf_fac_enh.import_root_module('qf_multigpu', __name__)  # noqa: PLC0415
            except ImportError:
                _qf_mg = _qf_fac_enh.import_root_module('qf_multigpu', __name__)  # noqa: PLC0415
            norm_parallel = _qf_mg.normalize_parallel_config(parallel_config)

        # Fail closed on missing native enhancement API before running detection work.
        native = _det._require_enhance_lib()
        if norm_parallel is not None and _qf_mg is not None and len(norm_parallel.get("devices", ())) > 1:
            _, qfe = _det._import_qf_modules()
            if qfe is not None and callable(getattr(qfe, "engine_version_tuple", None)):
                eng_ver = qfe.engine_version_tuple(native)
                if eng_ver is not None:
                    _qf_mg.assert_multigpu_engine_version(eng_ver)

        real_path, ext = _det.resolve_detector_path(detector)
        rgb = _validate_images_view(images)
        n_frames, src_h, src_w, _ = (int(d) for d in rgb.shape)
        eff_stride = 1 if n_frames == 1 else stride_i
        if shot_cut_b and n_frames >= 2 * _det.SHOT_CUT_MIN_FRAMES:
            shot_segments = _det._detect_shot_cuts(rgb)
        else:
            shot_segments = [(0, n_frames)]
        sample_indices = sorted(
            {
                idx
                for seg_s, seg_e in shot_segments
                for idx in (*range(seg_s, seg_e, eff_stride), seg_s, seg_e - 1)
            }
        )

        sahi_mode = _det._resolve_sahi_mode()
        active_provider = None
        sahi_ran = False
        eff_min_px = min_px_i
        if ext == ".onnx":
            entry = _det._load_onnx_detector(real_path)
            backend_name = entry["backend"]
            active_provider = entry.get("active_provider")
            try:
                dets, any_kpts = _det._run_onnx_on_frames(entry, rgb, sample_indices, conf_f)
                _enable_dist, run_sahi, eff_min_px = _det._should_enable_distant_recall(
                    dets, sample_indices, src_w, src_h, min_px_i, sahi_mode
                )
                if run_sahi and entry.get("kind") != "cv2_yunet":
                    sahi_indices = _det._filter_sahi_sample_indices(dets, sample_indices, min_px_i, sahi_mode)
                    if sahi_indices:
                        sahi_dets, sahi_kpts = _run_sahi_pass2(entry, rgb, sahi_indices, conf_f)
                        sahi_ran = True
                        if sahi_dets:
                            dets, merged_kpts = _merge_pass1_and_sahi_dets(dets, sahi_dets, src_w, src_h)
                            any_kpts = bool(any_kpts or sahi_kpts or merged_kpts)
            finally:
                _det._soft_empty_comfy_cache()
        else:
            backend_name = "ultralytics_pt"
            dets, any_kpts = _det._run_ultralytics_pt_on_frames(real_path, rgb, sample_indices, conf_f)
            _enable_dist, _run_sahi, eff_min_px = _det._should_enable_distant_recall(
                dets, sample_indices, src_w, src_h, min_px_i, sahi_mode
            )

        track = plan_region_tracks_by_shots(
            detections=dets,
            shot_segments=shot_segments,
            num_frames=n_frames,
            frame_width=src_w,
            frame_height=src_h,
            max_faces=max_faces_i,
            crop_factor=crop_f,
            min_face_px=eff_min_px,
            max_face_ratio=max_ratio_f,
            confidence=conf_f,
            align_face=align_b,
            detector_name=detector,
            backend_name=backend_name,
            detect_stride=eff_stride,
            has_kpts=any_kpts,
            lib=native,
        )
        if isinstance(track.get("meta"), dict):
            if active_provider:
                track["meta"]["provider"] = str(active_provider)
            track["meta"]["sahi_pass2"] = "executed" if sahi_ran else "skipped"
            track["meta"]["eff_min_face_px"] = int(eff_min_px)
            if norm_parallel is not None and norm_parallel.get("devices"):
                track["meta"]["parallel"] = {
                    "devices": list(norm_parallel["devices"]),
                    "strategy": str(norm_parallel.get("strategy", "auto")),
                }
        return (track,)
