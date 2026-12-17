"""Universal video resolution selector (pure Python, zero torch/comfy deps)."""

import math

RESOLUTION_CHOICES = ("320p", "480p", "720p", "768p", "1080p", "2k", "4k")

ASPECT_RATIO_SPECS = {
    "16:9 (Widescreen)": (16, 9),
    "9:16 (Portrait Widescreen)": (9, 16),
    "1:1 (Square)": (1, 1),
    "4:3 (Standard)": (4, 3),
    "3:4 (Portrait Standard)": (3, 4),
    "3:2 (Photo)": (3, 2),
    "2:3 (Portrait Photo)": (2, 3),
    "21:9 (Ultrawide)": (21, 9),
    "9:21 (Portrait Ultrawide)": (9, 21),
}
ASPECT_RATIO_CHOICES = tuple(ASPECT_RATIO_SPECS)

RESOLUTION_TIER_PIXELS = {
    "320p": 576 * 320,
    "480p": 832 * 480,
    "720p": 1280 * 720,
    "768p": 1344 * 768,
    "1080p": 1920 * 1080,
    "2k": 2560 * 1440,
    "4k": 3840 * 2160,
}

OUTPUT_MULTIPLE = 64
MIN_OUTPUT_DIM = 128
STAGE1_MULTIPLE = 32
UPSCALE_RATIO_MIN = 1.0
UPSCALE_RATIO_MAX = 4.0
UPSCALE_RATIO_DEFAULT = 2.0
UPSCALE_RATIO_STEP = 0.05
UPSCALE_METHOD_CHOICES = ("nearest-exact", "bilinear", "area", "bicubic", "bislerp")
UPSCALE_METHOD_DEFAULT = "nearest-exact"


def validate_upscale_method(upscale_method):
    """Validate latent-space upscale algorithm against ComfyUI LatentUpscaleBy.upscale_methods."""
    if not isinstance(upscale_method, str) or upscale_method not in UPSCALE_METHOD_CHOICES:
        raise ValueError(
            f"QuantFuncVideoResolution: upscale_method must be one of {list(UPSCALE_METHOD_CHOICES)}, "
            f"got {upscale_method!r}"
        )
    return upscale_method


def _round_half_up(value):
    return math.floor(value + 0.5)


def _stage1_dim(dim, ratio):
    if abs(ratio - 2.0) < 1e-9:
        return dim // 2
    if abs(ratio - 1.5) < 1e-9:
        return max(STAGE1_MULTIPLE, ((2 * (dim // STAGE1_MULTIPLE) + 1) // 3) * STAGE1_MULTIPLE)
    return max(STAGE1_MULTIPLE, min(dim, _round_half_up((dim / ratio) / float(STAGE1_MULTIPLE)) * STAGE1_MULTIPLE))


def compute_video_resolution(resolution, aspect_ratio, upscale_ratio=UPSCALE_RATIO_DEFAULT):
    """Compute (output_width, output_height, stage1_width, stage1_height) using constant-area scaling."""
    if not isinstance(resolution, str) or resolution not in RESOLUTION_TIER_PIXELS:
        raise ValueError(
            f"QuantFuncVideoResolution: resolution must be one of {list(RESOLUTION_CHOICES)}, got {resolution!r}"
        )
    if not isinstance(aspect_ratio, str) or aspect_ratio not in ASPECT_RATIO_SPECS:
        raise ValueError(
            f"QuantFuncVideoResolution: aspect_ratio must be one of {list(ASPECT_RATIO_CHOICES)}, got {aspect_ratio!r}"
        )
    if isinstance(upscale_ratio, bool) or not isinstance(upscale_ratio, (int, float)):
        raise ValueError(
            f"QuantFuncVideoResolution: upscale_ratio must be a number in [{UPSCALE_RATIO_MIN}, {UPSCALE_RATIO_MAX}], "
            f"got {upscale_ratio!r}"
        )
    try:
        r_scale = float(upscale_ratio)
    except OverflowError as exc:
        raise ValueError(
            f"QuantFuncVideoResolution: upscale_ratio out of range [{UPSCALE_RATIO_MIN}, {UPSCALE_RATIO_MAX}], "
            f"got {upscale_ratio!r}"
        ) from exc
    if not math.isfinite(r_scale) or r_scale < UPSCALE_RATIO_MIN or r_scale > UPSCALE_RATIO_MAX:
        raise ValueError(
            f"QuantFuncVideoResolution: upscale_ratio must be in [{UPSCALE_RATIO_MIN}, {UPSCALE_RATIO_MAX}], "
            f"got {upscale_ratio!r}"
        )

    w_ratio, h_ratio = ASPECT_RATIO_SPECS[aspect_ratio]
    target_pixels = RESOLUTION_TIER_PIXELS[resolution]
    scale = math.sqrt(target_pixels / float(w_ratio * h_ratio))

    output_width = max(MIN_OUTPUT_DIM, _round_half_up(w_ratio * scale / float(OUTPUT_MULTIPLE)) * OUTPUT_MULTIPLE)
    output_height = max(MIN_OUTPUT_DIM, _round_half_up(h_ratio * scale / float(OUTPUT_MULTIPLE)) * OUTPUT_MULTIPLE)

    stage1_width = _stage1_dim(output_width, r_scale)
    stage1_height = _stage1_dim(output_height, r_scale)

    return (int(output_width), int(output_height), int(stage1_width), int(stage1_height))


class QuantFuncVideoResolution:
    """Resolve 320p/480p/720p/768p/1080p/2k/4k, aspect ratio, upscale ratio, and upscale method in one node."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "resolution": (
                    list(RESOLUTION_CHOICES),
                    {
                        "default": "720p",
                        "tooltip": "Target constant-area resolution tier (320p / 480p / 720p / 768p / 1080p / 2k / 4k).",
                    },
                ),
                "aspect_ratio": (
                    list(ASPECT_RATIO_CHOICES),
                    {
                        "default": "16:9 (Widescreen)",
                        "tooltip": "Target output aspect ratio.",
                    },
                ),
            },
            "optional": {
                "upscale_ratio": (
                    "FLOAT",
                    {
                        "default": UPSCALE_RATIO_DEFAULT,
                        "min": UPSCALE_RATIO_MIN,
                        "max": UPSCALE_RATIO_MAX,
                        "step": UPSCALE_RATIO_STEP,
                        "tooltip": (
                            "Stage 1 to final upscale ratio used to derive Stage 1 dimensions "
                            "(2.0 default for 2x spatial upscalers including MiniMax-H3 3D latent upscaler; 1.5 optional)."
                        ),
                    },
                ),
                "upscale_method": (
                    list(UPSCALE_METHOD_CHOICES),
                    {
                        "default": UPSCALE_METHOD_DEFAULT,
                        "tooltip": (
                            "Latent-space upscale algorithm for two-stage workflows "
                            "(wire upscale_method to QuantFunc MiniMax-H3 Latent Upscale or LatentUpscaleBy)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", list(UPSCALE_METHOD_CHOICES))
    RETURN_NAMES = ("stage1_width", "stage1_height", "output_width", "output_height", "upscale_method")
    OUTPUT_TOOLTIPS = (
        "Double-sampling Stage 1 width in pixels (32px-aligned, derived from output_width / upscale_ratio).",
        "Double-sampling Stage 1 height in pixels (32px-aligned, derived from output_height / upscale_ratio).",
        "Final / single-stage / Stage 2 output width in pixels (64px-aligned).",
        "Final / single-stage / Stage 2 output height in pixels (64px-aligned).",
        "Latent-space upscale algorithm selected by upscale_method (wire to QuantFunc MiniMax-H3 Latent Upscale or LatentUpscaleBy).",
    )
    FUNCTION = "resolve"
    CATEGORY = "utilities"
    DESCRIPTION = (
        "Translates a resolution tier (320p / 480p / 720p / 768p / 1080p / 2k / 4k), aspect ratio, "
        "Stage 1->2 upscale ratio, "
        "and latent upscale method into constant-area universal grid-aligned Stage 1 / output pixel dimensions and "
        "upscale method in one node."
    )

    def resolve(
        self,
        resolution="720p",
        aspect_ratio="16:9 (Widescreen)",
        upscale_ratio=UPSCALE_RATIO_DEFAULT,
        upscale_method=UPSCALE_METHOD_DEFAULT,
    ):
        out_w, out_h, s1_w, s1_h = compute_video_resolution(resolution, aspect_ratio, upscale_ratio)
        method = validate_upscale_method(upscale_method)
        return (s1_w, s1_h, out_w, out_h, method)
