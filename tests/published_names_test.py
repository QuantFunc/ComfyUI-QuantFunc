#!/usr/bin/env python3
"""#713 death rule: every transformer file QuantFunc PUBLISHES on ModelScope passes its own preset's file_hints, and
no other preset / arm accepts it.

The Qwen-Image-2.1 hints were written for the internal export names; the files were published later under another
name and every user downloading them was refused by our own loader. Nothing ran the published names through the
check. This test does, with the PRODUCTION predicate (qf_file_hints.name_matches_hints, the one _run_family_load
calls), over the frozen list tests/published_names.json. Refresh that list after every publish:
    python3 tests/refresh_published_names.py            (--check: exit 1 when ModelScope drifted from the list)
A new repo (UNCLASSIFIED) or a new file without a preset assignment turns this test RED until a person assigns it.
A repo classified 'retiring: <why>' belongs to a family being removed from the release: each of its files is checked as
native while its assigned preset is still in this tree, and as none (refused by every preset) once the preset is gone, so
the test holds on both sides of the removal and never leaves a file unchecked.

RED control (the accept check must be able to fail): the pre-#713 QI-2.1 hints refuse the published QI names.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
sys.path.insert(0, PLUGIN)
from qf_file_hints import name_matches_hints  # noqa: E402  (production predicate)

# The QI-2.1 hints as shipped before #713 (d36dc49) — frozen here only as the RED control.
PRE_713_QI21_HINTS = ["*qwen-image-2.1*quantfunc*int4*", "*qwen_image_2.1*quantfunc*int4*", "*qwen-image-2.1*quantfunc*"]

bad = 0


def check(name, ok, detail=""):
    global bad
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {'' if ok else detail}")
    bad += 0 if ok else 1


def _preset_excludes(manifest, arm):
    efh = manifest.get("exclude_file_hints")
    if isinstance(efh, dict):
        return list(efh.get(arm) or [])
    if isinstance(efh, list):
        return list(efh)
    return []


def main():
    presets = {}
    excludes = {}
    for f in glob.glob(os.path.join(PLUGIN, "configs", "*", "qf_native.json")):
        pname = os.path.basename(os.path.dirname(f))
        mf = json.load(open(f, encoding="utf-8"))
        presets[pname] = mf.get("file_hints") or {}
        excludes[pname] = {arm: _preset_excludes(mf, arm) for arm in presets[pname]}
    slots = [(p, a, pats, excludes[p].get(a, [])) for p, h in presets.items() for a, pats in h.items()]
    listing = json.load(open(os.path.join(HERE, "published_names.json"), encoding="utf-8"))
    check("frozen list has repos", bool(listing.get("repos")))
    n_native = 0
    for repo, r in sorted(listing["repos"].items()):
        loader = r.get("loader", "")
        check(f"{repo}: classified (native | none: <why> | retiring: <why>)",
              loader == "native" or loader.startswith(("none:", "retiring:")), f"-> {loader!r}")
        for path, a in sorted(r.get("files", {}).items()):
            name = os.path.basename(path)
            accepted_by = [f"{p}:{arm}" for p, arm, pats, excl in slots if name_matches_hints(name, pats, exclude=excl)]
            mode = loader
            if loader.startswith("retiring:"):   # the TREE decides: preset still here -> native, removed -> none
                mode = "native" if a.get("preset") in presets else "none: preset removed"
                print(f"[RETIRING] {repo}/{name}: checked as {mode.split(':')[0]}")
            if mode != "native":
                check(f"{repo}/{name}: refused by every native preset", not accepted_by, f"-> accepted by {accepted_by}")
                continue
            n_native += 1
            want = f"{a.get('preset')}:{a.get('arm')}"
            if not (a.get("preset") and a.get("arm")):
                check(f"{repo}/{name}: assigned to a preset + arm", False, "-> unassigned; set it in published_names.json")
                continue
            check(f"{repo}/{name}: preset {want} exists with hints", bool(presets.get(a["preset"], {}).get(a["arm"])),
                  f"-> presets {sorted(presets)}")
            check(f"{repo}/{name}: accepted by {want} and by nothing else", accepted_by == [want], f"-> accepted by {accepted_by}")
    check("at least one native published file", n_native > 0)

    qi = [os.path.basename(p) for p in listing["repos"].get("Qwen-Image-2.1-4bit", {}).get("files", {})]
    check("RED control: QI-2.1 files are in the list", bool(qi))
    for name in qi:
        check(f"RED control: pre-#713 QI-2.1 hints refuse {name}", not name_matches_hints(name, PRE_713_QI21_HINTS))

    ltx = presets["ltx2-2.5-22b"]["transformer1"]
    official = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
    check("official distilled INT8-convrot admitted only by LTX preset",
          [f"{p}:{a}" for p, a, pats, excl in slots if name_matches_hints(official, pats, exclude=excl)] ==
          ["ltx2-2.5-22b:transformer1"])
    for unsupported in (official.replace("distilled", "dev"), official.replace("2.5", "2.3"),
                        official.replace("int8-convrot", "fp8"), "unrelated-int8-convrot.safetensors",
                        "ltx-2.5-22b-dev-transformer-mixed.safetensors",
                        "ltx-2.5-22b-dev-transformer-w4a8.safetensors",
                        "ltx-2.5-22b-dev-transformer-a8w4.safetensors",
                        "ltx-2.5-22b-dev-transformer-nvfp4.safetensors",
                        "ltx-2.5-22b-distilled-connectors-comfy-int8-convrot.safetensors",
                        "ltx-2.5-22b-distilled-lora-nvfp4.safetensors"):
        check(f"unsupported filename remains refused by LTX preset: {unsupported}",
              not name_matches_hints(unsupported, ltx))

    # M06 in-test mutation self-check: removing *distilled* from LTX's convrot pattern must fail the dev guard.
    m06_mutated_ltx = [
        "*ltx*2.5*convrot*" if p == "*ltx*2.5*distilled*transformer*convrot*" else p
        for p in ltx
    ]
    check("M06 mutation self-check: dropping *distilled* wrongly admits dev INT8-convrot",
          m06_mutated_ltx != ltx and name_matches_hints(official.replace("distilled", "dev"), m06_mutated_ltx))

    # Pre-existing hints before adding ConvRot / W4A8 / A8W4 / mixed / NVFP4 support;
    # every pattern outside this frozen baseline MUST have a unique non-redundant witness below.
    pre_format_hints = {
        "krea2-turbo-int4": {"*krea2*quantfunc*int4*", "*krea*turbo*quantfunc*", "*krea2*quantfunc*"},
        "ltx2-2.5-22b": {
            "*ltx*2.5*quantfunc*4bit*",
            "*ltx*2.5*quantfunc*int4*",
            "*ltx25*quantfunc*",
            "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
            "ltx-2.5-22b-distilled-transformer-bf16.safetensors",
            "ltx-2.5-22b-dev-transformer-bf16.safetensors",
        },
        "minimax-h3-fl2va": {"*minimax*h3*quantfunc*", "*h3*quantfunc*int4*", "*mmh3*quantfunc*"},
        "qwen-image-2.1-int4": {
            "*qwen-image-2.1*quantfunc*int4*",
            "*qwen_image_2.1*quantfunc*int4*",
            "*qwen-image-2.1*quantfunc*",
            "*qwen_image_21*quantfunc*int4*",
        },
    }

    # Exact 1-to-1 non-redundant positive witnesses for every newly added pattern across all 4 presets.
    pattern_witnesses = [
        # krea2-turbo-int4 (15)
        ("krea2-turbo-int4", "*krea2*convrot*", "krea2_turbo_int8_convrot.safetensors"),
        ("krea2-turbo-int4", "*krea2*mixed*", "krea2_turbo_mixed.safetensors"),
        ("krea2-turbo-int4", "*krea2*w4a8*", "krea2_turbo_w4a8.safetensors"),
        ("krea2-turbo-int4", "*krea2*a8w4*", "krea2_turbo_a8w4.safetensors"),
        ("krea2-turbo-int4", "*krea2*nvfp4*", "krea2_turbo_nvfp4.safetensors"),
        ("krea2-turbo-int4", "*krea-2*convrot*", "krea-2-turbo-int8-convrot.safetensors"),
        ("krea2-turbo-int4", "*krea-2*mixed*", "krea-2-turbo-mixed.safetensors"),
        ("krea2-turbo-int4", "*krea-2*w4a8*", "krea-2-turbo-w4a8.safetensors"),
        ("krea2-turbo-int4", "*krea-2*a8w4*", "krea-2-turbo-a8w4.safetensors"),
        ("krea2-turbo-int4", "*krea-2*nvfp4*", "krea-2-turbo-nvfp4.safetensors"),
        ("krea2-turbo-int4", "*krea_2*convrot*", "krea_2_turbo_int8_convrot.safetensors"),
        ("krea2-turbo-int4", "*krea_2*mixed*", "krea_2_turbo_mixed.safetensors"),
        ("krea2-turbo-int4", "*krea_2*w4a8*", "krea_2_turbo_w4a8.safetensors"),
        ("krea2-turbo-int4", "*krea_2*a8w4*", "krea_2_turbo_a8w4.safetensors"),
        ("krea2-turbo-int4", "*krea_2*nvfp4*", "krea_2_turbo_nvfp4.safetensors"),
        # ltx2-2.5-22b (10)
        ("ltx2-2.5-22b", "*ltx*2.5*quantfunc*nvfp4*",
         "ltx-2.5-22b-distilled-quantfunc-nvfp4.safetensors"),
        ("ltx2-2.5-22b", "*ltx*2.5*distilled*transformer*convrot*",
         "ltx-2.5-22b-distilled-transformer-int8-convrot.safetensors"),
        ("ltx2-2.5-22b", "*ltx*2.5*distilled*transformer*mixed*",
         "ltx-2.5-22b-distilled-transformer-mixed.safetensors"),
        ("ltx2-2.5-22b", "*ltx*2.5*distilled*transformer*w4a8*",
         "ltx-2.5-22b-distilled-transformer-w4a8.safetensors"),
        ("ltx2-2.5-22b", "*ltx*2.5*distilled*transformer*a8w4*",
         "ltx-2.5-22b-distilled-transformer-a8w4.safetensors"),
        ("ltx2-2.5-22b", "*ltx*2.5*distilled*transformer*nvfp4*",
         "ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"),
        ("ltx2-2.5-22b", "*ltx25*distilled*transformer*convrot*",
         "ltx25_distilled_transformer_int8_convrot.safetensors"),
        ("ltx2-2.5-22b", "*ltx25*distilled*transformer*mixed*",
         "ltx25_distilled_transformer_mixed.safetensors"),
        ("ltx2-2.5-22b", "*ltx25*distilled*transformer*w4a8*",
         "ltx25_distilled_transformer_w4a8.safetensors"),
        ("ltx2-2.5-22b", "*ltx25*distilled*transformer*a8w4*",
         "ltx25_distilled_transformer_a8w4.safetensors"),
        ("ltx2-2.5-22b", "*ltx25*distilled*transformer*nvfp4*",
         "ltx25_distilled_transformer_nvfp4.safetensors"),
        # minimax-h3-fl2va (20)
        ("minimax-h3-fl2va", "*minimax*h3*fl2va*convrot*", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        ("minimax-h3-fl2va", "*minimax*h3*ref2va*convrot*", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
        ("minimax-h3-fl2va", "*minimax*h3*fl2va*mixed*", "minimax_h3_fl2va_pruned_mixed.safetensors"),
        ("minimax-h3-fl2va", "*minimax*h3*ref2va*mixed*", "minimax_h3_ref2va_pruned_mixed.safetensors"),
        ("minimax-h3-fl2va", "*minimax*h3*fl2va*w4a8*", "minimax_h3_fl2va_w4a8.safetensors"),
        ("minimax-h3-fl2va", "*minimax*h3*ref2va*w4a8*", "minimax_h3_ref2va_w4a8.safetensors"),
        ("minimax-h3-fl2va", "*minimax*h3*fl2va*a8w4*", "minimax_h3_fl2va_a8w4.safetensors"),
        ("minimax-h3-fl2va", "*minimax*h3*ref2va*a8w4*", "minimax_h3_ref2va_a8w4.safetensors"),
        ("minimax-h3-fl2va", "*minimax*h3*fl2va*nvfp4*", "minimax_h3_fl2va_pruned_nvfp4.safetensors"),
        ("minimax-h3-fl2va", "*minimax*h3*ref2va*nvfp4*", "minimax_h3_ref2va_pruned_nvfp4.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*fl2va*convrot*", "mmh3_fl2va_int8_convrot.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*ref2va*convrot*", "mmh3_ref2va_int8_convrot.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*fl2va*mixed*", "mmh3_fl2va_mixed.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*ref2va*mixed*", "mmh3_ref2va_mixed.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*fl2va*w4a8*", "mmh3_fl2va_w4a8.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*ref2va*w4a8*", "mmh3_ref2va_w4a8.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*fl2va*a8w4*", "mmh3_fl2va_a8w4.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*ref2va*a8w4*", "mmh3_ref2va_a8w4.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*fl2va*nvfp4*", "mmh3_fl2va_nvfp4.safetensors"),
        ("minimax-h3-fl2va", "*mmh3*ref2va*nvfp4*", "mmh3_ref2va_nvfp4.safetensors"),
        # qwen-image-2.1-int4 (20)
        ("qwen-image-2.1-int4", "*qwen*image*2.1*convrot*", "qwen_image_2.1_int8_convrot.safetensors"),
        ("qwen-image-2.1-int4", "*qwen*image*2.1*w4a8*", "qwen_image_2.1_w4a8.safetensors"),
        ("qwen-image-2.1-int4", "*qwen*image*2.1*a8w4*", "qwen_image_2.1_a8w4.safetensors"),
        ("qwen-image-2.1-int4", "*qwen*image*2.1*mixed*", "qwen_image_2.1_mixed.safetensors"),
        ("qwen-image-2.1-int4", "*qwen*image*2.1*nvfp4*", "qwen_image_2.1_nvfp4.safetensors"),
        ("qwen-image-2.1-int4", "*qwenimage21*convrot*", "qwenImage21_int8_convrot.safetensors"),
        ("qwen-image-2.1-int4", "*qwenimage21*w4a8*", "qwenImage21INT8INT4_int4W4A8.safetensors"),
        ("qwen-image-2.1-int4", "*qwenimage21*a8w4*", "qwenImage21_a8w4.safetensors"),
        ("qwen-image-2.1-int4", "*qwenimage21*mixed*", "qwenImage21_mixed.safetensors"),
        ("qwen-image-2.1-int4", "*qwenimage21*nvfp4*", "qwenImage21_nvfp4.safetensors"),
        ("qwen-image-2.1-int4", "*qwen_image_21*convrot*", "qwen_image_21_int8_convrot.safetensors"),
        ("qwen-image-2.1-int4", "*qwen_image_21*w4a8*", "qwen_image_21_w4a8.safetensors"),
        ("qwen-image-2.1-int4", "*qwen_image_21*a8w4*", "qwen_image_21_a8w4.safetensors"),
        ("qwen-image-2.1-int4", "*qwen_image_21*mixed*", "qwen_image_21_mixed.safetensors"),
        ("qwen-image-2.1-int4", "*qwen_image_21*nvfp4*", "qwen_image_21_nvfp4.safetensors"),
        ("qwen-image-2.1-int4", "*qwen-image-21*convrot*", "qwen-image-21-int8-convrot.safetensors"),
        ("qwen-image-2.1-int4", "*qwen-image-21*w4a8*", "qwen-image-21-w4a8.safetensors"),
        ("qwen-image-2.1-int4", "*qwen-image-21*a8w4*", "qwen-image-21-a8w4.safetensors"),
        ("qwen-image-2.1-int4", "*qwen-image-21*mixed*", "qwen-image-21-mixed.safetensors"),
        ("qwen-image-2.1-int4", "*qwen-image-21*nvfp4*", "qwen-image-21-nvfp4.safetensors"),
        # minimax-h3-image (12)
        ("minimax-h3-image", "*minimax*h3*image*quantfunc*", "minimax_h3_image_6step_quantfunc_int4.safetensors"),
        ("minimax-h3-image", "*minimax*h3*image*convrot*", "minimax_h3_image_pruned_int8_convrot.safetensors"),
        ("minimax-h3-image", "*minimax*h3*image*w4a8*", "minimax_h3_image_pruned_w4a8.safetensors"),
        ("minimax-h3-image", "*minimax*h3*image*a8w4*", "minimax_h3_image_pruned_a8w4.safetensors"),
        ("minimax-h3-image", "*minimax*h3*image*mixed*", "minimax_h3_image_pruned_mixed.safetensors"),
        ("minimax-h3-image", "*mmh3*image*convrot*", "mmh3_image_int8_convrot.safetensors"),
        ("minimax-h3-image", "*mmh3*image*w4a8*", "mmh3_image_w4a8.safetensors"),
        ("minimax-h3-image", "*mmh3*image*a8w4*", "mmh3_image_a8w4.safetensors"),
        ("minimax-h3-image", "*mmh3*image*mixed*", "mmh3_image_mixed.safetensors"),
        ("minimax-h3-image", "*h3img*convrot*", "h3img_int8_convrot.safetensors"),
        ("minimax-h3-image", "*h3img*w4a8*", "h3img_w4a8.safetensors"),
        ("minimax-h3-image", "*h3img*a8w4*", "h3img_a8w4.safetensors"),
        ("minimax-h3-image", "*h3img*mixed*", "h3img_mixed.safetensors"),
        # moss-image (10)
        ("moss-image", "*moss*image*convrot*", "moss_image_sft_int8_convrot.safetensors"),
        ("moss-image", "*moss*image*w4a8*", "moss_image_sft_W4A8.safetensors"),
        ("moss-image", "*moss*image*a8w4*", "moss_image_sft_a8w4.safetensors"),
        ("moss-image", "*moss*image*mixed*", "moss_image_sft_mixed.safetensors"),
        ("moss-image", "*moss*image*quantfunc*", "moss_image_quantfunc_r128.safetensors"),
        ("moss-image", "*moss*img*convrot*", "moss_img_int8_convrot.safetensors"),
        ("moss-image", "*moss*img*w4a8*", "moss_img_w4a8.safetensors"),
        ("moss-image", "*moss*img*a8w4*", "moss_img_a8w4.safetensors"),
        ("moss-image", "*moss*img*mixed*", "moss_img_mixed.safetensors"),
        ("moss-image", "*moss*img*quantfunc*", "moss_img_quantfunc_r128.safetensors"),
        # flux2 (15)
        ("flux2", "*flux2*convrot*", "flux2_dev_int8_convrot.safetensors"),
        ("flux2", "*flux2*a8w4*", "flux2_dev_a8w4.safetensors"),
        ("flux2", "*flux2*mixed*", "flux2_dev_mixed.safetensors"),
        ("flux2", "*flux2*quantfunc*", "flux2_dev_quantfunc.safetensors"),
        ("flux2", "*flux2*nvfp4*", "flux2_dev_nvfp4.safetensors"),
        ("flux2", "*flux-2*convrot*", "flux-2-klein-int8-convrot.safetensors"),
        ("flux2", "*flux-2*a8w4*", "flux-2-klein-a8w4.safetensors"),
        ("flux2", "*flux-2*mixed*", "flux-2-klein-mixed.safetensors"),
        ("flux2", "*flux-2*quantfunc*", "flux-2-klein-quantfunc.safetensors"),
        ("flux2", "*flux-2*nvfp4*", "flux-2-klein-nvfp4.safetensors"),
        ("flux2", "*flux_2*convrot*", "flux_2_klein_int8_convrot.safetensors"),
        ("flux2", "*flux_2*a8w4*", "flux_2_klein_a8w4.safetensors"),
        ("flux2", "*flux_2*mixed*", "flux_2_klein_mixed.safetensors"),
        ("flux2", "*flux_2*quantfunc*", "flux_2_klein_quantfunc.safetensors"),
        ("flux2", "*flux_2*nvfp4*", "flux_2_klein_nvfp4.safetensors"),
        # flux3 (15)
        ("flux3", "*flux3*convrot*", "flux3_image_int8_convrot.safetensors"),
        ("flux3", "*flux3*a8w4*", "flux3_image_a8w4.safetensors"),
        ("flux3", "*flux3*mixed*", "flux3_image_mixed.safetensors"),
        ("flux3", "*flux3*quantfunc*", "flux3_image_quantfunc.safetensors"),
        ("flux3", "*flux3*nvfp4*", "flux3_image_nvfp4.safetensors"),
        ("flux3", "*flux-3*convrot*", "flux-3-image-int8-convrot.safetensors"),
        ("flux3", "*flux-3*a8w4*", "flux-3-image-a8w4.safetensors"),
        ("flux3", "*flux-3*mixed*", "flux-3-image-mixed.safetensors"),
        ("flux3", "*flux-3*quantfunc*", "flux-3-image-quantfunc.safetensors"),
        ("flux3", "*flux-3*nvfp4*", "flux-3-image-nvfp4.safetensors"),
        ("flux3", "*flux_3*convrot*", "flux_3_image_int8_convrot.safetensors"),
        ("flux3", "*flux_3*a8w4*", "flux_3_image_a8w4.safetensors"),
        ("flux3", "*flux_3*mixed*", "flux_3_image_mixed.safetensors"),
        ("flux3", "*flux_3*quantfunc*", "flux_3_image_quantfunc.safetensors"),
        ("flux3", "*flux_3*nvfp4*", "flux_3_image_nvfp4.safetensors"),
        # qwen-image (25)
        ("qwen-image", "*qwen*image*2512*convrot*", "qwen_image_2512_int8_convrot.safetensors"),
        ("qwen-image", "*qwen*image*2512*a8w4*", "qwen_image_2512_a8w4.safetensors"),
        ("qwen-image", "*qwen*image*2512*mixed*", "qwen_image_2512_mixed.safetensors"),
        ("qwen-image", "*qwen*image*2512*nvfp4*", "qwen_image_2512_nvfp4.safetensors"),
        ("qwen-image", "*qwen*image*2512*quantfunc*", "qwen_image_2512_quantfunc.safetensors"),
        ("qwen-image", "*qwen*image*2511*convrot*", "qwen_image_2511_int8_convrot.safetensors"),
        ("qwen-image", "*qwen*image*2511*a8w4*", "qwen_image_2511_a8w4.safetensors"),
        ("qwen-image", "*qwen*image*2511*mixed*", "qwen_image_2511_mixed.safetensors"),
        ("qwen-image", "*qwen*image*2511*nvfp4*", "qwen_image_2511_nvfp4.safetensors"),
        ("qwen-image", "*qwen*image*2511*quantfunc*", "qwen_image_2511_quantfunc.safetensors"),
        ("qwen-image", "*qwen*image*2509*convrot*", "qwen_image_2509_int8_convrot.safetensors"),
        ("qwen-image", "*qwen*image*2509*a8w4*", "qwen_image_2509_a8w4.safetensors"),
        ("qwen-image", "*qwen*image*2509*mixed*", "qwen_image_2509_mixed.safetensors"),
        ("qwen-image", "*qwen*image*2509*nvfp4*", "qwen_image_2509_nvfp4.safetensors"),
        ("qwen-image", "*qwen*image*2509*quantfunc*", "qwen_image_2509_quantfunc.safetensors"),
        ("qwen-image", "*qwen*image*edit*convrot*", "qwen_image_edit_int8_convrot.safetensors"),
        ("qwen-image", "*qwen*image*edit*a8w4*", "qwen_image_edit_a8w4.safetensors"),
        ("qwen-image", "*qwen*image*edit*mixed*", "qwen_image_edit_mixed.safetensors"),
        ("qwen-image", "*qwen*image*edit*nvfp4*", "qwen_image_edit_nvfp4.safetensors"),
        ("qwen-image", "*qwen*image*edit*quantfunc*", "qwen_image_edit_quantfunc.safetensors"),
        ("qwen-image", "*qwen*image*layered*convrot*", "qwen_image_layered_int8_convrot.safetensors"),
        ("qwen-image", "*qwen*image*layered*a8w4*", "qwen_image_layered_a8w4.safetensors"),
        ("qwen-image", "*qwen*image*layered*mixed*", "qwen_image_layered_mixed.safetensors"),
        ("qwen-image", "*qwen*image*layered*nvfp4*", "qwen_image_layered_nvfp4.safetensors"),
        ("qwen-image", "*qwen*image*layered*quantfunc*", "qwen_image_layered_quantfunc.safetensors"),
        # wan-2.2 (12)
        ("wan-2.2", "*wan*2.2*convrot*", "wan_2.2_t2v_int8_convrot.safetensors"),
        ("wan-2.2", "*wan*2.2*a8w4*", "wan_2.2_t2v_a8w4.safetensors"),
        ("wan-2.2", "*wan*2.2*mixed*", "wan_2.2_t2v_mixed.safetensors"),
        ("wan-2.2", "*wan*2.2*nvfp4*", "wan_2.2_t2v_nvfp4.safetensors"),
        ("wan-2.2", "*wan2.2*quantfunc*", "wan2.2_t2v_quantfunc.safetensors"),
        ("wan-2.2", "*wan_2.2*quantfunc*", "wan_2.2_t2v_quantfunc.safetensors"),
        ("wan-2.2", "*wan-2.2*quantfunc*", "wan-2.2-t2v-quantfunc.safetensors"),
        ("wan-2.2", "*wan22*convrot*", "wan22_t2v_int8_convrot.safetensors"),
        ("wan-2.2", "*wan22*a8w4*", "wan22_t2v_a8w4.safetensors"),
        ("wan-2.2", "*wan22*mixed*", "wan22_t2v_mixed.safetensors"),
        ("wan-2.2", "*wan22*nvfp4*", "wan22_t2v_nvfp4.safetensors"),
        ("wan-2.2", "*wan22*quantfunc*", "wan22_t2v_quantfunc.safetensors"),
        # ideogram-4.6-dev (10)
        ("ideogram-4.6-dev", "*ideogram*4.6*convrot*", "ideogram_4.6_dev_int8_convrot.safetensors"),
        ("ideogram-4.6-dev", "*ideogram*4.6*a8w4*", "ideogram_4.6_dev_a8w4.safetensors"),
        ("ideogram-4.6-dev", "*ideogram*4.6*mixed*", "ideogram_4.6_dev_mixed.safetensors"),
        ("ideogram-4.6-dev", "*ideogram*4.6*quantfunc*", "ideogram_4.6_dev_quantfunc.safetensors"),
        ("ideogram-4.6-dev", "*ideogram*4.6*nvfp4*", "ideogram_4.6_dev_nvfp4.safetensors"),
        ("ideogram-4.6-dev", "*ideogram*46*convrot*", "ideogram_46_dev_int8_convrot.safetensors"),
        ("ideogram-4.6-dev", "*ideogram*46*a8w4*", "ideogram_46_dev_a8w4.safetensors"),
        ("ideogram-4.6-dev", "*ideogram*46*mixed*", "ideogram_46_dev_mixed.safetensors"),
        ("ideogram-4.6-dev", "*ideogram*46*quantfunc*", "ideogram_46_dev_quantfunc.safetensors"),
        ("ideogram-4.6-dev", "*ideogram*46*nvfp4*", "ideogram_46_dev_nvfp4.safetensors"),
        # z-image (15)
        ("z-image", "*z-image*convrot*", "z-image-turbo-int8-convrot.safetensors"),
        ("z-image", "*z-image*a8w4*", "z-image-turbo-a8w4.safetensors"),
        ("z-image", "*z-image*mixed*", "z-image-turbo-mixed.safetensors"),
        ("z-image", "*z-image*quantfunc*", "z-image-turbo-quantfunc.safetensors"),
        ("z-image", "*z-image*nvfp4*", "z-image-turbo-nvfp4.safetensors"),
        ("z-image", "*z_image*convrot*", "z_image_turbo_int8_convrot.safetensors"),
        ("z-image", "*z_image*a8w4*", "z_image_turbo_a8w4.safetensors"),
        ("z-image", "*z_image*mixed*", "z_image_turbo_mixed.safetensors"),
        ("z-image", "*z_image*quantfunc*", "z_image_turbo_quantfunc.safetensors"),
        ("z-image", "*z_image*nvfp4*", "z_image_turbo_nvfp4.safetensors"),
        ("z-image", "*zimage*convrot*", "zimage_turbo_int8_convrot.safetensors"),
        ("z-image", "*zimage*a8w4*", "zimage_turbo_a8w4.safetensors"),
        ("z-image", "*zimage*mixed*", "zimage_turbo_mixed.safetensors"),
        ("z-image", "*zimage*quantfunc*", "zimage_turbo_quantfunc.safetensors"),
        ("z-image", "*zimage*nvfp4*", "zimage_turbo_nvfp4.safetensors"),
        # fibo2 (18: distinct int8 vs convrot witnesses for strict 1-to-1 ablation)
        ("fibo2", "*fibo2*int8*", "fibo2_dev_int8.safetensors"),
        ("fibo2", "*fibo2*convrot*", "fibo2_dev_convrot.safetensors"),
        ("fibo2", "*fibo2*a8w4*", "fibo2_dev_a8w4.safetensors"),
        ("fibo2", "*fibo2*mixed*", "fibo2_dev_mixed.safetensors"),
        ("fibo2", "*fibo2*quantfunc*", "fibo2_dev_quantfunc.safetensors"),
        ("fibo2", "*fibo2*nvfp4*", "fibo2_dev_nvfp4.safetensors"),
        ("fibo2", "*fibo-2*int8*", "fibo-2-dev-int8.safetensors"),
        ("fibo2", "*fibo-2*convrot*", "fibo-2-dev-convrot.safetensors"),
        ("fibo2", "*fibo-2*a8w4*", "fibo-2-dev-a8w4.safetensors"),
        ("fibo2", "*fibo-2*mixed*", "fibo-2-dev-mixed.safetensors"),
        ("fibo2", "*fibo-2*quantfunc*", "fibo-2-dev-quantfunc.safetensors"),
        ("fibo2", "*fibo-2*nvfp4*", "fibo-2-dev-nvfp4.safetensors"),
        ("fibo2", "*fibo_2*int8*", "fibo_2_dev_int8.safetensors"),
        ("fibo2", "*fibo_2*convrot*", "fibo_2_dev_convrot.safetensors"),
        ("fibo2", "*fibo_2*a8w4*", "fibo_2_dev_a8w4.safetensors"),
        ("fibo2", "*fibo_2*mixed*", "fibo_2_dev_mixed.safetensors"),
        ("fibo2", "*fibo_2*quantfunc*", "fibo_2_dev_quantfunc.safetensors"),
        ("fibo2", "*fibo_2*nvfp4*", "fibo_2_dev_nvfp4.safetensors"),
        # moss-image Phase 1 patterns (3)
        ("moss-image", "*moss*4step*int4*", "moss_4step_v2_planA_int4.safetensors"),
        ("moss-image", "*moss*4step*nvfp4*", "moss_4step_v2_planA_nvfp4.safetensors"),
        ("moss-image", "*moss*edit*quantfunc*", "moss_edit_quantfunc.safetensors"),
        # pssr (1)
        ("pssr", "*pssr*", "pssr_base_30l_bf16.safetensors"),
        # seedvr2 (4: strict 1-to-1 ablation — do not combine 'ema' and '3b' in one witness)
        ("seedvr2", "*seedvr2*3b*", "seedvr2_3b_int8.safetensors"),
        ("seedvr2", "*seedvr2*7b*", "seedvr2_7b_int8.safetensors"),
        ("seedvr2", "*seedvr2*ema*", "seedvr2_ema_fp16.safetensors"),
        ("seedvr2", "*seedvr2*sharp*", "seedvr2_sharp_fp16.safetensors"),
        # relayvsr (3)
        ("relayvsr", "*relayvsr*x2*", "relayvsr_x2_int8.safetensors"),
        ("relayvsr", "*relayvsr*x4*", "relayvsr_x4_int8.safetensors"),
        ("relayvsr", "*relay_vsr*", "relay_vsr_5b.safetensors"),
        # flashvsr (2)
        ("flashvsr", "*flashvsr*", "flashvsr_1.3b.safetensors"),
        ("flashvsr", "*flash_vsr*", "flash_vsr_1.3b.safetensors"),
        # scail2 (5)
        ("scail2", "*scail*2*convrot*", "wan2.1_14B_SCAIL_2_int8_convrot.safetensors"),
        ("scail2", "*scail*2*fp8*", "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors"),
        ("scail2", "*scail*2*fp16*", "wan2.1_14B_SCAIL_2_fp16.safetensors"),
        ("scail2", "*scail*2*nvfp4*", "scail2_14b_nvfp4.safetensors"),
        ("scail2", "*scail*2*quantfunc*", "scail2_14b_quantfunc_int4.safetensors"),
        # kandinsky_imagesr (3)
        ("kandinsky_imagesr", "*kandinsky*imagesr*", "kandinsky_imagesr_2_base_4b.safetensors"),
        ("kandinsky_imagesr", "*kandinsky*image_sr*", "kandinsky_image_sr_2_flash_2b.safetensors"),
        ("kandinsky_imagesr", "*kandinsky*image-sr*", "kandinsky-image-sr-2-base.safetensors"),
        # kandinsky_vsr (3)
        ("kandinsky_vsr", "*kandinsky*vsr*", "kandinsky_6_vsr_2_distilled.safetensors"),
        ("kandinsky_vsr", "*kandinsky*video_sr*", "kandinsky_6_video_sr_2.safetensors"),
        ("kandinsky_vsr", "*kandinsky*video-sr*", "kandinsky-6-video-sr-2.safetensors"),
    ]
    all_preset_names = sorted(presets)
    actual_added = {
        (p, pat)
        for p in all_preset_names
        for pat in presets[p]["transformer1"]
        if pat not in pre_format_hints.get(p, set())
    }
    witness_pairs = {(p, pat) for p, pat, _ in pattern_witnesses}
    check("every newly added pattern has a 1-to-1 witness and no stale witness entries exist",
          actual_added == witness_pairs,
          f"missing={sorted(actual_added - witness_pairs)} extra={sorted(witness_pairs - actual_added)}")

    for want_preset, pat, fname in pattern_witnesses:
        want = f"{want_preset}:transformer1"
        accepted = [f"{p}:{a}" for p, a, pats, excl in slots if name_matches_hints(fname, pats, exclude=excl)]
        check(f"witness accepted solely by {want}: {fname}", accepted == [want], f"-> {accepted}")
        accepted_dir = [f"{p}:{a}" for p, a, pats, excl in slots
                        if name_matches_hints(f"/models/diffusion_models/{fname}", pats, exclude=excl)]
        check(f"basename-only matching holds: {fname}", accepted_dir == [want], f"-> {accepted_dir}")
        for other in all_preset_names:
            if other != want_preset:
                check(f"cross-family mismatch refused ({other} refuses {fname})",
                      not name_matches_hints(fname, presets[other]["transformer1"], exclude=excludes[other].get("transformer1", [])))
        # Ablation self-check: removing this single pattern MUST drop its witness.
        ablated = [x for x in presets[want_preset]["transformer1"] if x != pat]
        check(f"ablation self-check: removing {pat!r} rejects {fname}",
              len(ablated) == len(presets[want_preset]["transformer1"]) - 1
              and not name_matches_hints(fname, ablated, exclude=excludes[want_preset].get("transformer1", [])))

    # Additional real / multi-token checkpoint names (all .safetensors witnesses).
    extra_official_cases = [
        ("MiniMax_H3_FL2VA_pruned_mixed_int4_int8_convrot.safetensors", "minimax-h3-fl2va"),
        ("minimax_h3_fl2va_convrot_w4a4.safetensors", "minimax-h3-fl2va"),
        ("minimax_h3_ref2va_convrot_w4a4.safetensors", "minimax-h3-fl2va"),
        ("krea2_turbo_convrot_w4a4.safetensors", "krea2-turbo-int4"),
        ("krea-2-turbo-convrot-w4a4.safetensors", "krea2-turbo-int4"),
        ("krea_2_turbo_convrot_w4a4.safetensors", "krea2-turbo-int4"),
        ("mmh3_fl2va_convrot_w4a4.safetensors", "minimax-h3-fl2va"),
        ("mmh3_ref2va_convrot_w4a4.safetensors", "minimax-h3-fl2va"),
        ("ltx-2.5-22b-distilled-transformer-comfy-mixed-int4-int8.safetensors", "ltx2-2.5-22b"),
        ("ltx-2.5-22b-distilled-transformer-convrot-w4a4.safetensors", "ltx2-2.5-22b"),
        ("ltx25_distilled_transformer_convrot_w4a4.safetensors", "ltx2-2.5-22b"),
        ("qwen_image_2.1_convrot_w4a4.safetensors", "qwen-image-2.1-int4"),
        ("qwenImage21_convrot_w4a4.safetensors", "qwen-image-2.1-int4"),
        ("qwen_image_21_convrot_w4a4.safetensors", "qwen-image-2.1-int4"),
        ("qwen-image-21-convrot-w4a4.safetensors", "qwen-image-2.1-int4"),
        ("flux-2-klein-base-4b-nvfp4.safetensors", "flux2"),
        ("fibo2_dev_int8_convrot.safetensors", "fibo2"),
        ("fibo2_edit_turbo_int8_convrot.safetensors", "fibo2"),
        ("qwen_image_edit_2511_int8_convrot.safetensors", "qwen-image"),
        ("wan2.2_t2v_high_noise_14B_int8_convrot.safetensors", "wan-2.2"),
        ("moss_edit_4steps_quantfunc_int4.safetensors", "moss-image"),
        ("moss_edit_4steps_quantfunc_nvfp4.safetensors", "moss-image"),
    ]
    for fname, want_preset in extra_official_cases:
        want = f"{want_preset}:transformer1"
        accepted = [f"{p}:{a}" for p, a, pats, excl in slots if name_matches_hints(fname, pats, exclude=excl)]
        check(f"official/multi-token name accepted solely by {want}: {fname}", accepted == [want], f"-> {accepted}")

    check("case-insensitive pattern + filename matching in name_matches_hints",
          name_matches_hints("qwenImage21INT8INT4_int4W4A8.safetensors", ["*QWENIMAGE21*W4A8*"])
          and name_matches_hints("MiniMax_H3_FL2VA_pruned_mixed_int4_int8_convrot.safetensors",
                                 ["*MINIMAX*H3*FL2VA*MIXED*"]))

    refused_by_all = [
        official.replace("distilled", "dev"),
        "ltx-2.5-22b-dev-transformer-mixed.safetensors",
        "ltx-2.5-22b-dev-transformer-w4a8.safetensors",
        "ltx-2.5-22b-dev-transformer-a8w4.safetensors",
        "ltx-2.5-22b-dev-transformer-nvfp4.safetensors",
        "ltx-2.5-22b-distilled-connectors-comfy-int8-convrot.safetensors",
        "ltx-2.5-22b-distilled-lora-nvfp4.safetensors",
        "ltx-2.5-connectors-comfy-int8-convrot.safetensors",
        "qwen_image_edit_2511_r21_w4a8.safetensors",
        "qwen3_32b_20251221_w4a8.safetensors",
        "qwen_2.1_vae_nvfp4.safetensors",
        "qwen_vl_2.1_a8w4.safetensors",
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "minimax_h3_sol_vae_int8_convrot.safetensors",
        "minimax_h3_video_vae_int8_convrot.safetensors",
        "minimax_h3_video_vae_36L_quantfunc_int4.safetensors",
        "minimax_h3_video_vae_36L_quantfunc_nvfp4.safetensors",
        "minimax_h3_fast_vae_24L_quantfunc_int4.safetensors",
        "minimax_h3_fast_vae_24L_quantfunc_nvfp4.safetensors",
        "moss_t2i_vae_quantfunc_int4.safetensors",
        "flux1-krea-dev-v2-nvfp4.safetensors",
        "flux1-krea-dev-2025-w4a8.safetensors",
        "krea_dev_v2_int8_convrot.safetensors",
        "krea2_turbo_fp8_scaled.safetensors",
        "qwen_image_2.1_bf16.safetensors",
        "qwen3.5_9b_w4a8_gptq.safetensors",
        "flux2-vae.safetensors",
        "minimax_h3_image_vae_fp16.safetensors",
        # Adversarial exclude_file_hints regressions across the 7 new presets
        "flux2_vae_int8_convrot.safetensors",
        "flux2_text_encoder_qwen3_convrot.safetensors",
        "flux3_lora_int8_convrot.safetensors",
        "qwen_image_2512_vae_int8_convrot.safetensors",
        "qwen_image_edit_lora_convrot.safetensors",
        "wan2.2_vae_int8_convrot.safetensors",
        "wan2.2_umt5_text_encoder_convrot.safetensors",
        "wan2.2_vace_convrot.safetensors",
        "wan2.1_t2v_14B_convrot.safetensors",
        "ideogram_4.6_vae_convrot.safetensors",
        "ideogram_4.6_lora_convrot.safetensors",
        "ideogram_4.0_convrot.safetensors",
        "z_image_vae_convrot.safetensors",
        "z_image_qwen3_clip_convrot.safetensors",
        "z_image_lumina_convrot.safetensors",
        "fibo2_vae_int8_convrot.safetensors",
        "fibo2_lora_int8.safetensors",
    ]
    for fname in refused_by_all:
        accepted = [f"{p}:{a}" for p, a, pats, excl in slots if name_matches_hints(fname, pats, exclude=excl)]
        check(f"unsupported/non-DiT checkpoint refused by all 13 families: {fname}",
              accepted == [], f"-> accepted by {accepted}")

    for h3_base in ("minimax_h3_fl2va_quantfunc_int4_r64_base.safetensors",
                    "minimax_h3_ref2va_quantfunc_int4_r64_base.safetensors"):
        accepted = [f"{p}:{a}" for p, a, pats, excl in slots if name_matches_hints(h3_base, pats, exclude=excl)]
        check(f"H3 flex r64 base admitted only by minimax-h3-fl2va preset: {h3_base}",
              accepted == ["minimax-h3-fl2va:transformer1"], f"-> accepted by {accepted}")
    for h3_lora in ("flex_fl2av_adapter-qf-bf16.safetensors",
                    "flex_ref2av_adapter-qf-bf16.safetensors"):
        accepted = [f"{p}:{a}" for p, a, pats, excl in slots if name_matches_hints(h3_lora, pats, exclude=excl)]
        check(f"H3 flex LoRA refused by all native transformer presets: {h3_lora}",
              accepted == [], f"-> accepted by {accepted}")

    # M-C5 mutation self-check: dropping "*vae*" from minimax-h3-fl2va exclude_file_hints must falsely admit
    # all 4 published 4-bit H3 Video VAE checkpoints into the DiT transformer dropdown.
    _h3_4bit_vaes = (
        "minimax_h3_video_vae_36L_quantfunc_int4.safetensors",
        "minimax_h3_video_vae_36L_quantfunc_nvfp4.safetensors",
        "minimax_h3_fast_vae_24L_quantfunc_int4.safetensors",
        "minimax_h3_fast_vae_24L_quantfunc_nvfp4.safetensors",
    )
    _h3_pats = presets["minimax-h3-fl2va"]["transformer1"]
    _h3_excl = excludes["minimax-h3-fl2va"]["transformer1"]
    _h3_excl_no_vae = [x for x in _h3_excl if x != "*vae*"]
    check("M-C5: minimax-h3-fl2va exclude_file_hints carries *vae* and blocks all 4-bit H3 Video VAEs",
          "*vae*" in _h3_excl
          and all(not name_matches_hints(v, _h3_pats, exclude=_h3_excl) for v in _h3_4bit_vaes))
    check("M-C5 mutation self-check: removing *vae* wrongly admits all 4-bit H3 Video VAEs",
          all(name_matches_hints(v, _h3_pats, exclude=_h3_excl_no_vae) for v in _h3_4bit_vaes))

    # Exclusion + mutation self-checks for *h3-image* and *h3img* against minimax-h3-fl2va
    for _excl_pat, _witness in (
        ("*h3-image*", "minimax-h3-image-6step-quantfunc-int4.safetensors"),
        ("*h3img*", "mmh3img_quantfunc_int4.safetensors"),
    ):
        _excl_without = [x for x in _h3_excl if x != _excl_pat]
        check(
            f"minimax-h3-fl2va exclude_file_hints carries {_excl_pat} and blocks {_witness}",
            _excl_pat in _h3_excl and not name_matches_hints(_witness, _h3_pats, exclude=_h3_excl),
        )
        check(
            f"mutation self-check: removing {_excl_pat} wrongly admits {_witness} into minimax-h3-fl2va",
            name_matches_hints(_witness, _h3_pats, exclude=_excl_without),
        )

    print("PUBLISHED_NAMES:", "PASS" if bad == 0 else f"FAIL ({bad} wrong)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
