"""Experiment configuration. Edit values here or put overrides in config_override.json."""
from __future__ import annotations

import copy
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent          # repository root
SCRIPT = ROOT / "run.py"
IS_WIN = os.name == "nt"
TINY = os.environ.get("PDC_TINY", "") == "1"   # developer CPU test mode only
PIPELINE_VERSION = "2.1.1"


CONFIG = {
    "run_name": "plantdoc_collapse_v2",
    "work_dir": "",                       # empty = <repository>/work
    "seed": 2026,

    # ---------------- datasets ----------------
    "plantdoc_zip_urls": [
        "https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/refs/heads/master",
        "https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/refs/heads/main",
    ],
    # Same 5 targets as the pilot study (continuity with the earlier results).
    "plantdoc_targets": [
        "Corn rust leaf", "Tomato leaf yellow virus", "grape leaf black rot",
        "Squash Powdery mildew leaf", "Apple rust leaf",
    ],
    "dataset2": {
        "enabled": True,
        "name": "plantvillage",
        "zip_urls": [
            "https://codeload.github.com/spMohanty/PlantVillage-Dataset/zip/refs/heads/master",
            "https://codeload.github.com/spMohanty/PlantVillage-Dataset/zip/refs/heads/main",
        ],
        "image_root": "raw/color/",       # only this part of the repo is used
        "per_class_cap": 120,             # small-data regime, similar to PlantDoc
        "n_targets": 5,                   # smallest diseased classes are targets
    },
    "min_class_total": 5,                 # drop classes with fewer images
    "split": {"test": 0.20, "val": 0.10},
    "replicates": 3,                      # each = new split + new generator seeds
    "dedup": {"dhash_max_dist": 6, "thumb_min_corr": 0.97},

    # ---------------- design ----------------
    "budget": 30,                         # real seed images per rare target
    "n_per_class": 100,                   # images per target class per generation
    "generations": 5,
    "anchor_sweep": [5, 10, 20],          # plus 0 (=arm A) and 30 (=arm B)
    "main_arms": ["A", "B", "C", "D", "NR", "ACC"],   # + SW<b> + baseline + realfull
    "extra_generator_arms": ["A", "B", "C", "D"],
    "dataset2_arms": ["A", "B", "C", "D", "NR"],
    "top_k": 3,                           # generators kept after screening
    # Fixed choice after the visual check of stage 1 (SDXL models excluded: colour shift).
    # The first one is the MAIN generator (all arms, anchor sweep, second dataset).
    # Empty list = use the automatic ranking rule instead.
    "force_generators": ["sd15", "rv51", "sd21b"],

    # ---------------- generators ----------------
    # family "sd" = SD 1.x / 2.x architecture, "sdxl" = SDXL architecture.
    # Replace with the models from your benchmark paper (same families only).
    # Models that fail to download/load are skipped automatically.
    "generator_candidates": [
        {"name": "sd15",  "repo": "stable-diffusion-v1-5/stable-diffusion-v1-5", "family": "sd",   "resolution": 512},
        {"name": "rv51",  "repo": "SG161222/Realistic_Vision_V5.1_noVAE",        "family": "sd",   "resolution": 512},
        {"name": "ds8",   "repo": "Lykon/dreamshaper-8",                         "family": "sd",   "resolution": 512},
        {"name": "sd21b", "repo": ["stabilityai/stable-diffusion-2-1-base", "sd-legacy/stable-diffusion-2-1-base",
                                   "Manojb/stable-diffusion-2-1-base"],     "family": "sd",   "resolution": 512},
        {"name": "sdxl",  "repo": "stabilityai/stable-diffusion-xl-base-1.0",    "family": "sdxl", "resolution": 1024},
        {"name": "rvxl4", "repo": "SG161222/RealVisXL_V4.0",                     "family": "sdxl", "resolution": 1024},
        {"name": "dsxl",  "repo": "Lykon/dreamshaper-xl-1-0",                    "family": "sdxl", "resolution": 1024},
    ],
    "fallback_vae": {"sd": "stabilityai/sd-vae-ft-mse", "sdxl": "madebyollin/sdxl-vae-fp16-fix"},
    "lora": {"steps": 1200, "batch": 4, "lr": 1e-4, "rank": 16, "alpha": 16, "ckpt_every": 300},
    "sample": {"steps": 25, "guidance": 7.0, "batch": {"sd": 8, "sdxl": 4}},
    "prompt_template": ("a close-up macro photograph of a {name}, plant leaf surface, "
                        "foliage, showing disease symptoms, natural daylight"),
    "negative_prompt": ("fruit, apple fruit, berries, flower, whole tree, whole plant, hand, "
                        "person, text, watermark, blurry, cartoon, drawing, painting, low quality"),

    # ---------------- classifiers ----------------
    "classifier": {
        "backbones": {
            "resnet50": {"timm": "resnet50.a1_in1k", "lr": 5e-4},
            "efficientnet_b0": {"timm": "efficientnet_b0.ra_in1k", "lr": 1e-3},
            "vit_small": {"timm": "vit_small_patch16_224.augreg_in21k_ft_in1k", "lr": 1e-4},
        },
        "seeds": [0, 1, 2],
        "epochs": 40, "batch": 64, "weight_decay": 0.05, "warmup_epochs": 2,
        "label_smoothing": 0.1, "img_cache": 256, "crop": 224,
    },
    "sweep_backbones": ["resnet50"],
    "screen_backbone": "resnet50",
    "screen_seeds": [0, 1, 2],

    # ---------------- generator metrics ----------------
    "metrics": {"dino": "vit_small_patch14_dinov2.lvd142m", "kid_subsets": 50, "kid_subset_size": 100},

    # ---------------- hardware / scheduling ----------------
    "slots_per_gpu": 2,                   # concurrent light jobs per GPU
    "job_slots": {"lora_sd": 1, "lora_sdxl": 2, "sample_sd": 1, "sample_sdxl": 2,
                  "clf": 1, "metrics": 1, "realfeat": 1, "gputest": 2},
    "cpu_jobs": 3,                        # concurrent download jobs
    "cpu_workers": 0,                     # 0 = auto (cores - 8, max 64)
    "max_retries": 2,
    "gpu_temp_pause": 90,                 # pause launching new jobs above this
    "monitor_every_s": 30,

    # ---------------- results upload ----------------
    "upload": {"enabled": True, "remote": "gdrive", "folder": "PlantDoc_Collapse_Results",
               "every_minutes": 10, "include_lora": False},
    "rclone_url": "https://github.com/rclone/rclone/releases/download/v1.68.2/rclone-v1.68.2-windows-amd64.zip",
    "bootstrap_iters": 1000,

    # ---------------- staging and notifications ----------------
    # Stage 1 = smoke test + screening of all generator candidates, then STOP and report.
    # Stage 2 (main experiment) starts with: python run.py --continue.
    "stop_after_screening": True,
    "notify": {"ntfy_server": "https://ntfy.sh", "progress_every_min": 60, "max_failure_msgs": 15},
}

# Smoke test = same code, tiny sizes. Every candidate model is loaded once.
SMOKE_OVERRIDE = {
    "replicates": 1, "generations": 2, "budget": 4, "n_per_class": 6, "anchor_sweep": [2],
    "top_k": 2,
    "lora": {"steps": 6, "ckpt_every": 3},
    "sample": {"steps": 4},
    "classifier": {"seeds": [0], "epochs": 1},
    "screen_seeds": [0],
    "metrics": {"kid_subsets": 5, "kid_subset_size": 10},
    "dataset2": {"per_class_cap": 40},
    "bootstrap_iters": 50,
}

# Developer CPU test (PDC_TINY=1): tiny random models, tiny images.
TINY_OVERRIDE = {
    "replicates": 2, "generations": 2, "budget": 4, "n_per_class": 6, "anchor_sweep": [2],
    "top_k": 2, "slots_per_gpu": 1, "cpu_jobs": 1,
    "job_slots": {"lora_sd": 1, "lora_sdxl": 1, "sample_sd": 1, "sample_sdxl": 1,
                  "clf": 1, "metrics": 1, "realfeat": 1, "gputest": 1},
    "generator_candidates": [
        {"name": "tsd", "repo": "TINY_SD", "family": "sd", "resolution": 32},
        {"name": "txl", "repo": "TINY_SDXL", "family": "sdxl", "resolution": 32},
        {"name": "tbad", "repo": "TINY_BROKEN", "family": "sd", "resolution": 32},
    ],
    "lora": {"steps": 4, "batch": 2, "ckpt_every": 2},
    "sample": {"steps": 3, "batch": {"sd": 4, "sdxl": 4}},
    "classifier": {
        "backbones": {"resnet50": {"timm": "resnet18", "lr": 1e-3},
                      "efficientnet_b0": {"timm": "efficientnet_b0", "lr": 1e-3},
                      "vit_small": {"timm": "vit_tiny_patch16_224", "lr": 1e-3}},
        "seeds": [0], "epochs": 1, "batch": 32, "img_cache": 64, "crop": 56},
    "screen_seeds": [0],
    "metrics": {"dino": "vit_small_patch14_dinov2", "kid_subsets": 5, "kid_subset_size": 8},
    "dataset2": {"per_class_cap": 20},
    "tiny_per_class": 14,
    "bootstrap_iters": 30,
    "upload": {"enabled": False},
    "notify": {"progress_every_min": 0.5},
    "force_generators": [],
}


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in (
                "backbones", "batch") :
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
