"""Model download job (and tiny random models for CPU tests)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import TINY
from .utils import log, warn, write_json


def job_download(J, dev=None):
    p = J["params"]
    out = Path(J["models_dir"]) / p["name"]
    out.mkdir(parents=True, exist_ok=True)
    if p["name"] == "_aux":
        if TINY:
            write_json(out / "model_info.json", {"ok": True})
            return {"ok": True}
        import timm
        for name in p["timm_models"]:
            log(f"fetching timm weights {name}")
            timm.create_model(name, pretrained=True, num_classes=0)
        from torchvision.models import inception_v3, Inception_V3_Weights
        inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
        write_json(out / "model_info.json", {"ok": True})
        return {"ok": True}
    fam = p["family"]
    if TINY:
        if p["repo"] == "TINY_BROKEN":
            raise RuntimeError("intentionally broken tiny model (tests failure handling)")
        local = out / "local"
        if not (local / "unet").exists():
            _build_tiny_model(local, fam)
        info = {"ok": True, "name": p["name"], "repo": p["repo"], "family": fam, "path": str(local),
                "vae_path": str(local / "vae")}
        write_json(out / "model_info.json", info)
        return info
    from huggingface_hub import snapshot_download
    subs = ["unet", "vae", "text_encoder", "tokenizer", "scheduler"]
    if fam == "sdxl":
        subs += ["text_encoder_2", "tokenizer_2"]
    allow = ["model_index.json"] + [f"{s}/*" for s in subs]
    repos = p["repo"] if isinstance(p["repo"], list) else [p["repo"]]
    access_words = ("401", "403", "gated", "Repository Not Found", "404")
    local, used, problems = None, None, []
    for repo in repos:
        ignore = ["*.ckpt", "*.onnx", "*.onnx_data", "*.msgpack", "*.h5", "*.pb", "*openvino*",
                  "*fp16*", "*non_ema*", "*.xml"]
        try:   # skip duplicate .bin weights where .safetensors exist (saves many GB)
            from huggingface_hub import HfApi
            files = HfApi().list_repo_files(repo)
            for s in subs:
                if any(f.startswith(s + "/") and f.endswith(".safetensors") and "fp16" not in f for f in files):
                    ignore.append(f"{s}/*.bin")
        except Exception as e:
            if any(k in str(e) for k in access_words):
                problems.append(f"{repo}: not available (removed or gated)")
                warn(f"   {repo} is not available; trying the next source")
                continue
        last = None
        for attempt in range(1, 6):
            try:
                log(f"snapshot_download {repo} (attempt {attempt})")
                local = snapshot_download(repo, allow_patterns=allow, ignore_patterns=ignore)
                used = repo
                break
            except Exception as e:
                last = e
                if any(k in str(e) for k in access_words):
                    break
                time.sleep(20 * attempt)
        if local:
            break
        problems.append(f"{repo}: {str(last)[:200]}")
    if not local:
        raise RuntimeError("model not available from any source: " + " | ".join(problems) +
                           "  (set HF_TOKEN for gated models, or replace this model in CONFIG)")
    local = Path(local)

    def has_weights(sub):
        d = local / sub
        return d.is_dir() and any(f.suffix in (".safetensors", ".bin") for f in d.iterdir())
    missing = [s for s in subs if s != "vae" and not (local / s).is_dir()]
    if missing or not has_weights("unet"):
        raise RuntimeError(f"{used} is not in diffusers format (missing {missing or ['unet weights']}).")
    vae_path = str(local / "vae")
    if not has_weights("vae"):
        fb = p["fallback_vae"]
        log(f"{used} has no VAE weights; using fallback VAE {fb}")
        vae_path = snapshot_download(fb, allow_patterns=["*.json", "*.safetensors"])
    info = {"ok": True, "name": p["name"], "repo": used, "family": fam, "path": str(local),
            "vae_path": str(vae_path)}
    write_json(out / "model_info.json", info)
    return info


def _build_tiny_model(dest: Path, fam: str):
    """Random tiny SD/SDXL in diffusers format (developer CPU tests only)."""
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    torch.manual_seed(0)
    dest.mkdir(parents=True, exist_ok=True)
    tokdir = dest / "_tok"
    tokdir.mkdir(exist_ok=True)
    chars = list("abcdefghijklmnopqrstuvwxyz0123456789,.-")
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    for ch in chars:
        vocab.setdefault(ch, len(vocab)); vocab.setdefault(ch + "</w>", len(vocab))
    (tokdir / "vocab.json").write_text(json.dumps(vocab))
    (tokdir / "merges.txt").write_text("#version: 0.2\n")
    tok = CLIPTokenizer(str(tokdir / "vocab.json"), str(tokdir / "merges.txt"), model_max_length=16)
    tcfg = dict(bos_token_id=0, eos_token_id=1, pad_token_id=1, hidden_size=32, intermediate_size=37,
                num_attention_heads=4, num_hidden_layers=2, vocab_size=len(vocab), max_position_embeddings=16,
                projection_dim=32)
    vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 2,
                        up_block_types=["UpDecoderBlock2D"] * 2, block_out_channels=[16, 32],
                        latent_channels=4, sample_size=32, norm_num_groups=8)
    sched = DDPMScheduler(beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)
    if fam == "sd":
        unet = UNet2DConditionModel(sample_size=16, in_channels=4, out_channels=4, layers_per_block=1,
                                    block_out_channels=(32, 64), norm_num_groups=8,
                                    down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                    cross_attention_dim=32, attention_head_dim=8)
        te = CLIPTextModel(CLIPTextConfig(**tcfg))
        from diffusers import StableDiffusionPipeline
        pipe = StableDiffusionPipeline(vae=vae, text_encoder=te, tokenizer=tok, unet=unet, scheduler=sched,
                                       safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    else:
        unet = UNet2DConditionModel(sample_size=16, in_channels=4, out_channels=4, layers_per_block=1,
                                    block_out_channels=(32, 64), norm_num_groups=8,
                                    down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                                    up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
                                    cross_attention_dim=64, attention_head_dim=8,
                                    addition_embed_type="text_time", addition_time_embed_dim=8,
                                    projection_class_embeddings_input_dim=8 * 6 + 32,
                                    transformer_layers_per_block=1)
        te = CLIPTextModel(CLIPTextConfig(**tcfg))
        te2 = CLIPTextModelWithProjection(CLIPTextConfig(**tcfg))
        from diffusers import StableDiffusionXLPipeline
        pipe = StableDiffusionXLPipeline(vae=vae, text_encoder=te, text_encoder_2=te2, tokenizer=tok,
                                         tokenizer_2=tok, unet=unet, scheduler=sched)
    pipe.save_pretrained(str(dest))
