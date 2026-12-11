"""Stable Diffusion helpers and LoRA fine-tuning job."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

from .utils import log, readable_class, warn
from .jobs_common import _amp_dtype, _model_info, _syn_files, _targets_from_split


def _load_parts(mi, dev, dtype, want_unet=True):
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    path = mi["path"]
    parts = {"tok": CLIPTokenizer.from_pretrained(path, subfolder="tokenizer"),
             "te": CLIPTextModel.from_pretrained(path, subfolder="text_encoder", torch_dtype=dtype)}
    if mi["family"] == "sdxl":
        parts["tok2"] = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer_2")
        parts["te2"] = CLIPTextModelWithProjection.from_pretrained(path, subfolder="text_encoder_2",
                                                                   torch_dtype=dtype)
    vp = Path(mi["vae_path"])
    parts["vae"] = AutoencoderKL.from_pretrained(str(vp), torch_dtype=torch.float32)
    if want_unet:
        parts["unet"] = UNet2DConditionModel.from_pretrained(path, subfolder="unet", torch_dtype=dtype)
    return parts


def _encode_prompts(parts, fam, prompts, dev):
    """Returns (enc [P,L,D], pooled [P,D] or None) in float32."""
    import torch
    with torch.no_grad():
        if fam == "sd":
            te = parts["te"].to(dev)
            ids = parts["tok"](prompts, padding="max_length", truncation=True,
                               max_length=parts["tok"].model_max_length, return_tensors="pt").input_ids.to(dev)
            enc = te(ids)[0].float()
            te.to("cpu")
            return enc, None
        embs = []
        pooled = None
        for tk, tn in (("tok", "te"), ("tok2", "te2")):
            te = parts[tn].to(dev)
            ids = parts[tk](prompts, padding="max_length", truncation=True,
                            max_length=parts[tk].model_max_length, return_tensors="pt").input_ids.to(dev)
            o = te(ids, output_hidden_states=True)
            if tn == "te2":
                pooled = o[0].float()
            embs.append(o.hidden_states[-2].float())
            te.to("cpu")
        return torch.cat(embs, dim=-1), pooled


def _vae_scale(vae):
    return float(vae.config.scaling_factor)


def _vae_decode(vae, lat):
    import torch
    lat = lat.float()
    cfgv = vae.config
    mean = getattr(cfgv, "latents_mean", None)
    std = getattr(cfgv, "latents_std", None)
    if mean is not None and std is not None:
        m = torch.tensor(mean, device=lat.device).view(1, -1, 1, 1)
        s = torch.tensor(std, device=lat.device).view(1, -1, 1, 1)
        lat = lat * s / cfgv.scaling_factor + m
    else:
        lat = lat / cfgv.scaling_factor
    with torch.no_grad():
        img = vae.decode(lat).sample
    return ((img / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).cpu()


def _load_train_image(path, res):
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = res / min(w, h)
        im = im.resize((max(res, round(w * s)), max(res, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - res) // 2, (h - res) // 2
        return im.crop((l, t, l + res, t + res))


def prompt_for(cfg, cls):
    return cfg["prompt_template"].format(name=readable_class(cls))


# ------------------------------------------------------------------- LoRA ---
def job_lora(J, dev):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from diffusers.utils import convert_state_dict_to_diffusers
    try:
        import peft.tuners.lora.torchao as _lt   # older Colab workaround, harmless
        _lt.is_torchao_available = lambda: False
    except Exception:
        pass
    cfg, p = J["cfg"], J["params"]
    out = Path(J["out"])
    mi = _model_info(J, p["model"])
    fam, res = mi["family"], p["resolution"]
    batch = max(1, p["batch"] // (2 ** J.get("oom_level", 0)))
    accum = max(1, p["batch"] // batch)
    seed = p["seed"]
    torch.manual_seed(seed); np.random.seed(seed % 2**32); random.seed(seed)

    rows = _targets_from_split(J["split_csv"], J["data_dir"])
    targets = J["targets"]
    items = [(r["path"], targets.index(r["class"])) for r in rows
             if r["target"] and r["split"] == "train" and 0 <= r["seed_rank"] < p["real_k"]]
    items += _syn_files(J, p["syn"], len(targets))
    log(f"LoRA {J['id']}: {len(items)} images ({p['real_k']} real/class), res {res}, "
        f"batch {batch}x{accum}, {p['steps']} steps")
    if not items:
        raise RuntimeError("empty LoRA training pool")

    amp = _amp_dtype(dev)
    parts = _load_parts(mi, dev, torch.float32)
    sched = DDPMScheduler.from_pretrained(mi["path"], subfolder="scheduler")
    pred_type = sched.config.prediction_type
    enc, pooled = _encode_prompts(parts, fam, [prompt_for(cfg, t) for t in targets], dev)
    vae = parts["vae"].to(dev)
    vae.requires_grad_(False)
    scale = _vae_scale(vae)
    # cache latent distributions for each image and its mirror
    means, stds, labels = [], [], []
    with torch.no_grad():
        enc_bs = max(1, int(8 // max(1, (res / 512) ** 2)) // (2 ** J.get("oom_level", 0)))
        for k in range(0, len(items), enc_bs):
            chunk = items[k:k + enc_bs]
            ims = [np.asarray(_load_train_image(pth, res), dtype=np.float32) for pth, _ in chunk]
            x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).to(dev) / 127.5 - 1.0
            x = torch.cat([x, x.flip(3)], 0)
            ld = vae.encode(x).latent_dist
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            n = len(chunk)
            means.append(torch.stack([ld.mean[:n], ld.mean[n:]], 1).cpu())
            stds.append(torch.stack([ld.std[:n], ld.std[n:]], 1).cpu())
            labels += [t for _, t in chunk]
    vae.to("cpu")
    del parts["vae"]
    means = torch.cat(means).to(dev)       # [N,2,4,h,w]
    stds = torch.cat(stds).to(dev)
    labels = torch.tensor(labels, device=dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    unet = parts["unet"].to(dev)
    unet.requires_grad_(False)
    if fam == "sdxl" and dev.type == "cuda":
        unet.enable_gradient_checkpointing()
    unet.add_adapter(LoraConfig(r=p["rank"], lora_alpha=p["alpha"], init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [q for q in unet.parameters() if q.requires_grad]
    for q in params:
        q.data = q.data.float()
    opt = torch.optim.AdamW(params, lr=p["lr"])
    start = 0
    ck = out / "ckpt.pt"
    if ck.exists():
        try:
            st = torch.load(ck, map_location=dev, weights_only=False)
            if st.get("batch") == batch:
                set_peft_model_state_dict(unet, st["lora"])
                opt.load_state_dict(st["opt"])
                start = st["step"]
                log(f"   resumed LoRA from step {start}")
        except Exception as e:
            warn(f"   could not resume checkpoint ({e}); starting fresh")
    gen = torch.Generator(device="cpu").manual_seed(seed + start)
    time_ids = None
    if fam == "sdxl":
        time_ids = torch.tensor([[res, res, 0, 0, res, res]], dtype=torch.float32, device=dev)
    unet.train()
    t0 = time.time()
    N = len(items)
    for step in range(start, p["steps"]):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(accum):
            idx = torch.randint(0, N, (batch,), generator=gen).to(dev)
            flip = torch.randint(0, 2, (batch,), generator=gen).to(dev)
            mu = means[idx, flip]; sd = stds[idx, flip]
            lat = (mu + sd * torch.randn(mu.shape, generator=gen).to(dev)) * scale
            noise = torch.randn(lat.shape, generator=gen).to(dev)
            ts = torch.randint(0, sched.config.num_train_timesteps, (batch,), generator=gen).to(dev).long()
            noisy = sched.add_noise(lat, noise, ts)
            target = noise if pred_type == "epsilon" else sched.get_velocity(lat, noise, ts)
            kw = {}
            if fam == "sdxl":
                kw["added_cond_kwargs"] = {"text_embeds": pooled[labels[idx]],
                                           "time_ids": time_ids.repeat(batch, 1)}
            with torch.autocast(device_type=dev.type, dtype=amp, enabled=amp is not None):
                pred = unet(noisy, ts, encoder_hidden_states=enc[labels[idx]], **kw).sample
            loss = F.mse_loss(pred.float(), target.float()) / accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        s1 = step + 1
        if s1 % 100 == 0 or s1 == 1:
            rate = (s1 - start) / max(1e-6, time.time() - t0)
            log(f"   step {s1}/{p['steps']} loss {tot:.4f} ({rate:.2f} it/s)")
        if s1 % p["ckpt_every"] == 0 and s1 < p["steps"]:
            torch.save({"step": s1, "batch": batch, "lora": get_peft_model_state_dict(unet),
                        "opt": opt.state_dict()}, str(ck) + ".tmp")
            os.replace(str(ck) + ".tmp", ck)
    sd_lora = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    ldir = out / "lora"
    ldir.mkdir(parents=True, exist_ok=True)
    if fam == "sdxl":
        from diffusers import StableDiffusionXLPipeline as P
    else:
        from diffusers import StableDiffusionPipeline as P
    P.save_lora_weights(save_directory=str(ldir), unet_lora_layers=sd_lora, safe_serialization=True)
    if ck.exists():
        ck.unlink()
    return {"n_images": N, "seconds": round(time.time() - t0, 1), "batch": batch, "accum": accum}
