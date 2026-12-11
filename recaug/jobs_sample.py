"""Image sampling job (DPM-Solver++)."""
from __future__ import annotations

import copy
import time
from pathlib import Path

from .utils import read_json, seed32, warn
from .jobs_common import _model_info, _png_ok, _save_png_safely
from .jobs_lora import _load_parts, _vae_decode, prompt_for


def _dpm_scheduler(model_path):
    """The same sampler (DPM-Solver++, 2nd order) for every model. Only the model's noise-schedule
    settings are taken from its own config; sampler-specific settings (e.g. a DEIS default) are ignored."""
    from diffusers import DPMSolverMultistepScheduler
    sc = read_json(Path(model_path) / "scheduler" / "scheduler_config.json", {}) or {}
    keep = {k: sc[k] for k in ("num_train_timesteps", "beta_start", "beta_end", "beta_schedule", "trained_betas",
                               "prediction_type", "timestep_spacing", "steps_offset", "rescale_betas_zero_snr")
            if k in sc and sc[k] is not None}
    if keep.get("prediction_type") not in ("epsilon", "v_prediction", "sample"):
        keep.pop("prediction_type", None)
    return DPMSolverMultistepScheduler(algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint",
                                       lower_order_final=True, **keep)


def job_sample(J, dev):
    import torch
    from PIL import Image
    cfg, p = J["cfg"], J["params"]
    out = Path(J["out"]) / "img"
    out.mkdir(parents=True, exist_ok=True)
    mi = _model_info(J, p["model"])
    fam, res = mi["family"], p["resolution"]
    targets = J["targets"]
    todo = [(t, i) for t in range(len(targets)) for i in range(p["n"])
            if not _png_ok(out / f"c{t}_{i:04d}.png", delete_bad=True)]
    if not todo:
        return {"n": 0, "note": "all images already present"}
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    parts = _load_parts(mi, dev, dtype)
    sch = _dpm_scheduler(mi["path"])
    vae32 = parts.pop("vae").to(dev)
    common = dict(vae=vae32.to(dtype), text_encoder=parts["te"], tokenizer=parts["tok"],
                  unet=parts["unet"], scheduler=sch)
    if fam == "sdxl":
        from diffusers import StableDiffusionXLPipeline
        pipe = StableDiffusionXLPipeline(text_encoder_2=parts["te2"], tokenizer_2=parts["tok2"], **common)
    else:
        from diffusers import StableDiffusionPipeline
        pipe = StableDiffusionPipeline(safety_checker=None, feature_extractor=None,
                                       requires_safety_checker=False, **common)
    pipe.load_lora_weights(str(Path(J["jobs_dir"]) / p["lora_job"] / "lora"))
    pipe = pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    vae_dec = copy.deepcopy(pipe.vae).float()
    bs = max(1, p["batch"] // (2 ** J.get("oom_level", 0)))
    neg = cfg["negative_prompt"]
    n_bad = 0
    t0 = time.time()
    for t in range(len(targets)):
        prompt = prompt_for(cfg, targets[t])
        ids = [i for (tt, i) in todo if tt == t]
        for k in range(0, len(ids), bs):
            chunk = ids[k:k + bs]
            gens = [torch.Generator(device=dev).manual_seed(seed32(p["seed_tag"], targets[t], i))
                    for i in chunk]
            with torch.no_grad():
                lat = pipe(prompt=[prompt] * len(chunk), negative_prompt=[neg] * len(chunk),
                           num_inference_steps=p["steps"], guidance_scale=p["guidance"],
                           height=res, width=res, generator=gens, output_type="latent").images
            imgs = []
            for j in range(lat.shape[0]):
                try:
                    imgs.append(_vae_decode(vae_dec, lat[j:j + 1])[0])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    vae_dec.enable_tiling()
                    warn("   VAE decode out of memory: switching to tiled decoding")
                    imgs.append(_vae_decode(vae_dec, lat[j:j + 1])[0])
            for i, im in zip(chunk, imgs):
                arr = im.permute(1, 2, 0).numpy()
                if arr.std() < 2.0:
                    n_bad += 1
                fn = out / f"c{t}_{i:04d}.png"
                _save_png_safely(Image.fromarray(arr), fn)
    if n_bad:
        warn(f"   {n_bad} generated images are blank/uniform")
    return {"n": len(todo), "blank": n_bad, "seconds": round(time.time() - t0, 1), "batch": bs}
