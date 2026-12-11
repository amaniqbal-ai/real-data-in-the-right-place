"""Dataset preparation: download, inspection, verification, de-duplication and splits."""
from __future__ import annotations

import hashlib
import io
import os
import random
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .config import PIPELINE_VERSION, ROOT, TINY
from .utils import IMAGE_EXTS, _zip_ok, atomic_write_text, die, download, log, read_json, safe_component, seed32, warn, write_json
from .context import Ctx


def _cpu_workers(cfg) -> int:
    n = cfg.get("cpu_workers") or 0
    if n <= 0:
        n = max(1, min(64, (os.cpu_count() or 4) - 8))
    return n


def _verify_and_hash(args):
    """Worker (runs in a process pool). Never raises."""
    path = args
    from PIL import Image, ImageFile
    out = {"path": path, "ok": False, "status": "", "w": 0, "h": 0, "md5": "", "dhash": "", "thumb": b""}
    try:
        with open(path, "rb") as f:
            raw = f.read()
        out["md5"] = hashlib.md5(raw).hexdigest()
        if len(raw) == 0:
            out["status"] = "empty file"
            return out
        status = "ok"
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES = False
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                im = im.convert("RGB")
        except Exception as e1:
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    im = im.convert("RGB")
                status = f"truncated but readable ({type(e1).__name__})"
            except Exception as e2:
                out["status"] = f"unreadable: {type(e2).__name__}: {str(e2)[:120]}"
                return out
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            im = im.convert("RGB")
            out["w"], out["h"] = im.size
            if min(im.size) < 32:
                out["status"] = f"too small ({im.size[0]}x{im.size[1]})"
                return out
            g = im.convert("L")
            d = g.resize((9, 8), Image.BILINEAR)
            px = list(d.tobytes())
            bits = 0
            for r in range(8):
                for c in range(8):
                    bits = (bits << 1) | (1 if px[r * 9 + c] > px[r * 9 + c + 1] else 0)
            out["dhash"] = f"{bits:016x}"
            out["thumb"] = g.resize((32, 32), Image.BILINEAR).tobytes()
        out["ok"] = True
        out["status"] = status
        return out
    except Exception as e:
        out["status"] = f"error: {type(e).__name__}: {str(e)[:120]}"
        return out
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = False


def _cache_resized(args):
    src, dst, size = args
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            return dst, True, ""
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = size / min(w, h)
            im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
            w, h = im.size
            l, t = (w - size) // 2, (h - size) // 2
            im = im.crop((l, t, l + size, t + size))
            tmp = dst + ".tmp.jpg"
            im.save(tmp, quality=95)
            os.replace(tmp, dst)
        return dst, True, ""
    except Exception as e:
        return dst, False, f"{type(e).__name__}: {e}"


def _pool_map(fn, items, workers, desc):
    from concurrent.futures import ProcessPoolExecutor
    res = []
    t0 = time.time()
    if workers <= 1 or len(items) < 64:
        for i, it in enumerate(items):
            res.append(fn(it))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(fn, items, chunksize=16)):
                res.append(r)
                if (i + 1) % 2000 == 0:
                    log(f"   {desc}: {i + 1}/{len(items)}")
    log(f"   {desc}: {len(items)} done in {time.time() - t0:.0f}s")
    return res


_IMG_REF = re.compile(r"[^\t\r\n,;\"'\[\]{}()<>|]+?\.(?:jpe?g|png|bmp|gif|tiff?|webp)\b", re.I)
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def _inspect_archive(zpath: Path, out_dir: Path, image_prefixes: list, meta_dir: Path):
    """Inspect the full archive: tree, classes, non-image files, text/annotation files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        top = infos[0].filename.split("/")[0] if infos else ""
        rel = lambda n: n.split("/", 1)[1] if "/" in n else n
        # directory tree with file counts
        dir_counts = Counter()
        for i in infos:
            parts = rel(i.filename).split("/")[:-1]
            for k in range(len(parts) + 1):
                dir_counts["/".join(parts[:k])] += 1
        lines = [f"{c:7d} files  {d or '.'}" for d, c in sorted(dir_counts.items())]
        atomic_write_text(out_dir / "directory_tree.txt", "\n".join(lines))
        # non-image files
        non_img = [i for i in infos if Path(i.filename).suffix.lower() not in IMAGE_EXTS]
        text_like = [i for i in non_img if Path(i.filename).suffix.lower() in
                     (".txt", ".csv", ".tsv", ".json", ".xml", ".md", ".yaml", ".yml", ".lst", ".list")]
        img_names = [rel(i.filename) for i in infos if Path(i.filename).suffix.lower() in IMAGE_EXTS]
        basenames = defaultdict(list)
        uuids = defaultdict(list)
        for n in img_names:
            b = n.split("/")[-1]
            basenames[b.lower()].append(n)
            for u in _UUID.findall(b):
                uuids[u.lower()].append(n)
        relset = {n.lower() for n in img_names}
        reports, groups = [], []
        for i in text_like:
            r = {"file": rel(i.filename), "bytes": i.file_size}
            try:
                raw = z.read(i)
                (meta_dir / safe_component(rel(i.filename).replace("/", "__"), 120)).write_bytes(raw)
                txt = raw.decode("utf-8", errors="replace")
            except Exception as e:
                r["error"] = f"could not read: {e}"
                reports.append(r)
                continue
            tl = txt.splitlines()
            r["lines"] = len(tl)
            r["first_lines"] = tl[:5]
            delim = max([",", "\t", ";", " "], key=lambda d: sum(l.count(d) for l in tl[:50]))
            r["likely_delimiter"] = {"\t": "TAB", " ": "SPACE"}.get(delim, delim)
            n_refs = n_found = 0
            missing = []
            lines_multi = 0
            for line in tl:
                found = []
                for m in _IMG_REF.findall(line):
                    n_refs += 1
                    cand = m.strip().replace("\\", "/")
                    hit = None
                    if cand.lower().lstrip("./") in relset:
                        hit = cand.lower().lstrip("./")
                    else:
                        toks = cand.split()
                        for k in range(len(toks)):
                            b = " ".join(toks[k:]).split("/")[-1].lower()
                            if b in basenames:
                                hit = basenames[b][0]
                                break
                    if hit is None:
                        us = _UUID.findall(cand)
                        if us and us[0].lower() in uuids:
                            hit = uuids[us[0].lower()][0]
                    if hit is None:
                        missing.append(cand)
                    else:
                        n_found += 1
                        found.append(hit)
                if not _IMG_REF.findall(line):          # lines with only UUIDs
                    for u in _UUID.findall(line):
                        if u.lower() in uuids:
                            found.append(uuids[u.lower()][0])
                if len(set(found)) >= 2:
                    lines_multi += 1
                    groups.append(sorted(set(found)))
            r["image_references"] = n_refs
            r["references_found"] = n_found
            r["references_missing"] = len(missing)
            r["missing_examples"] = missing[:20]
            r["lines_with_2plus_images"] = lines_multi
            if n_refs and len(missing):
                warn(f"   {r['file']}: {len(missing)} of {n_refs} referenced images do not exist "
                     f"(listed in inspection/text_files_report.json)")
            reports.append(r)
        write_json(out_dir / "text_files_report.json", reports)
        atomic_write_text(out_dir / "non_image_files.txt",
                          "\n".join(f"{i.file_size:12d}  {rel(i.filename)}" for i in non_img))
    return top, reports, groups


def _extract_images(zpath: Path, top: str, prefixes: list, dest: Path):
    """Extract images to short, Windows-safe names. Returns mapping rows."""
    rows = []
    used = set()
    counter = Counter()
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename
            relname = name.split("/", 1)[1] if "/" in name else name
            pref = next((p for p in prefixes if relname.startswith(p)), None)
            if pref is None or Path(relname).suffix.lower() not in IMAGE_EXTS:
                continue
            rest = relname[len(pref):].split("/")
            if len(rest) < 2:
                continue
            cls = rest[0].strip()
            orig_split = pref.strip("/").split("/")[-1]
            stem, ext = os.path.splitext(rest[-1])
            ext = ext.lower() if ext.lower() in IMAGE_EXTS else ".jpg"
            cdir = safe_component(cls, 50)
            counter[cdir] += 1
            fname = f"{counter[cdir]:05d}_{safe_component(stem, 40)}{ext}"
            relout = f"{cdir}/{fname}"
            k = 1
            while relout.lower() in used:
                k += 1
                relout = f"{cdir}/{counter[cdir]:05d}_{k}{ext}"
            used.add(relout.lower())
            out = dest / relout
            out.parent.mkdir(parents=True, exist_ok=True)
            if not (out.exists() and out.stat().st_size == info.file_size):
                with z.open(info) as s, open(out, "wb") as f:
                    shutil.copyfileobj(s, f)
            rows.append({"zip_name": relname, "rel": relout, "class": cls, "orig_split": orig_split})
    return rows


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


_POP8 = None


def _near_dup_pairs(dh: list, thumbs: list, idx: list, maxd: int, minc: float):
    """Near-duplicate pairs among indices idx (dHash distance, confirmed by thumbnail corr)."""
    import numpy as np
    global _POP8
    if _POP8 is None:
        _POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    if len(idx) < 2:
        return []
    H = np.array([int(dh[i], 16) for i in idx], dtype=np.uint64)
    T = np.stack([np.frombuffer(thumbs[i], dtype=np.uint8).astype(np.float32) for i in idx])
    T = T - T.mean(1, keepdims=True)
    T /= (np.linalg.norm(T, axis=1, keepdims=True) + 1e-6)
    pairs = []
    n = len(idx)
    step = max(1, 4_000_000 // max(1, n))
    for s in range(0, n, step):
        x = np.bitwise_xor(H[s:s + step, None], H[None, :])
        d = _POP8[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1)
        a, b = np.nonzero(d <= maxd)
        a = a + s
        keep = a < b
        for i, j in zip(a[keep], b[keep]):
            if float(T[i] @ T[j]) >= minc:
                pairs.append((idx[i], idx[j]))
    return pairs


def prepare_dataset(ctx: Ctx, ds: str) -> dict:
    """Download, inspect, verify, de-duplicate and cache one dataset. Cached."""
    cfg = ctx.cfg
    droot = ctx.data / ds
    ready = droot / "READY.json"
    info = read_json(ready)
    if info and info.get("version") == PIPELINE_VERSION and info.get("tiny") == TINY:
        return info
    log(f"=== Preparing dataset '{ds}' ===")
    droot.mkdir(parents=True, exist_ok=True)
    if ds == "plantdoc":
        urls, prefixes = cfg["plantdoc_zip_urls"], ["train/", "test/"]
    else:
        d2 = cfg["dataset2"]
        urls, prefixes = d2["zip_urls"], [d2["image_root"]]
    zpath = ctx.data / "downloads" / f"{ds}.zip"
    env_zip = os.environ.get(f"PDC_{ds.upper()}_ZIP")
    local = _local_dataset_archive(ctx, ds, prefixes)
    if env_zip and Path(env_zip).exists():
        zpath = Path(env_zip)
    elif local:
        zpath = local
    elif TINY and ds == "plantvillage":
        _tiny_fake_plantvillage(ctx, zpath)
    else:
        download(urls, zpath, min_bytes=5_000_000,
                 fail_msg=(f"Could not download the {ds} dataset from GitHub and no local copy was found. "
                           f"Either connect this PC to the internet, or put the dataset file "
                           f"(for example {ds}.zip or {ds}.tar.gz) into the folder "
                           f"'{ROOT / 'datasets'}' and run run.py again."))

    log("Inspecting archive (structure, classes, text/annotation files)...")
    top, txt_reports, ref_groups = _inspect_archive(zpath, droot / "inspection", prefixes, droot / "meta")
    log(f"   text/annotation files found: {len(txt_reports)}; "
        f"lines linking 2+ images: {len(ref_groups)}")

    log("Extracting images with Windows-safe short names (originals stay in the ZIP)...")
    rows = _extract_images(zpath, top, prefixes, droot / "images")
    if not rows:
        die(f"No images found in {zpath.name} under {prefixes}.")
    zip2idx = {r["zip_name"].split("/", 1)[-1].lower(): i for i, r in enumerate(rows)}
    zip2idx.update({r["zip_name"].lower(): i for i, r in enumerate(rows)})
    log(f"   {len(rows)} images, {len({r['class'] for r in rows})} class folders")

    log("Verifying every image and computing hashes (parallel CPU)...")
    paths = [str(droot / "images" / r["rel"]) for r in rows]
    res = _pool_map(_verify_and_hash, paths, _cpu_workers(cfg), "verify+hash")
    bad = []
    for r, v in zip(rows, res):
        r.update({k: v[k] for k in ("ok", "status", "w", "h", "md5", "dhash")})
        if not v["ok"]:
            bad.append({"image": r["zip_name"], "problem": v["status"]})
    thumbs = [v["thumb"] for v in res]
    if bad:
        warn(f"   {len(bad)} unreadable/unusable images (excluded, listed in inspection/bad_images.csv)")
    _write_csv(droot / "inspection" / "bad_images.csv", bad, ["image", "problem"])
    trunc = [r for r in rows if r["ok"] and r["status"] != "ok"]
    if trunc:
        warn(f"   {len(trunc)} images are truncated but readable (kept, flagged in images_all.csv)")

    # class filtering
    cls_count = Counter(r["class"] for r in rows if r["ok"])
    small = {c: n for c, n in cls_count.items() if n < cfg["min_class_total"]}
    if small:
        warn(f"   dropping classes with < {cfg['min_class_total']} images: {small}")
    usable = [i for i, r in enumerate(rows) if r["ok"] and r["class"] not in small]

    # groups: from annotation files (e.g. leaf grouping) + exact + near duplicates
    uf = _UF(len(rows))
    n_meta = 0
    for g in ref_groups:
        ids = [zip2idx.get(x.lower()) for x in g]
        ids = [i for i in ids if i is not None]
        for a in ids[1:]:
            uf.union(ids[0], a)
            n_meta += 1
    by_cls = defaultdict(list)
    for i in usable:
        by_cls[rows[i]["class"]].append(i)

    # dataset-2 subsampling (group-aware), before near-dup search
    if ds != "plantdoc":
        cap = cfg["dataset2"]["per_class_cap"]
        rng = random.Random(cfg["seed"])
        keep = []
        for c in sorted(by_cls):
            gmap = defaultdict(list)
            for i in by_cls[c]:
                gmap[uf.find(i)].append(i)
            gl = sorted(gmap.values(), key=lambda v: rows[v[0]]["rel"])
            rng.shuffle(gl)
            sel = []
            for g in gl:
                if len(sel) >= cap:
                    break
                sel.extend(g)
            keep.extend(sel)
        usable = sorted(keep)
        log(f"   subsampled to <= {cap} images/class (group-aware): {len(usable)} images")
    if TINY and ds == "plantdoc":
        rng = random.Random(1)
        keep = []
        cap = cfg.get("tiny_per_class", 14)
        tg = set(cfg["plantdoc_targets"]) if ds == "plantdoc" else set()
        for c in sorted(by_cls):
            ids = [i for i in usable if rows[i]["class"] == c]
            rng.shuffle(ids)
            keep.extend(ids[: (cap * 2 if c in tg else cap)])
        usable = sorted(keep)

    md5_first = {}
    n_exact = 0
    dropped = []
    for i in usable:
        m = rows[i]["md5"]
        if m in md5_first:
            j = md5_first[m]
            if rows[j]["class"] == rows[i]["class"]:
                dropped.append({"image": rows[i]["zip_name"], "reason": f"exact copy of {rows[j]['zip_name']}"})
                n_exact += 1
                continue
            uf.union(i, j)
        else:
            md5_first[m] = i
    dropped_set = {d["image"] for d in dropped}
    usable = [i for i in usable if rows[i]["zip_name"] not in dropped_set]
    dh = [r["dhash"] for r in rows]
    if ds == "plantdoc":
        pairs = _near_dup_pairs(dh, thumbs, usable, cfg["dedup"]["dhash_max_dist"], cfg["dedup"]["thumb_min_corr"])
    else:
        pairs = []
        cls_idx = defaultdict(list)
        for i in usable:
            cls_idx[rows[i]["class"]].append(i)
        for c, ids in cls_idx.items():
            pairs += _near_dup_pairs(dh, thumbs, ids, cfg["dedup"]["dhash_max_dist"], cfg["dedup"]["thumb_min_corr"])
    for a, b in pairs:
        uf.union(a, b)
    # conflicting labels inside a group -> exclude whole group
    gcls = defaultdict(set)
    for i in usable:
        gcls[uf.find(i)].add(rows[i]["class"])
    conflict = {g for g, cs in gcls.items() if len(cs) > 1}
    n_conf = 0
    for i in usable:
        if uf.find(i) in conflict:
            dropped.append({"image": rows[i]["zip_name"],
                            "reason": "same/near-same image appears with a different label: "
                                      + " | ".join(sorted(gcls[uf.find(i)]))})
            n_conf += 1
    usable = [i for i in usable if uf.find(i) not in conflict]
    log(f"   duplicates: {n_exact} exact copies removed, {len(pairs)} near-duplicate pairs grouped, "
        f"{n_meta} links from annotation files, {n_conf} images with conflicting labels removed")
    _write_csv(droot / "inspection" / "removed_duplicates.csv", dropped, ["image", "reason"])

    # cache classifier-size images
    size = cfg["classifier"]["img_cache"]
    cdir = droot / f"cache{size}"
    cdir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(droot / "images" / rows[i]["rel"]), str(cdir / f"{i:06d}.jpg"), size) for i in usable]
    log(f"Caching {len(jobs)} resized images ({size}px) for the classifiers...")
    cres = _pool_map(_cache_resized, jobs, _cpu_workers(cfg), "resize")
    failed = {d for d, ok, _ in cres if not ok}
    if failed:
        warn(f"   {len(failed)} images failed resizing and were excluded")

    final = []
    for i in usable:
        cp = str(cdir / f"{i:06d}.jpg")
        if cp in failed:
            continue
        r = rows[i]
        # paths are stored RELATIVE to the data folder, so the project folder can be moved
        final.append({"id": i, "class": r["class"], "group": uf.find(i), "rel": r["rel"],
                      "orig_split": r["orig_split"], "zip_name": r["zip_name"],
                      "path": f"{ds}/images/{r['rel']}", "cache": f"{ds}/cache{size}/{i:06d}.jpg",
                      "w": r["w"], "h": r["h"], "status": r["status"]})
    classes = sorted({r["class"] for r in final})
    counts = Counter(r["class"] for r in final)
    # targets
    if ds == "plantdoc":
        targets = [t for t in cfg["plantdoc_targets"]]
        miss = [t for t in targets if t not in counts]
        if miss:
            die(f"Target classes not found in PlantDoc: {miss}. Available: {classes}")
        target_rule = "fixed list (same 5 targets as the pilot study)"
    else:
        need = (cfg["budget"] + 2) / (1 - cfg["split"]["test"] - cfg["split"]["val"])
        diseased = [c for c in classes if "healthy" not in c.lower()]
        orig = Counter(rows[i]["class"] for i in range(len(rows)) if rows[i]["ok"])
        cand = sorted(diseased, key=lambda c: (orig[c], c))
        targets = [c for c in cand if counts[c] >= need][
                  : cfg["dataset2"]["n_targets"]]
        target_rule = (f"the {len(targets)} diseased classes with the fewest original images "
                       f"that still have enough images for {cfg['budget']} training seeds")
        if len(targets) < 2:
            die(f"Dataset 2: not enough eligible target classes ({targets}).")
    _write_csv(droot / "images_all.csv", [{k: v for k, v in r.items() if k != "thumb"} for r in rows],
               ["zip_name", "rel", "class", "orig_split", "ok", "status", "w", "h", "md5", "dhash"])
    _write_csv(droot / "images_final.csv", final, list(final[0].keys()))
    info = {
        "version": PIPELINE_VERSION, "tiny": TINY, "dataset": ds, "zip": str(zpath),
        "n_in_archive": len(rows), "n_bad": len(bad), "n_final": len(final),
        "classes": classes, "counts": dict(counts), "targets": targets, "target_rule": target_rule,
        "n_exact_dups": n_exact, "n_near_pairs": len(pairs), "n_label_conflicts": n_conf,
        "n_annotation_links": n_meta, "dropped_small_classes": small,
    }
    write_json(ready, info)
    log(f"Dataset '{ds}' ready: {len(final)} images, {len(classes)} classes, targets: {targets}")
    return info


def _local_dataset_archive(ctx: Ctx, ds: str, prefixes: list):
    """A dataset archive placed by hand in <script>/datasets (zip, tar, tar.gz). Tar is converted once."""
    folder = ROOT / "datasets"
    if not folder.is_dir():
        return None
    key = {"plantdoc": "plantdoc", "plantvillage": "plantvillage"}[ds]
    cands = [p for p in sorted(folder.iterdir()) if p.is_file() and key in p.name.lower().replace("-", "").replace("_", "")
             and (p.suffix.lower() == ".zip" or p.name.lower().endswith((".tar", ".tar.gz", ".tgz")))]
    for p in cands:
        if p.suffix.lower() == ".zip":
            if _zip_ok(p):
                log(f"Using local dataset file {p}")
                return p
            warn(f"   {p.name} is damaged; ignoring it")
            continue
        out = ctx.data / "downloads" / f"{ds}_from_tar.zip"
        if out.exists() and _zip_ok(out):
            log(f"Using local dataset file {p} (converted earlier)")
            return out
        try:
            import tarfile
            log(f"Converting {p.name} to ZIP (one time)...")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".part")
            first_parts = {x.split("/")[0] for x in prefixes}
            with tarfile.open(p, "r:*") as tf, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
                members = [m for m in tf.getmembers() if m.isfile()]
                names = [m.name.lstrip("./") for m in members]
                needs_top = sum(n.split("/")[0] in first_parts for n in names) > len(names) / 2
                for m, n in zip(members, names):
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    zf.writestr(("dataset/" + n) if needs_top else n, f.read())
            os.replace(tmp, out)
            return out
        except Exception as e:
            warn(f"   could not read {p.name}: {e}")
    return None


def _tiny_fake_plantvillage(ctx: Ctx, zpath: Path) -> None:
    """Developer test only: a small PlantVillage-shaped ZIP built from PlantDoc images."""
    if zpath.exists():
        return
    import uuid
    src = os.environ.get("PDC_PLANTDOC_ZIP") or str(ctx.data / "downloads" / "plantdoc.zip")
    rng = random.Random(3)
    names = ["Apple___Black_rot", "Apple___healthy", "Corn___Common_rust", "Grape___Esca",
             "Tomato___Early_blight", "Tomato___Leaf_Mold", "Tomato___healthy", "Potato___Late_blight"]
    zpath.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zs, zipfile.ZipFile(zpath, "w") as zd:
        imgs = [n for n in zs.namelist() if n.lower().endswith(".jpg")]
        rng.shuffle(imgs)
        k = 0
        groups = []
        for ci, c in enumerate(names):
            ids = []
            for j in range(22 + 3 * ci):
                u = str(uuid.UUID(int=rng.getrandbits(128)))
                fn = f"{u}___RS_HL {1000 + j}.JPG"
                zd.writestr(f"PlantVillage-Dataset-master/raw/color/{c}/{fn}", zs.read(imgs[k]))
                k += 1
                ids.append(fn)
            for j in range(0, 6, 2):
                groups.append(f"{ids[j]}\t{ids[j + 1]}")
        zd.writestr("PlantVillage-Dataset-master/leaf_grouping/groups.txt", "\n".join(groups))
        zd.writestr("PlantVillage-Dataset-master/README.md", "fake dataset for tests\n")


def _write_csv(path: Path, rows: list, cols: list) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def _read_csv(path: Path) -> list:
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_splits(ctx: Ctx, ds: str, info: dict) -> None:
    """Repeated group-aware stratified splits; seeds for the rare targets."""
    cfg = ctx.cfg
    sdir = ctx.data / ds / "splits"
    tag = f"v2_b{cfg['budget']}_t{cfg['split']['test']}_v{cfg['split']['val']}"
    rows = _read_csv(ctx.data / ds / "images_final.csv")
    classes = info["classes"]
    cidx = {c: i for i, c in enumerate(classes)}
    for r in range(cfg["replicates"]):
        out = sdir / f"r{r}_{tag}.csv"
        if out.exists():
            continue
        rng = random.Random(seed32(cfg["seed"], ds, "split", r))
        res = []
        for c in classes:
            items = [x for x in rows if x["class"] == c]
            groups = defaultdict(list)
            for x in items:
                groups[x["group"]].append(x)
            gl = [groups[k] for k in sorted(groups)]
            rng.shuffle(gl)
            n = len(items)
            n_test = max(1, round(n * cfg["split"]["test"]))
            n_val = max(1, round(n * cfg["split"]["val"]))
            assign, t, v = {}, 0, 0
            for g in gl:
                if t < n_test:
                    s = "test"; t += len(g)
                elif v < n_val:
                    s = "val"; v += len(g)
                else:
                    s = "train"
                for x in g:
                    assign[x["id"]] = s
            tr = [x for x in items if assign[x["id"]] == "train"]
            rng.shuffle(tr)
            if c in info["targets"] and len(tr) < cfg["budget"]:
                die(f"{ds} replicate {r}: target '{c}' has only {len(tr)} training images "
                    f"after the split, but budget={cfg['budget']}.")
            rank = {x["id"]: k for k, x in enumerate(tr)}
            for x in items:
                res.append({"id": x["id"], "class": c, "y": cidx[c], "split": assign[x["id"]],
                            "target": int(c in info["targets"]),
                            "seed_rank": rank.get(x["id"], -1) if c in info["targets"] else -1,
                            "path": x["path"], "cache": x["cache"]})
        _write_csv(out, res, list(res[0].keys()))
        cnt = Counter((x["split"]) for x in res)
        log(f"   {ds} split r{r}: train {cnt['train']}, val {cnt['val']}, test {cnt['test']}")


def split_path(ctx: Ctx, ds: str, r: int) -> Path:
    cfg = ctx.cfg
    tag = f"v2_b{cfg['budget']}_t{cfg['split']['test']}_v{cfg['split']['val']}"
    return ctx.data / ds / "splits" / f"r{r}_{tag}.csv"
