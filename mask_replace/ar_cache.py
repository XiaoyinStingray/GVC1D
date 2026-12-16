#!/usr/bin/env python3
"""Disk cache for AR train/val item lists built from baseline trajectories."""
import hashlib
import os
from pathlib import Path

import torch

from mask_replace.run import log


def cache_key(args, files, role):
    h = hashlib.md5()
    for d in [args.train_part_dir] + list(getattr(args, "train_extra_parts", [])):
        h.update(Path(d).name.encode())
    names = [f.name for f in files]
    h.update(f"{len(names)}:{names[0] if names else ''}:{names[-1] if names else ''}".encode())
    q = "-".join(str(v) for v in args.train_qps)
    return (f"{role}_{h.hexdigest()[:8]}_train{args.train_clips}"
            f"_val{args.val_clips}_frames{args.train_frames}"
            f"_crop{args.train_crop}_q{q}_seed{args.seed}.pt")


def load_or_build_items(args, files, role, model, dlf, metric, rec, builder):
    """Load item cache if present (use_cache=1), else build and save."""
    cache_dir = Path(args.out_root) / "ar" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / cache_key(args, files, role)
    use_cache = int(getattr(args, "use_cache", 1))
    if use_cache and path.exists():
        try:
            log(f"loading cached {role} items: {path}")
            data = torch.load(path, map_location="cpu", weights_only=False)
            items = data["items"]
            if len(items) == data.get("n_items", -1):
                log(f"{role} cache loaded: {len(items)} items ({path.stat().st_size/1e9:.2f} GB)")
                rec.add(probe=f"{role}_cache", cached=True, n_items=len(items),
                        n_files=len(files), cache_path=str(path))
                return items
            log(f"WARN cached {role} item count mismatch, rebuilding")
        except Exception as e:
            log(f"WARN failed to load cache {path}: {e}; rebuilding")
    items = builder(args, files, model, dlf, metric, args.device, role, rec)
    if use_cache:
        tmp = path.with_suffix(".tmp")
        torch.save({
            "items": items,
            "n_items": len(items),
            "role": role,
            "files": [str(f) for f in files],
        }, tmp)
        os.replace(tmp, path)
        log(f"saved {role} cache: {path} "
            f"({len(items)} items, {path.stat().st_size/1e9:.2f} GB)")
    return items
