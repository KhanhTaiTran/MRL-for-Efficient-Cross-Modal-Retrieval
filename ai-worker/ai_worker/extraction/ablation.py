"""Extract 512D FashionGen validation features for F, FF, M, MRL-H, and Zero-Shot baselines."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from ai_worker.config import fashiongen as cfg
from ai_worker.config.ablation import ALL_SPECS, RUN_ORDER
from ai_worker.datasets.fashiongen import create_fashiongen_dataloaders
from ai_worker.models.mrl import MRL_CrossModal_Model
from ai_worker.training.ablation import sha256_file


def verify_checkpoint_backbone(state_dict: Dict[str, torch.Tensor], expected_model_name: str) -> None:
    """Verify checkpoint patch embedding matches expected CLIP backbone."""
    weight = state_dict.get("clip.vision_model.embeddings.patch_embedding.weight")
    if weight is None:
        return
    patch = tuple(weight.shape[-2:])
    expected_patch = (32, 32) if "patch32" in expected_model_name else (16, 16)
    if patch != expected_patch:
        raise RuntimeError(
            f"Backbone mismatch: expected {expected_model_name} (patch {expected_patch}), "
            f"but checkpoint has patch {patch}."
        )


def _load_model_for_extraction(
    checkpoint_path: Optional[Path],
    device: str,
    model_factory: Optional[Callable[[], nn.Module]] = None,
) -> Tuple[nn.Module, Optional[str]]:
    model = (
        model_factory().to(device)
        if model_factory is not None
        else MRL_CrossModal_Model(model_name=cfg.CLIP_MODEL_NAME).to(device)
    )
    ckpt_sha = None
    if checkpoint_path is not None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        raw = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
        verify_checkpoint_backbone(state, cfg.CLIP_MODEL_NAME)
        model.load_state_dict(state)
        ckpt_sha = sha256_file(checkpoint_path)
        print(f"-> Loaded checkpoint: {checkpoint_path} (sha256={ckpt_sha[:12]}...)")
    else:
        print(f"-> Using pretrained zero-shot CLIP weights ({cfg.CLIP_MODEL_NAME}).")

    model.eval()
    return model, ckpt_sha


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _should_skip_existing(
    img_path: Path,
    txt_path: Path,
    pid_path: Path,
    meta_path: Path,
    checkpoint_path: Optional[Path],
) -> bool:
    if not (img_path.exists() and txt_path.exists() and pid_path.exists() and meta_path.exists()):
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("clip_model_name") != cfg.CLIP_MODEL_NAME:
        return False
    if checkpoint_path is not None and checkpoint_path.exists():
        if meta.get("checkpoint_sha256") != sha256_file(checkpoint_path):
            return False
    return True


def extract_ablation_run(
    run_name: str,
    checkpoint_path: Optional[str | Path] = None,
    checkpoint_dir: str | Path = cfg.ABLATION_CKPT_DIR,
    emb_dir: str | Path = cfg.ABLATION_EMB_DIR,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    overwrite: bool = False,
    val_loader=None,
    model_factory: Optional[Callable[[], nn.Module]] = None,
) -> Dict[str, Any]:
    """Extract and persist 512D validation features with provenance metadata."""
    if run_name not in ALL_SPECS:
        raise ValueError(f"Unknown ablation run: {run_name!r}. Choices: {list(ALL_SPECS)}")
    spec = ALL_SPECS[run_name]

    resolved_ckpt: Optional[Path]
    if run_name == "zeroshot_b32":
        resolved_ckpt = None
    elif checkpoint_path is not None:
        resolved_ckpt = Path(checkpoint_path)
    elif run_name == "mrl_h":
        resolved_ckpt = Path(cfg.BEST_CKPT)
    else:
        resolved_ckpt = Path(checkpoint_dir) / run_name / "best.pt"

    emb_root = Path(emb_dir)
    emb_root.mkdir(parents=True, exist_ok=True)
    img_path = emb_root / f"{run_name}_img.pt"
    txt_path = emb_root / f"{run_name}_txt.pt"
    pid_path = emb_root / "product_ids.json"
    meta_path = emb_root / f"{run_name}_meta.json"

    if not overwrite and _should_skip_existing(img_path, txt_path, pid_path, meta_path, resolved_ckpt):
        print(f"[Skip] Embeddings for '{run_name}' already exist and match current checkpoint.")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bs = batch_size if batch_size is not None else (128 if device == "cuda" else 32)
    nw = num_workers if num_workers is not None else (2 if device == "cuda" else 0)

    print(f"\n[Extract] Run={run_name} ({spec.label}) | Device={device}")
    model, ckpt_sha = _load_model_for_extraction(resolved_ckpt, device, model_factory=model_factory)

    if val_loader is None:
        _, val_loader = create_fashiongen_dataloaders(batch_size=bs, num_workers=nw)

    n_items = len(val_loader.dataset) # type: ignore
    print(f"-> Extracting 512D features for {n_items:,} validation samples...")

    all_img: List[torch.Tensor] = []
    all_txt: List[torch.Tensor] = []
    all_pids: List[str] = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for batch_idx, (images, input_ids, attn_masks, product_ids) in enumerate(val_loader):
            images = images.to(device)
            input_ids = input_ids.to(device)
            attn_masks = attn_masks.to(device)

            all_img.append(model.extract_image_features(images).cpu()) # type: ignore
            all_txt.append(model.extract_text_features(input_ids, attn_masks).cpu()) # type: ignore
            all_pids.extend(str(pid) for pid in product_ids)

            if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(val_loader):
                done = min((batch_idx + 1) * bs, n_items)
                elapsed = time.perf_counter() - t0
                print(
                    f"   [{done:>6}/{n_items}] {done / max(1, n_items) * 100:5.1f}%  "
                    f"elapsed={elapsed / 60:.1f}min",
                    end="\r",
                )

    print()
    final_img = torch.cat(all_img, dim=0).float()
    final_txt = torch.cat(all_txt, dim=0).float()
    elapsed = time.perf_counter() - t0

    torch.save(final_img, img_path)
    torch.save(final_txt, txt_path)
    if not pid_path.exists() or overwrite:
        tmp_pid = pid_path.with_suffix(".json.tmp")
        tmp_pid.write_text(json.dumps(all_pids), encoding="utf-8")
        os.replace(tmp_pid, pid_path)

    val_csv_path = Path(cfg.VAL_CSV)
    meta = {
        "run_name": run_name,
        "role": spec.role,
        "label": spec.label,
        "clip_model_name": cfg.CLIP_MODEL_NAME,
        "checkpoint_path": str(resolved_ckpt) if resolved_ckpt is not None else None,
        "checkpoint_sha256": ckpt_sha,
        "val_csv": str(val_csv_path),
        "val_csv_sha256": sha256_file(val_csv_path) if val_csv_path.exists() else None,
        "num_items": int(final_img.shape[0]),
        "full_dim": int(final_img.shape[1]),
        "num_products": len(set(all_pids)),
        "image_features_path": str(img_path),
        "text_features_path": str(txt_path),
        "product_ids_path": str(pid_path),
        "image_features_sha256": sha256_file(img_path),
        "text_features_sha256": sha256_file(txt_path),
        "product_ids_sha256": sha256_file(pid_path),
        "extract_seconds": round(elapsed, 2),
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(meta_path, meta)
    print(f"[Saved] {img_path.name}, {txt_path.name} ({elapsed / 60:.1f} min)")
    return meta


def discover_available_runs(checkpoint_dir: str | Path, include_refs: bool = True) -> List[str]:
    """List runs that currently have extractable checkpoints (plus reference baselines)."""
    ckpt_root = Path(checkpoint_dir)
    names: List[str] = []
    if include_refs:
        names.append("zeroshot_b32")
        if Path(cfg.BEST_CKPT).exists():
            names.append("mrl_h")
    for name in RUN_ORDER:
        if (ckpt_root / name / "best.pt").exists():
            names.append(name)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract FashionGen validation embeddings for ablation runs")
    parser.add_argument(
        "--run",
        nargs="+",
        choices=list(ALL_SPECS.keys()),
        default=None,
        help="Run(s) to extract (e.g. zeroshot_b32 mrl_h ff_512 ff_64)",
    )
    parser.add_argument(
        "--all_available",
        action="store_true",
        help="Extract all checkpoints found in --checkpoint_dir plus zeroshot_b32/mrl_h",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint override (single --run only)")
    parser.add_argument("--checkpoint_dir", type=str, default=cfg.ABLATION_CKPT_DIR)
    parser.add_argument("--emb_dir", type=str, default=cfg.ABLATION_EMB_DIR)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.checkpoint and (not args.run or len(args.run) != 1):
        parser.error("--checkpoint requires exactly one --run name.")

    if args.all_available:
        targets: Iterable[str] = discover_available_runs(args.checkpoint_dir)
    elif args.run:
        targets = args.run
    else:
        parser.error("Specify --run <name> [...] or --all_available.")

    for name in targets:
        extract_ablation_run(
            run_name=name,
            checkpoint_path=args.checkpoint,
            checkpoint_dir=args.checkpoint_dir,
            emb_dir=args.emb_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
