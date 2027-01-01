"""Controlled FashionGen training runner for F, FF, and M ablation baselines."""
import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from ai_worker.config import fashiongen as cfg
from ai_worker.config.ablation import (
    AblationRunSpec,
    RUN_GROUPS,
    TRAINABLE_SPECS,
    resolve_run_names,
)
from ai_worker.datasets.fashiongen import create_fashiongen_dataloaders
from ai_worker.models.mrl import MRL_CrossModal_Model
from ai_worker.training.losses import MRL_InfoNCE_HardNeg_Loss


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(filepath: Path) -> str:
    """Compute SHA-256 digest of a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with filepath.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _autocast_ctx(device: str):
    if device != "cuda":
        return contextlib.nullcontext()
    if hasattr(torch, "autocast"):
        return torch.autocast("cuda")
    return torch.cuda.amp.autocast()


def _make_scaler(device: str):
    enabled = device == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled) # type: ignore
    return torch.cuda.amp.GradScaler(enabled=enabled)


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = cfg.EARLY_STOP_PAT, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def step(self, val_loss: float) -> bool:
        """Update state with val_loss and return True if it is a new best."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    scaler,
    device: str,
    epoch: int,
    grad_accum: int,
    grad_clip: float,
    run_name: str,
) -> float:
    """Run one training epoch with gradient accumulation and AMP."""
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    pbar = tqdm(dataloader, desc=f"[{run_name}] Epoch {epoch} [Train]", leave=False)

    for batch_idx, (images, input_ids, attn_masks, _) in enumerate(pbar):
        images = images.to(device)
        input_ids = input_ids.to(device)
        attn_masks = attn_masks.to(device)

        with _autocast_ctx(device):
            img_embeds, txt_embeds = model(images, input_ids, attn_masks)
            loss = criterion(img_embeds, txt_embeds) / grad_accum

        scaler.scale(loss).backward()

        is_step = ((batch_idx + 1) % grad_accum == 0) or ((batch_idx + 1) == len(dataloader))
        if is_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(optimizer)
            scaler.update()
            # Only advance LR scheduler when GradScaler did not skip optimizer.step().
            if scale_before is None or scaler.get_scale() >= scale_before:
                scheduler.step()
            optimizer.zero_grad()

        step_loss = loss.item() * grad_accum
        total_loss += step_loss
        pbar.set_postfix(
            {"Loss": f"{step_loss:.4f}", "LR": f"{scheduler.get_last_lr()[0]:.2e}"}
        )

    return total_loss / max(1, len(dataloader))


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: str,
    epoch: int,
    run_name: str,
) -> float:
    """Evaluate average validation loss."""
    model.eval()
    total_loss = 0.0
    pbar = tqdm(dataloader, desc=f"[{run_name}] Epoch {epoch} [Val]", leave=False)

    for images, input_ids, attn_masks, _ in pbar:
        images = images.to(device)
        input_ids = input_ids.to(device)
        attn_masks = attn_masks.to(device)

        with _autocast_ctx(device):
            img_embeds, txt_embeds = model(images, input_ids, attn_masks)
            loss = criterion(img_embeds, txt_embeds)

        total_loss += loss.item()
        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

    if len(dataloader) == 0:
        return 0.0
    return total_loss / len(dataloader)


def _write_history(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def train_single_run(
    spec: AblationRunSpec,
    checkpoint_dir: str | Path = cfg.ABLATION_CKPT_DIR,
    seed: int = cfg.DEFAULT_SEED,
    epochs: int = cfg.NUM_EPOCHS,
    batch_size: int = cfg.BATCH_SIZE,
    grad_accum: int = cfg.GRAD_ACCUM,
    lr: float = cfg.LR,
    weight_decay: float = cfg.WEIGHT_DECAY,
    temperature: float = cfg.TEMPERATURE,
    warmup_epochs: int = cfg.WARMUP_EPOCHS,
    early_stop_patience: int = cfg.EARLY_STOP_PAT,
    grad_clip: float = cfg.GRAD_CLIP,
    val_subset_size: int = cfg.VAL_SUBSET_SIZE,
    num_workers: int = cfg.NUM_WORKERS,
    keep_latest: bool = False,
    overwrite: bool = False,
    dataloaders: Optional[Tuple[Any, Any]] = None,
    model_factory: Optional[Callable[[], nn.Module]] = None,
) -> Dict[str, Any]:
    """Train one F, FF, or M baseline model with resume and provenance tracking."""
    run_dir = Path(checkpoint_dir) / spec.name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = run_dir / "best.pt"
    latest_ckpt_path = run_dir / "latest.pt"
    history_path = run_dir / "history.json"

    if not overwrite and history_path.exists() and best_ckpt_path.exists():
        existing = json.loads(history_path.read_text(encoding="utf-8"))
        if existing.get("completed"):
            print(
                f"[Skip] '{spec.name}' already completed "
                f"(best_epoch={existing.get('best_epoch')}, best_val_loss={existing.get('best_val_loss'):.4f})."
            )
            return existing

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print("=" * 72)
    print(f"[Ablation] Run: {spec.name} | Role: {spec.role} | {spec.label}")
    print(
        f"           Backbone={cfg.CLIP_MODEL_NAME} | nesting={list(spec.nesting_list)} "
        f"| hard_neg_ratio={spec.hard_neg_ratio} | seed={seed}"
    )
    print(f"           Device={device} ({gpu_name}) | Checkpoint dir={run_dir}")
    print("=" * 72)

    if dataloaders is not None:
        train_loader, val_loader = dataloaders
    else:
        train_loader, val_loader = create_fashiongen_dataloaders(
            batch_size=batch_size,
            num_workers=num_workers,
            val_subset_size=val_subset_size,
            val_subset_seed=seed,
            train_seed=seed,
        )

    if model_factory is not None:
        model = model_factory().to(device)
    else:
        model = MRL_CrossModal_Model(model_name=cfg.CLIP_MODEL_NAME).to(device)

    criterion = MRL_InfoNCE_HardNeg_Loss(
        nesting_list=list(spec.nesting_list),
        temperature=temperature,
        hard_neg_ratio=spec.hard_neg_ratio,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = steps_per_epoch * warmup_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = _make_scaler(device)
    early_stopper = EarlyStopping(patience=early_stop_patience)

    start_epoch = 1
    epoch_records: List[Dict[str, Any]] = []
    best_epoch: Optional[int] = None
    total_train_seconds = 0.0

    if not overwrite and latest_ckpt_path.exists():
        print(f"[Resume] Loading state from {latest_ckpt_path}")
        checkpoint = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        early_stopper.best_loss = float(checkpoint["best_val_loss"])
        early_stopper.counter = int(checkpoint["early_stop_counter"])
        epoch_records = list(checkpoint.get("history", []))
        best_epoch = checkpoint.get("best_epoch")
        total_train_seconds = float(checkpoint.get("total_train_seconds", 0.0))
        print(
            f"         -> Resuming at epoch {start_epoch}/{epochs} "
            f"(best_val_loss={early_stopper.best_loss:.4f}, counter={early_stopper.counter}/{early_stopper.patience})"
        )

    def build_summary(completed: bool, stopped_early: bool) -> Dict[str, Any]:
        best_sha = sha256_file(best_ckpt_path) if best_ckpt_path.exists() else None
        return {
            "run_name": spec.name,
            "role": spec.role,
            "label": spec.label,
            "clip_model_name": cfg.CLIP_MODEL_NAME,
            "nesting_list": list(spec.nesting_list),
            "target_dim": spec.target_dim,
            "eval_dims": list(spec.eval_dims),
            "hard_neg_ratio": spec.hard_neg_ratio,
            "seed": seed,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "lr": lr,
            "weight_decay": weight_decay,
            "temperature": temperature,
            "num_epochs": epochs,
            "warmup_epochs": warmup_epochs,
            "early_stop_patience": early_stop_patience,
            "grad_clip": grad_clip,
            "val_subset_size": val_subset_size,
            "device": device,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "best_epoch": best_epoch,
            "best_val_loss": None if early_stopper.best_loss == float("inf") else round(early_stopper.best_loss, 6),
            "best_ckpt_path": str(best_ckpt_path),
            "best_ckpt_sha256": best_sha,
            "completed": completed,
            "stopped_early": stopped_early,
            "total_train_seconds": round(total_train_seconds, 2),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "epochs": epoch_records,
        }

    stopped_early = False
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            scaler=scaler,
            device=device,
            epoch=epoch,
            grad_accum=grad_accum,
            grad_clip=grad_clip,
            run_name=spec.name,
        )
        val_loss = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            run_name=spec.name,
        )
        epoch_seconds = time.perf_counter() - t0
        total_train_seconds += epoch_seconds

        is_best = early_stopper.step(val_loss)
        if is_best:
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt_path)

        epoch_records.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "lr": float(scheduler.get_last_lr()[0]),
                "epoch_seconds": round(epoch_seconds, 2),
                "is_best": is_best,
            }
        )

        best_tag = " *BEST*" if is_best else ""
        print(
            f"[{spec.name}] Epoch {epoch:>2}/{epochs} | "
            f"Train={train_loss:.4f} | Val={val_loss:.4f}{best_tag} | "
            f"Time={epoch_seconds:.1f}s | ES={early_stopper.counter}/{early_stopper.patience}"
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": early_stopper.best_loss,
                "early_stop_counter": early_stopper.counter,
                "best_epoch": best_epoch,
                "total_train_seconds": total_train_seconds,
                "history": epoch_records,
            },
            latest_ckpt_path,
        )
        _write_history(history_path, build_summary(completed=False, stopped_early=False))

        if early_stopper.early_stop:
            stopped_early = True
            print(
                f"[{spec.name}] Early stopping triggered at epoch {epoch} "
                f"(no improvement for {early_stop_patience} epochs)."
            )
            break

    summary = build_summary(completed=True, stopped_early=stopped_early)
    _write_history(history_path, summary)

    if not keep_latest and latest_ckpt_path.exists() and best_ckpt_path.exists():
        latest_ckpt_path.unlink()
        print(f"[{spec.name}] Cleaned up resume bundle {latest_ckpt_path.name} to save Drive space.")

    print(
        f"[Done] {spec.name}: best_epoch={summary['best_epoch']}, "
        f"best_val_loss={summary['best_val_loss']}, total_time={total_train_seconds / 60:.1f} min\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FashionGen F, FF, and M ablation baselines")
    parser.add_argument(
        "--run",
        nargs="+",
        choices=list(TRAINABLE_SPECS.keys()),
        default=None,
        help="Specific run name(s), e.g. --run ff_512 ff_64",
    )
    parser.add_argument(
        "--group",
        choices=list(RUN_GROUPS.keys()),
        default=None,
        help="Predefined run group: all (8 runs), ff (6 FF dims), core (ff_512, ff_64, ff_16, f_512), all_neg (f_512, m_all)",
    )
    parser.add_argument("--checkpoint_dir", type=str, default=cfg.ABLATION_CKPT_DIR)
    parser.add_argument("--emb_dir", type=str, default=cfg.ABLATION_EMB_DIR)
    parser.add_argument("--seed", type=int, default=cfg.DEFAULT_SEED)
    parser.add_argument("--epochs", type=int, default=cfg.NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--grad_accum", type=int, default=cfg.GRAD_ACCUM)
    parser.add_argument("--lr", type=float, default=cfg.LR)
    parser.add_argument("--weight_decay", type=float, default=cfg.WEIGHT_DECAY)
    parser.add_argument("--temperature", type=float, default=cfg.TEMPERATURE)
    parser.add_argument("--warmup_epochs", type=int, default=cfg.WARMUP_EPOCHS)
    parser.add_argument("--early_stop_patience", type=int, default=cfg.EARLY_STOP_PAT)
    parser.add_argument("--grad_clip", type=float, default=cfg.GRAD_CLIP)
    parser.add_argument("--val_subset_size", type=int, default=cfg.VAL_SUBSET_SIZE)
    parser.add_argument("--num_workers", type=int, default=cfg.NUM_WORKERS)
    parser.add_argument("--keep_latest", action="store_true", help="Keep latest.pt optimizer state after completion")
    parser.add_argument("--overwrite", action="store_true", help="Retrain even if history.json marks run completed")
    parser.add_argument(
        "--extract_after_train",
        action="store_true",
        help="Immediately extract 32,528 validation features after each run finishes",
    )
    args = parser.parse_args()

    try:
        run_names = resolve_run_names(runs=args.run, group=args.group)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"[Plan] Scheduled {len(run_names)} ablation run(s): {run_names}")
    for name in run_names:
        spec = TRAINABLE_SPECS[name]
        summary = train_single_run(
            spec=spec,
            checkpoint_dir=args.checkpoint_dir,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            weight_decay=args.weight_decay,
            temperature=args.temperature,
            warmup_epochs=args.warmup_epochs,
            early_stop_patience=args.early_stop_patience,
            grad_clip=args.grad_clip,
            val_subset_size=args.val_subset_size,
            num_workers=args.num_workers,
            keep_latest=args.keep_latest,
            overwrite=args.overwrite,
        )
        if args.extract_after_train:
            from ai_worker.extraction.ablation import extract_ablation_run

            extract_ablation_run(
                run_name=name,
                checkpoint_path=Path(summary["best_ckpt_path"]),
                emb_dir=args.emb_dir,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
