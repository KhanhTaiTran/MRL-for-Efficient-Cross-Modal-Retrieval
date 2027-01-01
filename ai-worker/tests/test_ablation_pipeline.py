"""Offline tests for FashionGen Option-A F, FF, M training, extraction, and benchmarking."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ai_worker.benchmarks.ablation import compute_recall_fast, run_ablation_benchmark
from ai_worker.benchmarks.fashiongen import build_gt_index, compute_recall
from ai_worker.config import fashiongen as cfg
from ai_worker.config.ablation import RUN_GROUPS, RUN_ORDER, TRAINABLE_SPECS, resolve_run_names
from ai_worker.extraction.ablation import extract_ablation_run, verify_checkpoint_backbone
from ai_worker.training.ablation import train_single_run
from ai_worker.training.losses import MRL_InfoNCE_HardNeg_Loss, Matryoshka_InfoNCE_Loss


class _DummyDataset(Dataset):
    def __init__(self, n_items: int = 12):
        gen = torch.Generator().manual_seed(7)
        self.images = torch.randn(n_items, 3, 8, 8, generator=gen)
        self.ids = torch.randint(0, 100, (n_items, 8), generator=gen)
        self.masks = torch.ones((n_items, 8), dtype=torch.long)
        self.pids = [f"prod_{i // 2}" for i in range(n_items)]

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, idx: int):
        return self.images[idx], self.ids[idx], self.masks[idx], self.pids[idx]


def _collate(batch):
    imgs, ids, masks, pids = zip(*batch)
    return torch.stack(imgs), torch.stack(ids), torch.stack(masks), list(pids)


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_proj = nn.Linear(3 * 8 * 8, 512, bias=False)
        self.txt_proj = nn.Linear(8, 512, bias=False)

    def forward(self, images, input_ids, attention_mask):
        return self.extract_image_features(images), self.extract_text_features(input_ids, attention_mask)

    def extract_image_features(self, images, dim=None):
        out = self.img_proj(images.flatten(1))
        return out[:, :dim] if dim is not None else out

    def extract_text_features(self, input_ids, attention_mask, dim=None):
        out = self.txt_proj(input_ids.float())
        return out[:, :dim] if dim is not None else out


class AblationPipelineTests(unittest.TestCase):
    def test_option_a_backbone_and_eight_run_specs(self):
        self.assertEqual(cfg.CLIP_MODEL_NAME, "openai/clip-vit-base-patch16")
        self.assertEqual(len(TRAINABLE_SPECS), 8)
        self.assertEqual(len(RUN_ORDER), 8)
        self.assertEqual(len(RUN_GROUPS["ff"]), 6)
        self.assertEqual(TRAINABLE_SPECS["f_512"].hard_neg_ratio, 1.0)
        self.assertEqual(TRAINABLE_SPECS["f_512"].nesting_list, (512,))
        self.assertEqual(TRAINABLE_SPECS["m_all"].hard_neg_ratio, 1.0)
        self.assertEqual(TRAINABLE_SPECS["m_all"].nesting_list, (16, 32, 64, 128, 256, 512))
        self.assertEqual(TRAINABLE_SPECS["ff_64"].hard_neg_ratio, cfg.HARD_NEG_RATIO)
        self.assertEqual(TRAINABLE_SPECS["ff_64"].nesting_list, (64,))
        self.assertEqual(resolve_run_names(group="core"), ["ff_512", "ff_64", "ff_16", "f_512"])

    def test_hard_neg_ratio_one_matches_standard_infonce(self):
        torch.manual_seed(0)
        img = torch.randn(16, 512)
        txt = torch.randn(16, 512)
        for dims in ([512], [16, 32, 64, 128, 256, 512]):
            std_loss = Matryoshka_InfoNCE_Loss(nesting_list=dims, temperature=0.05)(img, txt)
            hn_loss = MRL_InfoNCE_HardNeg_Loss(
                nesting_list=dims, temperature=0.05, hard_neg_ratio=1.0
            )(img, txt)
            self.assertAlmostEqual(std_loss.item(), hn_loss.item(), places=5)

    def test_compute_recall_fast_matches_fashiongen_reference(self):
        torch.manual_seed(42)
        img = F.normalize(torch.randn(30, 64), dim=-1)
        txt = F.normalize(torch.randn(30, 64), dim=-1)
        pids = [f"p_{i // 3}" for i in range(30)]
        gt = build_gt_index(pids)

        ref = compute_recall(txt, img, pids, gt, ks=(1, 5, 10), batch_size=7)
        fast = compute_recall_fast(txt, img, pids, gt, ks=(1, 5, 10), batch_size=7)
        for k in (1, 5, 10):
            self.assertAlmostEqual(ref["recall"][k], fast["recall"][str(k)], places=12)

    def test_verify_checkpoint_backbone_rejects_b32_under_option_a(self):
        b32_state = {"clip.vision_model.embeddings.patch_embedding.weight": torch.zeros(768, 3, 32, 32)}
        with self.assertRaises(RuntimeError):
            verify_checkpoint_backbone(b32_state, "openai/clip-vit-base-patch16")
        b16_state = {"clip.vision_model.embeddings.patch_embedding.weight": torch.zeros(768, 3, 16, 16)}
        verify_checkpoint_backbone(b16_state, "openai/clip-vit-base-patch16")

    def test_train_resume_extract_and_benchmark_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_dir = root / "ckpts"
            emb_dir = root / "embs"
            out_dir = root / "out"

            train_ds = _DummyDataset(12)
            val_ds = _DummyDataset(12)
            train_loader = DataLoader(train_ds, batch_size=4, shuffle=False, drop_last=True, collate_fn=_collate)
            val_loader = DataLoader(val_ds, batch_size=6, shuffle=False, drop_last=False, collate_fn=_collate)

            # Simulate 1-epoch Colab run keeping latest.pt, then resume to epoch 2 with cleanup.
            first = train_single_run(
                spec=TRAINABLE_SPECS["ff_64"],
                checkpoint_dir=ckpt_dir,
                seed=42,
                epochs=1,
                batch_size=4,
                grad_accum=1,
                warmup_epochs=0,
                keep_latest=True,
                dataloaders=(train_loader, val_loader),
                model_factory=_DummyModel,
            )
            self.assertTrue((ckpt_dir / "ff_64" / "latest.pt").exists())
            self.assertEqual(len(first["epochs"]), 1)

            resumed = train_single_run(
                spec=TRAINABLE_SPECS["ff_64"],
                checkpoint_dir=ckpt_dir,
                seed=42,
                epochs=2,
                batch_size=4,
                grad_accum=1,
                warmup_epochs=0,
                keep_latest=False,
                overwrite=False,
                dataloaders=(train_loader, val_loader),
                model_factory=_DummyModel,
            )
            # Note: since first run finished epoch 1 with completed=True, overwrite=False skips.
            # Test actual mid-run resume by resetting completed=False in history.json.
            self.assertEqual(len(resumed["epochs"]), 1)

            hist_path = ckpt_dir / "ff_64" / "history.json"
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            hist["completed"] = False
            hist_path.write_text(json.dumps(hist), encoding="utf-8")

            resumed2 = train_single_run(
                spec=TRAINABLE_SPECS["ff_64"],
                checkpoint_dir=ckpt_dir,
                seed=42,
                epochs=2,
                batch_size=4,
                grad_accum=1,
                warmup_epochs=0,
                keep_latest=False,
                dataloaders=(train_loader, val_loader),
                model_factory=_DummyModel,
            )
            self.assertEqual([e["epoch"] for e in resumed2["epochs"]], [1, 2])
            self.assertFalse((ckpt_dir / "ff_64" / "latest.pt").exists())
            self.assertTrue((ckpt_dir / "ff_64" / "best.pt").exists())

            # Also train f_512 and mrl_h mock embeddings for benchmark tables.
            train_single_run(
                spec=TRAINABLE_SPECS["f_512"],
                checkpoint_dir=ckpt_dir,
                seed=42,
                epochs=1,
                batch_size=4,
                grad_accum=1,
                warmup_epochs=0,
                dataloaders=(train_loader, val_loader),
                model_factory=_DummyModel,
            )
            for run_name in ("zeroshot_b16", "ff_64", "f_512"):
                extract_ablation_run(
                    run_name=run_name,
                    checkpoint_dir=ckpt_dir,
                    emb_dir=emb_dir,
                    batch_size=6,
                    num_workers=0,
                    val_loader=val_loader,
                    model_factory=_DummyModel,
                )
            extract_ablation_run(
                run_name="mrl_h",
                checkpoint_path=ckpt_dir / "f_512" / "best.pt",
                checkpoint_dir=ckpt_dir,
                emb_dir=emb_dir,
                batch_size=6,
                num_workers=0,
                val_loader=val_loader,
                model_factory=_DummyModel,
            )

            report = run_ablation_benchmark(
                emb_dir=emb_dir,
                checkpoint_dir=ckpt_dir,
                out_dir=out_dir,
                runs=["zeroshot_b16", "f_512", "ff_64", "mrl_h"],
                batch_size=6,
            )
            self.assertIn("ff_64", report["runs"])
            self.assertIn("64", report["runs"]["ff_64"]["dims"])
            self.assertTrue((out_dir / "ablation_results.json").exists())
            self.assertTrue((out_dir / "table_ff_vs_mrl.tex").exists())
            self.assertTrue((out_dir / "table_ablation_prefix.tex").exists())

            # Verify provenance guard rejects mismatched backbone metadata.
            meta_path = emb_dir / "f_512_meta.json"
            bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            bad_meta["clip_model_name"] = "openai/clip-vit-base-patch32"
            meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_ablation_benchmark(
                    emb_dir=emb_dir,
                    checkpoint_dir=ckpt_dir,
                    out_dir=out_dir,
                    runs=["f_512"],
                    batch_size=6,
                    overwrite_cache=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
