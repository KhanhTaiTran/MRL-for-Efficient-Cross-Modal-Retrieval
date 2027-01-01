"""Declarative specs for FashionGen F, FF, M, and reference baselines."""
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from ai_worker.config import fashiongen as cfg

ALL_DIMS_DESC: Tuple[int, ...] = (512, 256, 128, 64, 32, 16)


@dataclass(frozen=True)
class AblationRunSpec:
    name: str
    role: str
    label: str
    nesting_list: Tuple[int, ...]
    hard_neg_ratio: float
    target_dim: Optional[int]
    eval_dims: Tuple[int, ...]
    priority: int
    trainable: bool = True


TRAINABLE_SPECS: Dict[str, AblationRunSpec] = {
    "ff_512": AblationRunSpec(
        name="ff_512",
        role="FF",
        label="FF@512 (r=0.5)",
        nesting_list=(512,),
        hard_neg_ratio=cfg.HARD_NEG_RATIO,
        target_dim=512,
        eval_dims=ALL_DIMS_DESC,
        priority=1,
    ),
    "ff_64": AblationRunSpec(
        name="ff_64",
        role="FF",
        label="FF@64 (r=0.5)",
        nesting_list=(64,),
        hard_neg_ratio=cfg.HARD_NEG_RATIO,
        target_dim=64,
        eval_dims=(64,),
        priority=2,
    ),
    "ff_16": AblationRunSpec(
        name="ff_16",
        role="FF",
        label="FF@16 (r=0.5)",
        nesting_list=(16,),
        hard_neg_ratio=cfg.HARD_NEG_RATIO,
        target_dim=16,
        eval_dims=(16,),
        priority=3,
    ),
    "ff_32": AblationRunSpec(
        name="ff_32",
        role="FF",
        label="FF@32 (r=0.5)",
        nesting_list=(32,),
        hard_neg_ratio=cfg.HARD_NEG_RATIO,
        target_dim=32,
        eval_dims=(32,),
        priority=4,
    ),
    "ff_128": AblationRunSpec(
        name="ff_128",
        role="FF",
        label="FF@128 (r=0.5)",
        nesting_list=(128,),
        hard_neg_ratio=cfg.HARD_NEG_RATIO,
        target_dim=128,
        eval_dims=(128,),
        priority=5,
    ),
    "ff_256": AblationRunSpec(
        name="ff_256",
        role="FF",
        label="FF@256 (r=0.5)",
        nesting_list=(256,),
        hard_neg_ratio=cfg.HARD_NEG_RATIO,
        target_dim=256,
        eval_dims=(256,),
        priority=6,
    ),
    "f_512": AblationRunSpec(
        name="f_512",
        role="F",
        label="F@512 (r=1.0, all negatives)",
        nesting_list=(512,),
        hard_neg_ratio=1.0,
        target_dim=512,
        eval_dims=ALL_DIMS_DESC,
        priority=7,
    ),
    "m_all": AblationRunSpec(
        name="m_all",
        role="M",
        label="MRL-M (r=1.0, all negatives)",
        nesting_list=tuple(cfg.NESTING_LIST),
        hard_neg_ratio=1.0,
        target_dim=None,
        eval_dims=ALL_DIMS_DESC,
        priority=8,
    ),
}

REFERENCE_SPECS: Dict[str, AblationRunSpec] = {
    "zeroshot_b32": AblationRunSpec(
        name="zeroshot_b32",
        role="Z",
        label="Zero-Shot CLIP ViT-B/32",
        nesting_list=(),
        hard_neg_ratio=1.0,
        target_dim=None,
        eval_dims=ALL_DIMS_DESC,
        priority=0,
        trainable=False,
    ),
    "mrl_h": AblationRunSpec(
        name="mrl_h",
        role="H",
        label="MRL-H (r=0.5, mrl_fashiongen_best)",
        nesting_list=tuple(cfg.NESTING_LIST),
        hard_neg_ratio=cfg.HARD_NEG_RATIO,
        target_dim=None,
        eval_dims=ALL_DIMS_DESC,
        priority=0,
        trainable=False,
    ),
}

ALL_SPECS: Dict[str, AblationRunSpec] = {**REFERENCE_SPECS, **TRAINABLE_SPECS}

RUN_ORDER: Tuple[str, ...] = tuple(
    spec.name for spec in sorted(TRAINABLE_SPECS.values(), key=lambda s: s.priority)
)

RUN_GROUPS: Dict[str, Tuple[str, ...]] = {
    "all": RUN_ORDER,
    "ff": ("ff_512", "ff_64", "ff_16", "ff_32", "ff_128", "ff_256"),
    "core": ("ff_512", "ff_64", "ff_16", "f_512"),
    "all_neg": ("f_512", "m_all"),
}


def resolve_run_names(
    runs: Optional[Iterable[str]] = None,
    group: Optional[str] = None,
) -> List[str]:
    """Resolve and deduplicate ordered trainable ablation run names."""
    selected: List[str] = []
    if group:
        if group not in RUN_GROUPS:
            raise ValueError(f"Unknown run group: {group!r}")
        selected.extend(RUN_GROUPS[group])
    if runs:
        for name in runs:
            if name not in TRAINABLE_SPECS:
                raise ValueError(
                    f"Unknown trainable run: {name!r}. Choices: {list(TRAINABLE_SPECS)}"
                )
            selected.append(name)
    if not selected:
        raise ValueError("Specify --run <name> [...] or --group <group>.")

    seen = set()
    ordered: List[str] = []
    for name in selected:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered
