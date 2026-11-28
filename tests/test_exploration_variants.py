"""Guard tests for the exploration-study variants (dqn_eps10 ... dqn_eps60, configs/experiments/exploration.yaml)."""

from pathlib import Path

from perinv.runner import load_hparams
from perinv.train.train import base_algo

ENV = "configs/env/n1_k10.yaml"


def test_variants_map_to_dqn():
    assert base_algo("dqn_eps10") == "dqn" and base_algo("dqn_eps60") == "dqn"
    assert base_algo("dqn") == "dqn" and base_algo("maskppo") == "maskppo"


def test_variants_change_only_exploration_fraction():
    base, _ = load_hparams("dqn", ENV, Path("configs"))
    for pct in (10, 20, 30, 60):
        hp, _ = load_hparams(f"dqn_eps{pct}", ENV, Path("configs"))
        assert hp["exploration_fraction"] == pct / 100
        assert {k: v for k, v in hp.items() if k != "exploration_fraction"} == \
               {k: v for k, v in base.items() if k != "exploration_fraction"}
