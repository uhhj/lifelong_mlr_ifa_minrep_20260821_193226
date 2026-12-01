"""Reuse the verified B1 installation transaction for the stability overlay."""

from pathlib import Path


NEW = ("b1_pairing.py", "b1_approach_motion.py")
REPLACE = ("b1_coupled_live.py", "runner.py")
PREFIX = ".b1-stability."


def transaction_source():
    prior = Path(__file__).parents[1] / "piper_b1_coupled_deploy_20261201/station.py"
    source = prior.read_text(encoding="utf-8")
    substitutions = (
        ('NEW = ("b1_coupled_approach.py", "b1_coupled_live.py", "b1_coupled_calibration.json")', f"NEW = {NEW!r}"),
        ('REPLACE = ("b1_height_preview.py", "runner.py")', f"REPLACE = {REPLACE!r}"),
        ('PREFIX = ".b1-coupled."', f"PREFIX = {PREFIX!r}"),
    )
    for before, after in substitutions:
        if source.count(before) != 1:
            raise ValueError("Unexpected installer baseline")
        source = source.replace(before, after)
    return source.encode("utf-8")
