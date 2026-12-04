"""Executes the Colab notebook's code cells locally in SMOKE_TEST mode (no network, no Blender, CPU)."""
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("skimage")
NB = Path(__file__).parent.parent / "notebooks" / "meshforge_train_colab.ipynb"


def test_notebook_smoke(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MESHFORGE_REPO", str(NB.parent.parent))
    monkeypatch.setenv("MESHFORGE_WORK", str(tmp_path / "work"))
    monkeypatch.chdir(NB.parent.parent)
    ns = {}
    for c in json.loads(NB.read_text())["cells"]:
        if c["cell_type"] == "code":
            exec(compile("".join(c["source"]), "<cell>", "exec"), ns)
    work = tmp_path / "work"
    assert (work / "run" / "vae.pt").exists() and (work / "run" / "flow.pt").exists()
    assert (work / "meshforge_model.zip").exists()
    out = capsys.readouterr().out
    assert "iou" in out  # held-out eval cell ran
