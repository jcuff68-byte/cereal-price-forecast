"""Runs the Streamlit dashboard headlessly against a freshly built local lake."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("streamlit")
pytest.importorskip("plotly")


def test_dashboard_renders(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from cerealcast.config import load_config
    from cerealcast.pipeline import run
    from make_sample_data import make

    src = tmp_path / "cerial.csv"
    make().to_csv(src, index=False)
    cfg = load_config(ROOT / "config.yaml")
    cfg["source"]["path"] = str(src)
    cfg["local"]["root"] = str(tmp_path / "lake")
    cfg["model"].update(test_months=36, step_months=6)
    assert run(cfg, skip_eda=True)["status"] == "succeeded"

    monkeypatch.setenv("CEREAL_MODE", "local")
    monkeypatch.setenv("CEREAL_LAKE_ROOT", str(tmp_path / "lake"))
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception and not at.error
    assert len(at.metric) == 4
    at.selectbox[0].select("wheat").run()
    assert not at.exception and "Wheat" in at.subheader[0].value
