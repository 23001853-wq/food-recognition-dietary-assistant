"""Drive the v4.3 demo with controlled scores and with the real checkpoint."""

import csv
import json

import pytest
from streamlit.testing.v1 import AppTest

from food_assistant.config import PROJECT_ROOT
from food_assistant.v41 import demo

SETTINGS = json.loads((PROJECT_ROOT / "configs/v43/demo.json").read_text(encoding="utf-8"))
pytestmark = pytest.mark.skipif(
    not (PROJECT_ROOT / SETTINGS["export"] / "best.pth").is_file(), reason="Export unavailable"
)


def launch():
    return AppTest.from_file(str(PROJECT_ROOT / "scripts/demo_v43.py"), default_timeout=120).run()


@pytest.mark.parametrize("top, doubtful", [(0.6, False), (0.59, True)])
def test_doubt_warning_and_nutrition_follow_the_threshold(monkeypatch, top, doubtful):
    """Below the threshold the demo warns and waits for the user to pick the food."""
    ranked = [("pizza", top), ("sushi", 0.1), ("steak", 0.05), ("ramen", 0.03), ("pho", 0.02)]
    monkeypatch.setattr(demo, "rank", lambda *_: ranked)
    app = launch()
    assert not app.exception and not app.error and len(app.get("progress")) == 5
    assert bool(app.warning) is doubtful and len(app.metric) == (0 if doubtful else 4)
    if doubtful:
        app.selectbox[1].select("pizza").run()
        assert len(app.metric) == 4
        app.selectbox[1].select("ramen").run()
        assert len(app.metric) == 4 and not app.info


def test_every_class_has_reviewed_nutrition():
    """The configured catalog covers exactly the classes the model can return."""
    config = PROJECT_ROOT / SETTINGS["export"] / "config.json"
    labels = json.loads(config.read_text(encoding="utf-8"))["labels"]
    assert set(demo.references(PROJECT_ROOT / SETTINGS["nutrition"])) == set(labels)


def test_real_checkpoint_samples_and_uploads():
    """Real val samples and uploads are ranked; unreadable files stop the page."""
    app = launch()
    assert not app.exception and not app.error and len(app.get("progress")) == 5
    assert len(app.selectbox[0].options) == 101
    previous = app.session_state.sample
    app.button[0].click().run()
    assert not app.exception and app.session_state.sample != previous
    with (PROJECT_ROOT / SETTINGS["samples"]).open(encoding="utf-8", newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if r["class_key"] == "edamame")
    picture = PROJECT_ROOT / SETTINGS["raw"] / row["relative_path"]
    app.file_uploader[0].upload("photo.jpg", picture.read_bytes(), "image/jpeg").run()
    assert not app.exception and app.get("progress")[0].proto.text.startswith("Edamame")
    app.file_uploader[0].clear().upload("bad.jpg", b"not image data", "image/jpeg").run()
    assert not app.exception and app.error and not app.metric
