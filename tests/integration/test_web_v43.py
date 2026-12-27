"""Exercise the v4.3 release through the real API, database and recognition page."""

import base64
import csv
import importlib.util
import io
import shutil
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import numpy as np
import pytest
import streamlit as st
from PIL import Image
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from food_assistant.api.main import create_app
from food_assistant.config import PROJECT_ROOT, Settings
from food_assistant.persistence.seed import seed
from food_assistant.services.image_service import ImageService
from food_assistant.services.model_registry import ModelRegistry, Release
from food_assistant.v41.demo import load_demo, rank

SPEC = importlib.util.spec_from_file_location(
    "prepare_v43_web_release", PROJECT_ROOT / "scripts/prepare_v43_web_release.py"
)
packaging = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(packaging)
CFG = packaging.read(packaging.SETTINGS)
RUN = PROJECT_ROOT / packaging.read(PROJECT_ROOT / CFG["final_test"])["run"] / "run"
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not (RUN / "best.pth").is_file(), reason="v4.3 model unavailable"),
]


@pytest.fixture(scope="module")
def deployment(tmp_path_factory):
    """Publish the release into a temporary folder instead of the local deployment."""
    target = tmp_path_factory.mktemp("web") / "release"
    return packaging.prepare(PROJECT_ROOT, dict(CFG, output=str(target)))


@pytest.fixture(scope="module")
def pictures():
    """Read one val image for each of a few classes."""
    with (PROJECT_ROOT / "data/splits/v4.3-r1/val.csv").open(encoding="utf-8") as stream:
        rows = {row["class_key"]: row for row in csv.DictReader(stream)}
    root = PROJECT_ROOT / "data/raw/food-101"
    keys = ("edamame", "pho", "steak", "pizza")
    return {key: (root / rows[key]["relative_path"]).read_bytes() for key in keys}


@pytest.fixture
def web(pg_engine, deployment):
    """Serve the release with the 101-food catalog inside a rolled-back transaction."""
    from fastapi.testclient import TestClient

    with pg_engine.connect() as connection:
        transaction = connection.begin()
        factory = sessionmaker(
            bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint"
        )
        with factory.begin() as session:
            seed(session, PROJECT_ROOT / "data/nutrition/v3", PROJECT_ROOT / CFG["labels"])
        settings = Settings(
            _env_file=None,
            artifact_root=deployment / "models",
            model_pointer=deployment / "current.json",
            inference_device="cpu",
        )
        app = create_app(settings, engine=pg_engine)
        app.state.session_factory = factory
        with TestClient(app) as client:
            yield client
        transaction.rollback()


def test_release_matches_the_scored_model(deployment, pictures):
    """The packaged weights rank real images exactly like the evaluated export."""
    settings = Settings(
        _env_file=None,
        artifact_root=deployment / "models",
        model_pointer=deployment / "current.json",
        inference_device="cpu",
    )
    release, bundle = ModelRegistry(settings).load(), load_demo(RUN)
    for data in pictures.values():
        image = ImageService().validate_and_decode(data, "image/jpeg")
        expected = rank(image, bundle, 5)
        found = release.predict(image, 5)
        assert [p.class_key for p in found] == [key for key, _ in expected]
        assert [p.score for p in found] == pytest.approx([s for _, s in expected], abs=1e-6)


def test_changed_release_is_rejected(deployment, tmp_path):
    """Neither the packager nor the website accepts modified release files."""
    copy = tmp_path / "copy"
    shutil.copytree(deployment, copy)
    folder = next(copy.glob("models/*/*"))
    (folder / "labels.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        packaging.prepare(PROJECT_ROOT, dict(CFG, output=str(copy)))
    with pytest.raises(ValueError, match="integrity"):
        Release(folder)


def test_every_food_has_a_nutrition_estimate(web):
    """All 101 classes can be confirmed and estimated for a medium portion."""
    foods = web.get("/api/v1/foods").json()
    assert len(foods) == 101
    for food in foods:
        response = web.get(f"/api/v1/nutrition/{food['id']}", params={"portion": "medium"})
        assert response.status_code == 200, food["dataset_key"]
        assert float(response.json()["estimated_kcal"]) > 0, food["dataset_key"]


@pytest.mark.parametrize("top, doubtful", [(0.6, False), (0.59, True)])
def test_page_suggests_five_and_waits_when_doubtful(web, pictures, monkeypatch, top, doubtful):
    """A doubtful result needs an explicit choice before nutrition and saving."""
    upload = SimpleNamespace(name="a.jpg", type="image/jpeg", getvalue=lambda: pictures["pho"])
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    original = Release.predict

    def predict(self, image, top_k=3):
        ranked = original(self, image, top_k)
        return [ranked[0].model_copy(update={"score": top}), *ranked[1:]]

    def request(method, url, **kwargs):
        kwargs.pop("timeout", None)
        return web.request(method, urlsplit(url).path, **kwargs)

    monkeypatch.setattr(Release, "predict", predict)
    monkeypatch.setattr(httpx, "request", request)
    page = "from food_assistant.ui.pages.recognize import render\nrender()"
    app = AppTest.from_string(page, default_timeout=60).run()
    assert next(b for b in app.selectbox if b.label == "Mô hình").value == "production"
    next(b for b in app.button if b.label == "Phân tích").click().run()
    assert not app.exception and not app.error
    assert len(app.session_state["recognition_result"]["predictions"]) == 5
    assert bool(app.warning) is doubtful
    assert any(e.label == "Mô hình nhìn vào đâu?" for e in app.expander)
    saves = [b for b in app.button if b.label == "Xác nhận và lưu"]
    assert bool(saves) is not doubtful
    if doubtful:
        assert not app.metric
        foods = web.get("/api/v1/foods").json()
        chosen = next(f["id"] for f in foods if f["dataset_key"] == "pho")
        app.selectbox(key="confirmed_food").set_value(chosen).run()
    assert app.metric
    app.checkbox(key="confirm_food_checkbox").check().run()
    next(b for b in app.button if b.label == "Xác nhận và lưu").click().run()
    assert not app.exception and app.session_state["recognition_saved"]
    meal = web.get("/api/v1/meals/" + app.session_state["recognition_saved"]).json()
    assert float(meal["items"][0]["estimated_kcal"]) > 0


def test_noisy_and_dark_uploads_are_reported(web, pictures):
    """Noise is filtered and darkness flagged, while a normal photo is left alone."""
    image = np.asarray(ImageService().validate_and_decode(pictures["pizza"], "image/jpeg"))
    noisy, draw = image.copy(), np.random.default_rng(0).random(image.shape[:2])
    noisy[draw < 0.05], noisy[draw > 0.95] = 0, 255
    cases = ((image, False, False), (noisy, True, False), (image // 6, False, True))
    for pixels, denoised, dark in cases:
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, "PNG")
        files = {"file": ("a.png", stream.getvalue(), "image/png")}
        response = web.post("/api/v1/explanations", files=files, data={"model_name": "production"})
        assert response.status_code == 200, response.text
        found = response.json()
        assert (found["denoised"], found["dark"]) == (denoised, dark)
        overlay = Image.open(io.BytesIO(base64.b64decode(found["overlay_png"])))
        assert overlay.size == (224, 224)
        ranked = web.post(
            "/api/v1/predictions", files=files, data={"model_name": "production"}
        ).json()["predictions"]
        assert ranked[0]["class_key"] == found["class_key"]
        assert ranked[0]["score"] == pytest.approx(found["score"], abs=1e-4)


def test_model_list_shows_test_results(web):
    """The information page receives the official score with the release."""
    model = web.get("/api/v1/models").json()[0]
    assert model["production"] and model["dataset_version"] == "v4.3-r1"
    assert model["metrics_test"]["sample_count"] == 25184
    assert model["metrics_test"]["top1_accuracy"] == pytest.approx(0.8441, abs=1e-4)
    assert model["suggestions"] == 5 and model["confident_from"] == 0.6
