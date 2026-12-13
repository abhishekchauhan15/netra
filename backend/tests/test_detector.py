"""The Mac's object detector (detector.py): scoring, the /api/detect endpoint, and the real model when it's downloaded."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import detector as det_mod
from app import main
from app.config import settings
from app.detector import MODEL_DIR, MODELS, Detector, DetectorError, postprocess

LABELS = {1: "person", 3: "car", 62: "chair"}


def jpeg(w=64, h=48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 130, 140)).save(buf, "JPEG")
    return buf.getvalue()


def test_postprocess_keeps_each_querys_best_class_above_the_bar():
    logits = np.full((300, 91), -10.0, dtype=np.float32)
    boxes = np.zeros((300, 4), dtype=np.float32)
    logits[0, 3], boxes[0] = 3.0, [0.5, 0.5, 0.2, 0.4]      # car, sigmoid 0.95
    logits[1, 62], boxes[1] = 0.0, [0.1, 0.9, 0.1, 0.1]     # chair, sigmoid 0.5
    logits[2, 1] = -1.0                                      # person, sigmoid 0.27: below the bar
    logits[3, 12] = 5.0                                      # an unused COCO id: skipped
    out = postprocess(boxes, logits, LABELS)
    assert [o["label"] for o in out] == ["car", "chair"]
    assert out[0]["score"] == pytest.approx(0.953, abs=1e-3)
    assert out[0]["box"] == [0.4, 0.3, 0.2, 0.4]               # centre/size -> corner/size
    assert out[1]["box"] == pytest.approx([0.05, 0.85, 0.1, 0.1])


def test_detect_endpoint_returns_objects(monkeypatch):
    monkeypatch.setattr(settings, "netra_server_detector", True)
    monkeypatch.setattr(det_mod.detector, "detect", lambda data: [{"label": "chair", "score": 0.9, "box": [0, 0, 1, 1]}])
    r = TestClient(main.app).post("/api/detect", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["objects"][0]["label"] == "chair" and "ms" in r.json()


def test_detect_endpoint_off_and_loading_are_readable(monkeypatch):
    client = TestClient(main.app)
    monkeypatch.setattr(settings, "netra_server_detector", False)
    r = client.post("/api/detect", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 404 and "off" in r.json()["error"]["message"]
    monkeypatch.setattr(settings, "netra_server_detector", True)

    def loading(data):
        raise DetectorError("The server's object detector is still loading. The phone's own detector is used meanwhile.")
    monkeypatch.setattr(det_mod.detector, "detect", loading)
    r = client.post("/api/detect", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 503 and "still loading" in r.json()["error"]["message"]


def test_detect_refuses_what_isnt_a_picture(tmp_path):
    d = Detector("dfine_s", tmp_path)
    d._session = object()   # pretend it's loaded: the image check comes first
    with pytest.raises(DetectorError) as e:
        d.detect(b"not a jpeg")
    assert e.value.status == 400


def test_not_loaded_says_why(tmp_path):
    d = Detector("dfine_s", tmp_path)
    d.error = "The server's object detector couldn't be downloaded. Check the Mac's internet and restart Netra."
    with pytest.raises(DetectorError, match="couldn't be downloaded"):
        d.detect(jpeg())


@pytest.mark.parametrize("name", ["dfine_m_obj2coco", "dfine_s_obj2coco", "dfine_s", "rfdetr_nano"])
def test_real_model_runs_on_a_plain_picture(name):
    if not (MODEL_DIR / f"{name}.onnx").exists():
        pytest.skip(f"{name} not downloaded (the first server start downloads the configured one)")
    d = Detector(name)
    d.load()
    assert d.ready, d.error
    out = d.detect(jpeg(384, 384))
    assert isinstance(out, list) and all(0 <= o["score"] <= 1 and len(o["box"]) == 4 for o in out)
    assert not {o["label"] for o in out} & {"motorbike", "sofa", "diningtable", "pottedplant"}   # COCO spellings only


def test_unknown_model_name_is_a_readable_error():
    with pytest.raises(ValueError, match="NETRA_DETECTOR_MODEL must be one of"):
        Detector("yolo")


def test_the_default_is_the_most_accurate_model_that_keeps_up():
    from app.config import Settings
    assert Settings.model_fields["netra_detector_model"].default == "dfine_m_obj2coco"
    assert Detector().name == "dfine_m_obj2coco" and Detector().repo == "onnx-community/dfine_m_obj2coco-ONNX"
    assert {"dfine_s", "dfine_s_obj2coco", "rfdetr_nano"} <= set(MODELS)   # the faster ones stay available
