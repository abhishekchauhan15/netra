"""Object detection on this Mac for the phone's guide mode, run with ONNX Runtime on the CPU.

The phone keeps its own small detector for instant warnings; this bigger one corrects what things are called
("motorcycle" was a plastic-covered office chair, 2026-12-12).

Models (NETRA_DETECTOR_MODEL), measured on an M3 Pro (CPU) with 9 Indian street/indoor photos. 2026-12-13: scored
against D-FINE-X Objects365 (the most accurate, ~59 COCO AP, too slow at ~0.7 s) as the reference, same label + IoU >= 0.5:
- dfine_m_obj2coco (default): D-FINE medium pre-trained on Objects365, Apache-2.0, 79 MB, p50 187 / p90 208 ms (40 runs).
  Found 87% of the reference's objects (97% of its sure ones), fewest false extras (8); the only one besides the
  reference to call the plastic-covered office chair a chair (the small ones: "toilet" / "sink").
- dfine_s_obj2coco: D-FINE small, Objects365, Apache-2.0, 42 MB, p50 91 / p90 105 ms. 86%, 11 extras: the pick if the
  Mac is busy (twice as fast as medium).
- dfine_s: D-FINE small, COCO only, Apache-2.0, 40 MB, p50 95 / p90 116 ms. 80%, 17 extras (the default until
  2026-12-13). Found 10 of ~10 people at a bus stand (RF-DETR nano: 3); almost as good on the phone's 384 px pictures.
- rfdetr_nano: RF-DETR nano, Apache-2.0, 103 MB, ~100 ms. Fewer people, but less sure about indoor fixtures.
D-FINE large (95%) took p90 ~450 ms and D-FINE medium COCO p90 ~280 ms: too slow for the phone's ~2 pictures a second.
RF-DETR small/medium and RT-DETRv2-r18 were slower and no better (2026-12-12). CoreML was slower than the CPU (dfine_s
p50 182 ms, medium 310 ms): it takes only part of these models. MediaPipe EfficientDet-Lite2 (~34 COCO AP, the phone's
kind of model) is far behind all of these (D-FINE small ~48, medium Objects365 ~55).

The model file is downloaded once into backend/data/models (git-ignored).
"""

import io
import json
import logging
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OrtFail, InvalidProtobuf
from PIL import Image, UnidentifiedImageError

from .config import BACKEND_DIR, settings

log = logging.getLogger("netra.detector")

MODEL_DIR = BACKEND_DIR / "data" / "models"
# Input size from each model's preprocessor_config.json (rescale 1/255, no normalising, squashed to a square).
MODELS = {
    "dfine_m_obj2coco": {"repo": "onnx-community/dfine_m_obj2coco-ONNX", "size": 640},
    "dfine_s_obj2coco": {"repo": "onnx-community/dfine_s_obj2coco-ONNX", "size": 640},
    "dfine_s": {"repo": "onnx-community/dfine_s_coco-ONNX", "size": 640},
    "rfdetr_nano": {"repo": "onnx-community/rfdetr_nano-ONNX", "size": 384},
}
# D-FINE's label file uses the older Pascal-VOC spellings; the phone uses COCO's.
LABEL_FIX = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch", "pottedplant": "potted plant",
             "diningtable": "dining table", "tvmonitor": "tv"}
MIN_SCORE = 0.35              # below this the guesses were noise on the test photos ("sink 0.36" for the chair)
MAX_RESULTS = 25


class DetectorError(Exception):
    def __init__(self, message: str, status: int = 503):
        super().__init__(message)
        self.message = message
        self.status = status


class Detector:
    def __init__(self, name: str = "dfine_m_obj2coco", model_dir: Path = MODEL_DIR):
        if name not in MODELS:
            raise ValueError(f"Unknown detector model {name!r}; NETRA_DETECTOR_MODEL must be one of {', '.join(MODELS)}.")
        self.name, self.repo, self.size = name, MODELS[name]["repo"], MODELS[name]["size"]
        self.model_file, self.config_file = model_dir / f"{name}.onnx", model_dir / f"{name}.config.json"
        self._session: ort.InferenceSession | None = None
        self._labels: dict[int, str] = {}
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()   # one picture at a time: parallel runs only slow each other down
        self.error = ""                      # why it isn't available, in plain words

    @property
    def ready(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        """Download (first time) and open the model. Safe to call from several threads; failures are kept in .error."""
        with self._load_lock:
            if self._session is not None:
                return
            try:
                self._download()
                raw = json.loads(self.config_file.read_text("utf-8"))["id2label"]
                self._labels = {int(k): LABEL_FIX.get(v, v) for k, v in raw.items()}
                self._session = ort.InferenceSession(str(self.model_file), providers=["CPUExecutionProvider"])
                self.error = ""
                log.info("detector ready: %s (%d labels)", self.model_file.name, len(self._labels))
            except httpx.HTTPError as e:
                self.error = "The server's object detector couldn't be downloaded. Check the Mac's internet and restart Netra."
                log.error("Couldn't download the detector model from %s", self.repo, exc_info=e)
            except (OSError, KeyError, ValueError, OrtFail, InvalidProtobuf) as e:
                # A half-written download or a broken file: delete it so the next start fetches it again.
                self.error = "The server's object detector file is damaged; it will be downloaded again at the next start."
                log.error("Couldn't open the detector model %s; deleting it", self.model_file, exc_info=e)
                self.model_file.unlink(missing_ok=True)

    def _download(self) -> None:
        self.model_file.parent.mkdir(parents=True, exist_ok=True)
        base = f"https://huggingface.co/{self.repo}/resolve/main"
        for url, path in ((f"{base}/config.json", self.config_file), (f"{base}/onnx/model.onnx", self.model_file)):
            if path.exists() and path.stat().st_size > 0:
                continue
            log.info("downloading %s", url)
            tmp = path.with_suffix(path.suffix + ".part")
            with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(30, read=120)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
            tmp.replace(path)

    def detect(self, jpeg: bytes) -> list[dict]:
        """Things in the picture: [{label, score, box: [x, y, w, h] as shares of the picture}], most certain first."""
        if self._session is None:
            raise DetectorError(self.error or "The server's object detector is still loading. The phone's own detector is used meanwhile.")
        try:
            image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            raise DetectorError("The picture sent for detection couldn't be read as an image.", 400) from e
        pixels = preprocess(image, self.size)
        with self._run_lock:
            boxes, logits = self._session.run(["pred_boxes", "logits"], {"pixel_values": pixels})
        return postprocess(boxes[0], logits[0], self._labels)


def preprocess(image: Image.Image, size: int) -> np.ndarray:
    """RGB picture -> 1 x 3 x size x size float32 in 0..1 (what the models were exported with)."""
    arr = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)[None]


def postprocess(boxes: np.ndarray, logits: np.ndarray, labels: dict[int, str], min_score: float = MIN_SCORE) -> list[dict]:
    """boxes: Nx4 (centre x, centre y, w, h, shares), logits: N x classes. Each query keeps its best class (sigmoid)."""
    scores = 1 / (1 + np.exp(-logits))
    best = scores.argmax(axis=1)
    best_score = scores[np.arange(len(best)), best]
    out = []
    for i in np.argsort(-best_score):
        score, cls = float(best_score[i]), int(best[i])
        if score < min_score or len(out) >= MAX_RESULTS:
            break
        if cls not in labels:   # COCO's unused ids
            continue
        cx, cy, w, h = (float(v) for v in boxes[i])
        x, y = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        out.append({"label": labels[cls], "score": round(score, 3),
                    "box": [round(x, 4), round(y, 4), round(min(w, 1 - x), 4), round(min(h, 1 - y), 4)]})
    return out


detector = Detector(settings.netra_detector_model)


def warm_up() -> None:
    """Load at server start, in a thread: the first start downloads the model (40-103 MB)."""
    t0 = time.perf_counter()
    detector.load()
    if detector.ready:
        log.info("detector %s loaded in %d ms", detector.name, (time.perf_counter() - t0) * 1000)
