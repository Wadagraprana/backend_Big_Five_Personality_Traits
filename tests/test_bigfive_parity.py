"""
Parity test: bundle .pth dari Kaggle + PersonalityModel backend harus menghasilkan
probabilitas yang sama dengan model di notebook (expected_probs di file parity).

Butuh torch + timm dan file ml_models/*.pth + ml_models/*_parity.pt (di-skip jika tidak ada).
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from app.ml.bigfive.model import BUNDLE_FORMAT, build_model, load_bundle
from config import get_config

MODELS_DIR = Path(__file__).resolve().parent.parent / "ml_models"
MODEL_PATH = Path(get_config().PERSONALITY_MODEL_PATH)
PARITY_FILES = sorted(MODELS_DIR.glob("*parity.pt"))

REQUIRED_KEYS = {
    "format_version", "stage", "config", "hparams", "swin_name", "n_frames", "temporal_heads", "temporal_layers",
    "state_dict", "traits", "emotion_order", "n_classes", "class_names", "quartiles", "preprocess",
    "imagenet_mean", "imagenet_std", "data_tag", "synthetic_labels", "metrics", "versions", "exported_at",
}

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason=f"model file tidak ada: {MODEL_PATH}")


@pytest.fixture(scope="module")
def bundle():
    return torch.load(MODEL_PATH, map_location="cpu", weights_only=True)


def test_bundle_schema(bundle):
    assert REQUIRED_KEYS <= set(bundle)
    assert bundle["format_version"] == BUNDLE_FORMAT
    assert bundle["n_classes"] == len(bundle["class_names"]) == bundle["config"]["n_classes"]
    assert len(bundle["traits"]) == 5
    assert bundle["emotion_order"] == ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def test_load_bundle_strict():
    model, meta = load_bundle(MODEL_PATH, "cpu")
    assert not model.training
    assert "state_dict" not in meta


@pytest.mark.skipif(not PARITY_FILES, reason="file *_parity.pt tidak ada di ml_models/")
def test_parity_with_notebook(bundle):
    from app.ml.bigfive.preprocess import to_tensor_array

    parity = torch.load(PARITY_FILES[0], map_location="cpu", weights_only=True)
    assert parity["stage"] == bundle["stage"]
    model = build_model(bundle)
    faces = parity["faces_uint8"].numpy()
    images = torch.stack([torch.from_numpy(to_tensor_array(f, bundle["imagenet_mean"], bundle["imagenet_std"])) for f in faces])
    with torch.no_grad():
        out = model(images.unsqueeze(0), parity["emotion"].unsqueeze(0), parity["arcface"].unsqueeze(0))
    got = torch.softmax(out["tar_logits"].float(), -1)[0]
    atol = 1e-2 if bundle.get("dtype") == "float16" else 1e-4
    assert torch.allclose(got, parity["expected_probs"].float(), atol=atol), (got - parity["expected_probs"]).abs().max()
