import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision
import torchxrayvision as xrv

_VISION_MODEL = None


def get_vision_model():
    """Load DenseNet-121 chest X-ray weights once and reuse across calls."""
    global _VISION_MODEL
    if _VISION_MODEL is None:
        model = xrv.models.DenseNet(weights="densenet121-res224-all")
        model.eval()
        _VISION_MODEL = model
    return _VISION_MODEL


def preprocess_xray(image_path):
    """Convert a standard 8-bit JPG/PNG chest X-ray to a (1, 1, 224, 224) tensor."""
    pil_img = Image.open(image_path).convert("L")
    img = np.asarray(pil_img, dtype=np.float32)
    img = xrv.datasets.normalize(img, 255)
    img = img[None, ...]

    transform = torchvision.transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224),
    ])
    img = transform(img)
    return torch.from_numpy(img).unsqueeze(0).float()


def analyze_chest_xray(image_path, pneumonia_threshold=0.50):
    """
    Run offline multi-pathology classification on a chest X-ray image.

    Returns:
        {
            "predicted_diagnosis": str,
            "pneumonia_probability": float,
            "top_findings": list[dict]
        }
    """
    model = get_vision_model()
    tensor = preprocess_xray(image_path)

    with torch.no_grad():
        outputs = model(tensor)[0].detach().cpu().numpy()

    scores = {
        label: round(float(score), 4)
        for label, score in zip(model.pathologies, outputs)
        if label
    }

    pneumonia_prob = scores.get("Pneumonia", 0.0)
    consolidation_prob = scores.get("Consolidation", 0.0)
    opacity_prob = scores.get("Lung Opacity", 0.0)

    if pneumonia_prob >= pneumonia_threshold or (
        pneumonia_prob >= 0.42 and max(consolidation_prob, opacity_prob) >= 0.55
    ):
        predicted_diagnosis = "Community-acquired pneumonia"
    else:
        top_label, top_val = max(scores.items(), key=lambda kv: kv[1])
        if top_val >= 0.60:
            predicted_diagnosis = f"Possible {top_label} (review clinically)"
        else:
            predicted_diagnosis = "No acute pneumonia detected"

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:4]
    top_findings = [
        {"finding": label, "confidence_pct": round(val * 100, 1)}
        for label, val in ranked
    ]

    return {
        "predicted_diagnosis": predicted_diagnosis,
        "pneumonia_probability": round(pneumonia_prob * 100, 1),
        "top_findings": top_findings,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src\\vision_model.py <path_to_xray_image>")
        sys.exit(1)

    xray_file = Path(sys.argv[1])
    if not xray_file.exists():
        raise FileNotFoundError(f"X-ray image not found: {xray_file}")

    print(f"Running offline Chest X-ray analysis on {xray_file}...")
    result = analyze_chest_xray(xray_file)
    print(json.dumps(result, indent=2))
