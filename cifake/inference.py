"""Prediction utility for new images outside CIFAKE."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from PIL import Image


def predict_image(image_path: Path, model_path: Path, model_type: str,
                  device_name: str = "auto") -> dict:
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
    if model_type == "baseline":
        model = joblib.load(model_path)
        probability = float(model.predict_proba(pixels.reshape(1, -1))[0, 1])
    elif model_type == "cnn":
        import torch

        from .cnn import CifakeCNN, choose_device

        device = choose_device(device_name)
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        model = CifakeCNN(dropout=checkpoint["dropout"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])).to(device)
            probability = float(torch.softmax(model(tensor), dim=1)[0, 1].item())
    else:
        raise ValueError("model_type must be baseline or cnn")
    return {"predicted_class": "FAKE" if probability >= 0.5 else "REAL",
            "fake_probability": probability, "resized_to": [32, 32],
            "warning": "Experimental CIFAKE classifier; new images may differ from its training data. Not proof of authenticity."}
