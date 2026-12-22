"""Show which parts of a scan pushed the model's score up.

The model averages a 14x14 grid of features, then applies one linear layer. So
the same linear layer applied to each grid cell gives that cell's evidence, and
the average of all cells is exactly the model's score (before the sigmoid).

Some cells, mostly corners, score high on every scan. Subtracting the average
over typical scans removes that and leaves what is unusual about this one.
"""
import base64
import io

import numpy as np
from PIL import Image

from preprocess import IMAGE_SIZE, crop_box

FEATURE_LAYER = "block_13_expand_relu"  # train_model.py builds the model on this layer

# Evidence at which red starts to show and is strongest. Fixed, not scaled per
# scan, so a scan with little evidence stays mostly clear.
EVIDENCE_RANGE = (10, 60)
COLOR = (255, 90, 60)
MAX_OPACITY = 0.75
MAX_SIDE = 512


def evidence(features, weights, bias):
    """Per-cell evidence for a tumor, from (scans, rows, cols, channels) features."""
    return features @ weights + bias


def render(cells, image):
    """Draw a grid of evidence as a transparent PNG data URL that overlays `image`."""
    low, high = EVIDENCE_RANGE
    opacity = np.clip((cells - low) / (high - low), 0, 1).astype("float32")
    opacity = Image.fromarray(opacity).resize(IMAGE_SIZE, Image.BICUBIC)

    # Undo prepare(): find where the whole image lies in the model's square view.
    left, top, right, bottom = crop_box(image)
    side = max(right - left, bottom - top)
    x0 = (left + right - side) / 2
    y0 = (top + bottom - side) / 2
    scale = IMAGE_SIZE[0] / side
    extent = (
        -x0 * scale,
        -y0 * scale,
        (image.width - x0) * scale,
        (image.height - y0) * scale,
    )
    shrink = min(1, MAX_SIDE / max(image.size))
    size = tuple(max(1, round(length * shrink)) for length in image.size)
    opacity = opacity.transform(size, Image.EXTENT, extent, Image.BILINEAR)

    alpha = np.clip(np.asarray(opacity), 0, 1) * MAX_OPACITY * 255
    overlay = Image.new("RGB", size, COLOR)
    overlay.putalpha(Image.fromarray(alpha.astype("uint8")))
    buffer = io.BytesIO()
    overlay.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
