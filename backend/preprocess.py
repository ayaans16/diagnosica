"""Image preprocessing shared by training and the API.

Both must use this module: if they prepare images differently, accuracy
measured in training says nothing about the deployed app.
"""
import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = (224, 224)


def load_scan(source):
    """Open a path or file object, crop the dark border, and pad to a square."""
    image = ImageOps.exif_transpose(Image.open(source)).convert("L")
    pixels = np.asarray(image, dtype="float32")

    # Keep the rows and columns where more than 2% of pixels are not background.
    foreground = pixels > pixels.max() * 0.12
    rows = np.where(foreground.mean(axis=1) > 0.02)[0]
    cols = np.where(foreground.mean(axis=0) > 0.02)[0]
    if len(rows) and len(cols):
        image = image.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))

    return ImageOps.pad(image, IMAGE_SIZE, Image.BILINEAR)


def to_batch(images):
    """Convert greyscale PIL images to the [-1, 1] RGB batch MobileNetV2 expects."""
    batch = np.stack([np.asarray(image, dtype="float32") for image in images])
    return np.repeat(batch[..., None], 3, axis=-1) / 127.5 - 1
