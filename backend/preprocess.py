"""Image preprocessing shared by training and the API.

Both must use this module: if they prepare images differently, accuracy
measured in training says nothing about the deployed app.
"""
import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = (224, 224)


def open_image(source):
    """Open a path or file object as upright greyscale."""
    return ImageOps.exif_transpose(Image.open(source)).convert("L")


def crop_box(image):
    """Find the (left, top, right, bottom) box that leaves out the dark border."""
    pixels = np.asarray(image, dtype="float32")
    # Keep the rows and columns where more than 2% of pixels are not background.
    foreground = pixels > pixels.max() * 0.12
    rows = np.where(foreground.mean(axis=1) > 0.02)[0]
    cols = np.where(foreground.mean(axis=0) > 0.02)[0]
    if not len(rows) or not len(cols):
        return (0, 0, *image.size)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def prepare(image):
    """Crop the dark border and pad to the square the model expects."""
    return ImageOps.pad(image.crop(crop_box(image)), IMAGE_SIZE, Image.BILINEAR)


def load_scan(source):
    return prepare(open_image(source))


def to_batch(images):
    """Convert greyscale PIL images to the [-1, 1] RGB batch MobileNetV2 expects."""
    batch = np.stack([np.asarray(image, dtype="float32") for image in images])
    return np.repeat(batch[..., None], 3, axis=-1) / 127.5 - 1
