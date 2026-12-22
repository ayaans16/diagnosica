import base64
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend import app as backend  # noqa: E402


class PredictTest(unittest.TestCase):
    def setUp(self):
        self.client = backend.app.test_client()

    def post(self, data):
        return self.client.post("/predict", data={"file": (io.BytesIO(data), "scan.jpg")})

    def test_scores_known_scans(self):
        # Training images: this checks the serving pipeline, not accuracy.
        for name, tumor in (("yes/Y1.jpg", True), ("no/1 no.jpeg", False)):
            with self.subTest(name):
                response = self.post((ROOT / "dataset" / name).read_bytes())
                self.assertEqual(response.status_code, 200)
                self.assertIs(response.json["tumor"], tumor)
                self.assertEqual(response.json["tumor"], response.json["prediction"] >= 0.5)
                self.assertTrue(response.json["heatmap"].startswith("data:image/png;base64,"))

    def test_accepts_blank_and_transparent_images(self):
        for mode in ("L", "RGBA"):
            with self.subTest(mode):
                buffer = io.BytesIO()
                Image.new(mode, (50, 80)).save(buffer, "PNG")
                self.assertEqual(self.post(buffer.getvalue()).status_code, 200)

    def test_rejects_missing_invalid_truncated_and_oversized_files(self):
        self.assertEqual(self.client.post("/predict").status_code, 400)
        self.assertEqual(self.post(b"not an image").status_code, 400)
        scan = (ROOT / "dataset/yes/Y1.jpg").read_bytes()
        self.assertEqual(self.post(scan[: len(scan) // 2]).status_code, 400)
        self.assertEqual(self.post(b"0" * (11 * 1024 * 1024)).status_code, 413)

    def test_heatmap_averages_to_the_score(self):
        scan = backend.prepare(backend.open_image(ROOT / "dataset/yes/Y1.jpg"))
        scores, features = backend.model.predict(backend.to_batch([scan]), verbose=0)
        cells = backend.heatmap.evidence(features, backend.weights[:, 0], backend.bias)
        self.assertAlmostEqual(1 / (1 + np.exp(-cells.mean())), float(scores[0][0]), places=4)

    def test_heatmap_lines_up_with_the_original_image(self):
        # A bright square off-center in a wide image; mark the cell at its middle.
        image = Image.new("L", (900, 300))
        image.paste(255, (600, 50, 800, 250))
        cells = np.zeros((14, 14))
        cells[6:8, 6:8] = 100
        url = backend.heatmap.render(cells, image)
        overlay = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
        self.assertAlmostEqual(overlay.width / overlay.height, 3, places=1)
        rows, cols = np.nonzero(np.asarray(overlay)[..., 3] > 100)
        scale = 900 / overlay.width
        self.assertAlmostEqual(cols.mean() * scale, 700, delta=5)
        self.assertAlmostEqual(rows.mean() * scale, 150, delta=5)

    def test_model_failure_is_not_reported_as_a_bad_image(self):
        backend.app.testing = False
        scan = (ROOT / "dataset/yes/Y1.jpg").read_bytes()
        with mock.patch.object(backend.model, "predict", side_effect=RuntimeError):
            self.assertEqual(self.post(scan).status_code, 500)


if __name__ == "__main__":
    unittest.main()
