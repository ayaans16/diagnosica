import io
import sys
import unittest
from pathlib import Path
from unittest import mock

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

    def test_model_failure_is_not_reported_as_a_bad_image(self):
        backend.app.testing = False
        scan = (ROOT / "dataset/yes/Y1.jpg").read_bytes()
        with mock.patch.object(backend.model, "predict", side_effect=RuntimeError):
            self.assertEqual(self.post(scan).status_code, 500)


if __name__ == "__main__":
    unittest.main()
