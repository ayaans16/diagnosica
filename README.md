<h1 align="center">Diagnosica</h1>

<p align="center">
  Drop in a brain MRI. See if the model finds a tumor, and what made it think so.
</p>

<p align="center">
  <a href="https://diagnosica.ayaanshaikh.ca"><b>Try it</b></a>
  &nbsp;·&nbsp;
  <a href="#accuracy">Accuracy</a>
  &nbsp;·&nbsp;
  <a href="#api">API</a>
  &nbsp;·&nbsp;
  <a href="#run-it-locally">Run it locally</a>
  &nbsp;·&nbsp;
  <a href="#deployment">Deployment</a>
</p>

<p align="center">
  <img src="assets/result.png" alt="A brain MRI marked “Tumor detected” with a score of 0.995 and red heatmap areas over the tumor" width="820">
</p>

Diagnosica is a web app that scores a brain MRI from 0 to 1 for signs of a tumor and marks the areas that raised the score. The model is a pretrained MobileNetV2 with a small classifier trained on 253 MRI images. A Flask API runs it, and the site is built with Next.js and Tailwind CSS.

> [!CAUTION]
> This is a student project, not a medical tool. It can be wrong either way, so don't use it for health decisions.

## How it works

1. **Upload.** Drop a JPG or PNG of up to 10 MB anywhere on the page, or pick one of the four samples. The samples come from the training set, so the model has already seen them.
2. **Prepare.** The API turns the scan greyscale, crops the dark border, and pads it to a 224×224 square. Training uses the same code ([`preprocess.py`](backend/preprocess.py)).
3. **Score.** MobileNetV2, pretrained on ImageNet and left frozen, turns the scan into features. A logistic regression layer turns those into a score. 0.5 and up is called a tumor.
4. **Explain.** The same layer scores each cell of a 14×14 grid over the scan. Cells that score well above what is typical for that spot show up in red.

If the model can't be reached, the site says there is no result. It never makes one up.

> [!NOTE]
> The heatmap shows what influenced the model, not where a tumor begins and ends. It often lands on the tumor, but it can also miss it or pick up the skull.

## Accuracy

| | Current model | Previous model |
|---|---|---|
| Tumor scans caught (sensitivity) | **89.5%** | 85.8% |
| Healthy scans cleared (specificity) | **87.1%** | 60.2% |
| Right overall (accuracy) | **88.5%** | 75.9% |
| AUC | **0.949** | 0.835 |

These come from 5-fold cross-validation on the images in [`dataset/`](dataset): 155 with a tumor and 98 without. Only 201 of the 253 are distinct, so copies of a scan always stay in the same fold. The current model's numbers are the mean of three runs. The previous model, a CNN trained from scratch, was run once.

> [!WARNING]
> Expect lower accuracy on new scans.
>
> - The dataset is small and has no patient IDs, so scans of one person may be in both training and test folds.
> - The model has not been tested on scans from any other source.
> - The score is not a calibrated probability: 0.9 does not mean a 90% chance of a tumor.
> - Any image gets a score, even one that isn't a brain MRI.

## API

Send the image as `file` in a form upload:

```sh
curl -F "file=@brain_mri.jpg" https://brainapi.ayaanshaikh.ca/predict
```

```json
{
  "prediction": 0.9965,
  "tumor": true,
  "heatmap": "data:image/png;base64,..."
}
```

| Field | What it is |
|---|---|
| `prediction` | Score from 0 to 1 |
| `tumor` | `true` when the score is 0.5 or higher |
| `heatmap` | Transparent PNG with the same proportions as the upload, ready to lay over it |

Errors come back with a status code: `400` for a missing or unreadable image, `413` for one over 10 MB, and `500` if the model fails. `/predict` only accepts `POST`, so opening it in a browser won't work.

## Run it locally

You need Python 3, Node 20.9 or later, and [Git LFS](https://git-lfs.com), which stores the model file.

```sh
git lfs install
git clone https://github.com/ayaans16/diagnosica.git
cd diagnosica
```

Start the API on `http://127.0.0.1:5001`:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python backend/app.py
```

In a second terminal, start the site on `http://localhost:3000`. It forwards `/predict` to the local API:

```sh
cd frontend
npm ci
npm run dev
```

> [!TIP]
> If the API fails to load the model, the file may be a Git LFS pointer. Run `git lfs pull` to download the real one.

### Test

With the virtual environment active, from the top folder:

```sh
python -m unittest discover tests
npm --prefix frontend run typecheck
```

### Train

```sh
python train_model.py
```

This measures accuracy with cross-validation, then fits the final model on every scan. It replaces the three files in [`backend/model/`](backend/model): the model, its metrics, and the typical evidence the heatmap compares against. The first run downloads the MobileNetV2 weights (about 9 MB).

To use other scans, put them in `dataset/yes` (tumor) and `dataset/no` (healthy).

## Deployment

| Part | Where it runs |
|---|---|
| Site | Vercel, as a static export. [`vercel.json`](vercel.json) holds the build settings and forwards `/predict` to the API |
| API | A VPS, with Gunicorn as a systemd service behind Caddy |

Vercel only hosts the site. To update the API, run this in the repo on the server:

```sh
git pull
.venv/bin/python -m unittest discover tests && sudo systemctl restart brainapi
```

The tests load the real model, so a version mismatch on the server shows up before the restart.

## Layout

| Path | What's in it |
|---|---|
| [`backend/`](backend) | The Flask API, image preparation, heatmap and trained model |
| [`frontend/`](frontend) | The Next.js site |
| [`dataset/`](dataset) | MRI images, in `yes/` and `no/` |
| [`tests/`](tests) | Tests for the API and heatmap |
| [`train_model.py`](train_model.py) | Trains the model and measures its accuracy |

## License

The code is under the [MIT License](LICENSE).
