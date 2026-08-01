# Image Processing Pipeline for Noisy Image Enhancement and Edge Detection

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A complete spatial-domain image processing pipeline that takes a noisy image and
returns a clean, contrast-enhanced version together with its edge maps, an
edge-based segmentation, and a red edge overlay — plus a quantitative report of
what every stage actually changed.

Course project for **Image Processing (CS 383)** — College of Information
Technology, Misr University for Science and Technology.

---

## Abstract

Noise, low contrast and blurred boundaries make images hard to analyse, and edge
detectors applied directly to a noisy image trace the noise instead of the object.
This project builds an ordered pipeline of classical spatial-domain techniques that
fixes those problems step by step: a median filter followed by a Gaussian blur
removes salt-and-pepper and Gaussian noise, CLAHE restores the local contrast that
smoothing costs, and unsharp masking brings back the fine detail. Only then are
Sobel and Canny applied, followed by morphological operations that turn the thin
edge map into connected region boundaries. The pipeline is evaluated on the Kaggle
*Multi Noises for Image Denoising* dataset both visually — eight stage outputs
displayed side by side — and numerically, using PSNR, a Laplacian noise estimate,
RMS contrast, sharpness and edge density. The measurements confirm each design
decision: the noise estimate drops sharply after filtering, contrast rises after
CLAHE, sharpness rises after the unsharp mask, and the final edge map follows the
object boundaries rather than the noise.

---

## Pipeline

```
input image
   ↓ resize 256×256 + BGR → grayscale                     [Gray]
   ↓ median filter (3×3) + Gaussian blur (3×3)            [Filtered]
   ↓ CLAHE  (clipLimit=2.0, tiles 8×8)                    [Enhanced]
   ↓ unsharp masking (1.6·img − 0.6·blur, σ=3)            [Sharpen]
   ├→ Sobel  x + y, gradient magnitude                    [Sobel]
   └→ Canny  (80 / 150) after a 5×5 Gaussian              [Canny]
          ↓ dilate → close → dilate → median              [Segment]
          ↓ red edges blended over the original           [Overlay]
```

| Stage | Technique | Why it is there |
|---|---|---|
| Gray | `cvtColor(BGR2GRAY)` after `resize` | filtering and edge detection work on intensity; one channel instead of three |
| Filtered | Median 3×3 → Gaussian 3×3 | median kills salt-and-pepper without smearing edges; Gaussian smooths the rest |
| Enhanced | CLAHE | equalises the histogram tile by tile, so dark regions gain contrast without blowing out bright ones; `clipLimit` prevents noise amplification |
| Sharpen | Unsharp masking | subtracting a blurred copy isolates the high-frequency detail and adds it back |
| Sobel | Gradient magnitude, `ksize=3` | shows edge *strength* as a continuous map |
| Canny | Hysteresis 80 / 150 | thin, binary, connected edges after non-maximum suppression |
| Segment | Dilate → close → dilate → median | thickens edges, closes gaps, removes stray pixels → region boundaries |
| Overlay | `addWeighted` with a red edge layer | shows the detected boundaries on the object instead of in a separate window |

## Evaluation

The pipeline is not judged by eye alone. `src/metrics.py` reports, per image:

| Metric | Meaning | Expected behaviour |
|---|---|---|
| PSNR (gray vs filtered) | similarity between input and denoised output | mid-range: very high = the filter did nothing, very low = it destroyed detail |
| Noise σ (std. of the Laplacian) | rough noise level | drops sharply after filtering |
| RMS contrast | std. of intensities | rises after CLAHE |
| Sharpness (variance of Laplacian) | detail strength | rises after unsharp masking |
| Edge density (%) | share of pixels marked as edges | a few percent for Canny; too high means noise is being detected as edges |

Example output on one noisy sample:

```
Metric                      | Value
---------------------------------------
PSNR gray vs filtered (dB)  |   22.677
Noise sigma - gray          |   76.164
Noise sigma - filtered      |    8.307
Contrast - filtered         |   51.835
Contrast - enhanced (CLAHE) |   53.463
Sharpness - enhanced        |  173.989
Sharpness - sharpened       |  435.859
Edge density - Canny (%)    |   11.424
Edge density - segment (%)  |   72.163
```

The notebook also includes a **parameter sensitivity study** on the Canny
thresholds, showing why 80 / 150 was chosen: lower thresholds keep leftover noise
as edges, higher ones fragment the object boundaries.

---

## Repository structure

```
.
├── main.py                  # command-line entry point
├── src/
│   ├── __init__.py
│   ├── pipeline.py          # all processing stages + run_pipeline()
│   ├── metrics.py           # PSNR, noise, contrast, sharpness, edge density
│   ├── dataset.py           # Kaggle download + image discovery
│   └── visualization.py     # figure grid, per-stage export
├── notebooks/
│   └── image_processing_pipeline.ipynb   # Colab-ready, self-contained
├── docs/
│   ├── CS383_project_report.pdf          # the submitted report
│   └── report_additions.md               # abstract / conclusion / references
├── results/                 # generated figures and stage images (gitignored)
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/image-processing-pipeline.git
cd image-processing-pipeline

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

```bash
# download the Kaggle dataset and process one random noisy image
python main.py

# a specific image, saving the figure, the 8 stage PNGs and the metrics
python main.py --image data/noisy.png --save

# 3 reproducible random images from a local folder, no GUI window
python main.py --dataset ./data/noises --count 3 --seed 42 --save --no-show

# tune the Canny thresholds
python main.py --image data/noisy.png --canny-low 50 --canny-high 120
```

| Option | Default | Description |
|---|---|---|
| `--image` | – | process a single image file |
| `--dataset` | – | folder to sample images from (omit to download from Kaggle) |
| `--count` | `1` | number of random images to process |
| `--seed` | – | random seed, for a reproducible selection |
| `--out` | `results` | output folder |
| `--size` | `256` | square size images are resized to |
| `--canny-low` / `--canny-high` | `80` / `150` | Canny hysteresis thresholds |
| `--save` | off | save the figure, stage images and metrics |
| `--no-show` | off | do not open a plot window (servers / CI) |

Use as a library:

```python
import cv2
from src import run_pipeline, evaluate, show_stages

img = cv2.imread("noisy.png")
result = run_pipeline(img)

print(evaluate(result))
show_stages(result)

cv2.imwrite("overlay.png", result.overlay)
```

## Dataset

[Multi Noises for Image Denoising](https://www.kaggle.com/datasets/goutham1208/multi-noises-for-image-denoising)
— images corrupted with several noise types (Gaussian, salt-and-pepper, speckle …),
downloaded automatically with `kagglehub`.

Kaggle credentials are needed outside Colab/Kaggle: create an API token from your
Kaggle account page and place `kaggle.json` in `~/.kaggle/` (Windows:
`C:\Users\<user>\.kaggle\`). Alternatively pass a local folder with `--dataset`.

## Limitations and future work

- The parameters are tuned for this dataset; heavier noise needs a larger median kernel.
- The pipeline is grayscale-only — colour noise is not handled.
- The segmentation is edge-based, so touching objects are not separated; watershed or
  region growing would fix that.
- No ground-truth clean reference is used, so PSNR is measured against the noisy
  input rather than the true image.
- Frequency-domain filtering (Butterworth / homomorphic) and a learned denoiser such
  as DnCNN are the natural next steps for comparison.

## Team

| # | Name | ID |
|---|---|---|
| 1 | Muhammad Ahmed | 200039170 |
| 2 | Seif Mahmoud SalahEldin | 200038795 |
| 3 | Abdelrhman Awad | 200048824 |
| 4 | Ahmed Mohamed | 200037240 |

**Supervision:** Prof. Dr. Waleed Hamdy — TA. Mariam Reda
**Course:** Image Processing (CS 383) — Summer 2026 / 2027

## License

Released under the MIT License — see [LICENSE](LICENSE).
