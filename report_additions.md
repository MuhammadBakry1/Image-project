# Sections missing from the submitted report

The submitted report (`CS383_project_report.pdf`) has a cover page, an Introduction,
a Code listing, a description of each stage with screenshots, and a Data availability
section. Compared to what the course asked for, four things are missing. Draft text for
each is below — paste it into the Word file and adjust the numbers to whatever your own
run prints.

Also worth fixing in the Word file: the **Code** section is unreadable in the exported
PDF (the text boxes overlapped, so the lines are interleaved). Paste the code again into
a single-column text box with a monospace font (Consolas 9–10 pt), no text wrapping, or
insert it as screenshots of the notebook cells.

---

## 1. Abstract *(goes right after the cover page)*

Noise, low contrast and blurred boundaries make images difficult to analyse, and edge
detectors applied directly to a noisy image trace the noise instead of the object. This
project implements a complete spatial-domain image processing pipeline that addresses
these problems in order. Using the Kaggle *Multi Noises for Image Denoising* dataset, each
image is resized to 256×256 and converted to grayscale, then denoised with a 3×3 median
filter followed by a Gaussian blur, enhanced with CLAHE, and sharpened with unsharp
masking. Sobel and Canny operators are then applied to extract the edges, morphological
dilation and closing convert the edge map into connected region boundaries, and the
detected edges are finally overlaid in red on the original image. The pipeline was
evaluated visually through eight stage outputs and numerically using PSNR, a Laplacian
noise estimate, RMS contrast, sharpness and edge density. The results show that the noise
estimate falls from about 76 to 8 after filtering, contrast increases after CLAHE, and
sharpness more than doubles after the unsharp mask, confirming that the combined pipeline
produces cleaner and more informative edge maps than applying any single technique alone.

## 2. Methodology / Implementation table *(after the Introduction)*

| # | Stage | Technique and parameters | Purpose |
|---|---|---|---|
| 1 | Preprocessing | `resize` to 256×256, `cvtColor(BGR2GRAY)` | fixed cost per image; intensity-only processing |
| 2 | Noise reduction | `medianBlur(3)` then `GaussianBlur(3×3)` | median removes salt-and-pepper without smearing edges; Gaussian smooths the rest |
| 3 | Enhancement | `createCLAHE(clipLimit=2.0, tileGridSize=8×8)` | local contrast without over-exposing bright areas |
| 4 | Sharpening | unsharp masking: `1.6·img − 0.6·blur(σ=3)` | restores the detail lost to smoothing |
| 5 | Edge detection | `Sobel(ksize=3)` magnitude; `Canny(80, 150)` after `GaussianBlur(5×5)` | gradient strength map and thin binary edges |
| 6 | Segmentation | `dilate(1)` → `MORPH_CLOSE` → `dilate(2)` → `medianBlur(5)` | thickens edges, closes gaps, removes stray pixels |
| 7 | Overlay | `addWeighted(img, 0.9, red_edges, 1, 0)` | edges shown on the object itself |

## 3. Results and discussion *(after the stage screenshots)*

Replace the numbers with the output of your own run (`python main.py --image ... --save`
prints this table, and the notebook prints it in section 9).

| Metric | Value | Interpretation |
|---|---|---|
| PSNR, gray vs filtered | 22.68 dB | the filter changed the image substantially without destroying its structure |
| Noise σ, gray → filtered | 76.16 → 8.31 | the median + Gaussian pair removed most of the noise |
| Contrast, filtered → enhanced | 51.84 → 53.46 | CLAHE recovered the contrast lost to smoothing |
| Sharpness, enhanced → sharpened | 173.99 → 435.86 | unsharp masking restored the fine detail |
| Edge density, Canny | 11.42 % | edges follow the object boundaries, not the noise |

Discussion points worth writing up:

- Applying Canny directly to the noisy grayscale image produces a dense, meaningless edge
  map; the improvement comes from the *order* of the stages, not from any single one.
- CLAHE is applied after denoising, not before, because histogram equalisation amplifies
  whatever noise is still present.
- The Canny thresholds 80 / 150 were selected experimentally: at 30 / 80 the leftover
  noise appears as edges, at 120 / 220 the object boundaries break into fragments (see
  the sensitivity figure in the notebook).

## 4. Conclusion and future work *(before Data availability)*

The project shows that classical spatial-domain techniques, combined in the right order,
are enough to turn a heavily corrupted image into a clean one with well-defined
boundaries. Median and Gaussian filtering removed the noise, CLAHE restored contrast,
unsharp masking recovered detail, and the Sobel and Canny operators then produced edge
maps that follow the real object rather than the noise. The morphological stage converted
those edges into connected regions, and the red overlay presented the result in a directly
interpretable form. Every claim was supported by measurements rather than visual
inspection alone.

The pipeline has clear limits: the parameters are tuned for this dataset, only grayscale
information is used, and the edge-based segmentation cannot separate touching objects.
Future work would add frequency-domain filtering (Butterworth, homomorphic) for periodic
noise, watershed segmentation for overlapping regions, and a comparison against a learned
denoiser such as DnCNN on a dataset that provides clean reference images, so that PSNR and
SSIM can be computed against ground truth.

## 5. References *(replace the current "Data availability" list)*

1. G. Goutham, "Multi Noises for Image Denoising," Kaggle dataset.
   https://www.kaggle.com/datasets/goutham1208/multi-noises-for-image-denoising
2. Project source code, GitHub repository: `https://github.com/<your-username>/image-processing-pipeline`
3. J. Canny, "A Computational Approach to Edge Detection," *IEEE Transactions on Pattern
   Analysis and Machine Intelligence*, vol. PAMI-8, no. 6, pp. 679–698, 1986.
4. K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in *Graphics Gems IV*,
   Academic Press, 1994, pp. 474–485.
5. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
6. G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000.
   Documentation: https://docs.opencv.org/
