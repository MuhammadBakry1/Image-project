"""
Core image processing pipeline.

Stage order:
    resize -> grayscale -> median + gaussian (filtering)
    -> CLAHE (enhancement) -> unsharp masking (sharpening)
    -> Sobel + Canny (edge detection)
    -> dilation / closing / median (edge-based segmentation)
    -> red edge overlay on the original image

Every function takes and returns plain NumPy arrays so each stage can be
tested, reused or replaced independently.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

DEFAULT_SIZE = (256, 256)


# --------------------------------------------------------------------------- #
# 1. Preprocessing
# --------------------------------------------------------------------------- #
def preprocessing(img, size=DEFAULT_SIZE):
    """Resize the input image and convert it to a single-channel grayscale image.

    Grayscale is used because filtering and edge detection operate on
    intensity, not colour, and single-channel data is ~3x cheaper to process.
    """
    if img is None:
        raise ValueError("preprocessing() received None instead of an image.")

    resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    if resized.ndim == 3:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    else:
        gray = resized

    return gray


# --------------------------------------------------------------------------- #
# 2. Filtering + enhancement + sharpening
# --------------------------------------------------------------------------- #
def denoise(gray, median_ksize=3, gaussian_ksize=(3, 3)):
    """Reduce noise: median filter first (kills salt-and-pepper), then a small
    Gaussian blur to smooth the remaining Gaussian/speckle noise."""
    median = cv2.medianBlur(gray, median_ksize)
    clean = cv2.GaussianBlur(median, gaussian_ksize, 0)
    return clean


def enhance(clean, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Contrast Limited Adaptive Histogram Equalisation.

    CLAHE equalises the histogram tile by tile instead of globally, so dark
    regions gain contrast without blowing out the bright ones. `clip_limit`
    caps the contrast gain and stops the remaining noise from being amplified.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(clean)


def sharpen(enhanced, sigma=3, amount=1.6, blur_weight=-0.6):
    """Unsharp masking: enhanced * amount + blurred * blur_weight.

    Subtracting a blurred copy of the image leaves only the high-frequency
    detail, which is then added back on top of the original.
    """
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigma)
    return cv2.addWeighted(enhanced, amount, blur, blur_weight, 0)


def filtering(gray):
    """Convenience wrapper returning the three intermediate results."""
    clean = denoise(gray)
    enhanced = enhance(clean)
    sharp = sharpen(enhanced)
    return clean, enhanced, sharp


# --------------------------------------------------------------------------- #
# 3. Edge detection
# --------------------------------------------------------------------------- #
def sobel_edges(sharp, ksize=3):
    """Sobel gradient magnitude, normalised back to an 8-bit image.

    The original notebook left the result as float64, which matplotlib and
    cv2.imwrite handle inconsistently; converting to uint8 makes the output
    safe to save and display.
    """
    sobelx = cv2.Sobel(sharp, cv2.CV_64F, 1, 0, ksize=ksize)
    sobely = cv2.Sobel(sharp, cv2.CV_64F, 0, 1, ksize=ksize)

    magnitude = cv2.magnitude(sobelx, sobely)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    return magnitude.astype(np.uint8)


def canny_edges(sharp, low=80, high=150, blur_ksize=(5, 5)):
    """Canny edge map. A light Gaussian blur first removes the isolated noisy
    pixels that would otherwise be promoted to strong edges."""
    blurred = cv2.GaussianBlur(sharp, blur_ksize, 0)
    return cv2.Canny(blurred, low, high)


def edge_detection(sharp, low=80, high=150):
    return sobel_edges(sharp), canny_edges(sharp, low, high)


# --------------------------------------------------------------------------- #
# 4. Edge-based segmentation
# --------------------------------------------------------------------------- #
def segmentation(canny, kernel_size=(3, 3)):
    """Turn a thin edge map into connected region boundaries.

    Takes the already-computed Canny map instead of recomputing it (the
    notebook ran Canny twice on the same image), so the segmentation is
    guaranteed to be consistent with the displayed edge map.
    """
    kernel = np.ones(kernel_size, np.uint8)

    seg = cv2.dilate(canny, kernel, iterations=1)          # thicken edges
    seg = cv2.morphologyEx(seg, cv2.MORPH_CLOSE, kernel)   # close small gaps
    seg = cv2.dilate(seg, kernel, iterations=2)            # strengthen regions
    seg = cv2.medianBlur(seg, 5)                           # drop stray pixels

    return seg


# --------------------------------------------------------------------------- #
# 5. Overlay
# --------------------------------------------------------------------------- #
def overlay_edges(img, canny, size=DEFAULT_SIZE, img_weight=0.9):
    """Draw the Canny edges in red on top of the resized original image."""
    resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    if resized.ndim == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    edges_colored = np.zeros_like(resized)
    edges_colored[canny > 0] = [0, 0, 255]  # BGR red

    return cv2.addWeighted(resized, img_weight, edges_colored, 1, 0)


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
@dataclass
class PipelineResult:
    """All stage outputs for a single image, in display order."""

    original: np.ndarray
    gray: np.ndarray
    filtered: np.ndarray
    enhanced: np.ndarray
    sharpened: np.ndarray
    sobel: np.ndarray
    canny: np.ndarray
    segment: np.ndarray
    overlay: np.ndarray
    source_path: str = ""
    metrics: dict = field(default_factory=dict)

    def stages(self):
        """(title, image, is_color) tuples, in the order they are displayed."""
        return [
            ("Gray", self.gray, False),
            ("Filtered", self.filtered, False),
            ("Enhanced", self.enhanced, False),
            ("Sharpen", self.sharpened, False),
            ("Sobel", self.sobel, False),
            ("Canny", self.canny, False),
            ("Segment", self.segment, False),
            ("Overlay", self.overlay, True),
        ]


def run_pipeline(img, size=DEFAULT_SIZE, canny_low=80, canny_high=150,
                 source_path=""):
    """Run every stage on one BGR image and return a `PipelineResult`."""
    gray = preprocessing(img, size)
    filtered, enhanced, sharpened = filtering(gray)
    sobel = sobel_edges(sharpened)
    canny = canny_edges(sharpened, canny_low, canny_high)
    segment = segmentation(canny)
    overlay = overlay_edges(img, canny, size)

    return PipelineResult(
        original=cv2.resize(img, size, interpolation=cv2.INTER_AREA),
        gray=gray,
        filtered=filtered,
        enhanced=enhanced,
        sharpened=sharpened,
        sobel=sobel,
        canny=canny,
        segment=segment,
        overlay=overlay,
        source_path=source_path,
    )
