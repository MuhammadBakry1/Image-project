"""
Quantitative evaluation of the pipeline.

The original notebook judged every stage by eye only. These metrics put a
number on what each stage actually did, which is what turns "the image looks
cleaner" into a defensible result.

No ground-truth clean image is required: every metric compares a later stage
against the grayscale input, or measures a property of a single image.
"""

import cv2
import numpy as np


def psnr(reference, test):
    """Peak Signal-to-Noise Ratio in dB (higher = the two images agree more).

    Used here as a similarity measure between the grayscale input and the
    denoised output: a very high value means the filter barely changed the
    image, a very low one means it destroyed the content.
    """
    reference = reference.astype(np.float64)
    test = test.astype(np.float64)

    mse = np.mean((reference - test) ** 2)
    if mse == 0:
        return float("inf")

    return 20 * np.log10(255.0 / np.sqrt(mse))


def estimated_noise_sigma(gray):
    """Fast noise estimate: the standard deviation of the Laplacian residual.

    A Laplacian responds to both edges and noise, but after a median filter
    the drop in this value is dominated by the noise that was removed.
    """
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.std(laplacian))


def contrast(image):
    """Global RMS contrast: the standard deviation of pixel intensities."""
    return float(np.std(image.astype(np.float64)))


def sharpness(image):
    """Variance of the Laplacian - the standard focus/sharpness measure."""
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def edge_density(edge_map):
    """Percentage of pixels marked as edges (Canny output is 0 or 255)."""
    return float(np.count_nonzero(edge_map) / edge_map.size * 100)


def evaluate(result):
    """Build the metric table for one `PipelineResult`.

    Returns a dict of {metric name: value}; also stored on the result object.
    """
    metrics = {
        "PSNR gray vs filtered (dB)": psnr(result.gray, result.filtered),
        "Noise sigma - gray": estimated_noise_sigma(result.gray),
        "Noise sigma - filtered": estimated_noise_sigma(result.filtered),
        "Contrast - filtered": contrast(result.filtered),
        "Contrast - enhanced (CLAHE)": contrast(result.enhanced),
        "Sharpness - enhanced": sharpness(result.enhanced),
        "Sharpness - sharpened": sharpness(result.sharpened),
        "Edge density - Canny (%)": edge_density(result.canny),
        "Edge density - segment (%)": edge_density(result.segment),
    }

    result.metrics = metrics
    return metrics


def format_metrics(metrics):
    """Render the metric dict as an aligned plain-text table."""
    width = max(len(name) for name in metrics)
    lines = ["Metric".ljust(width) + " | Value", "-" * (width + 12)]

    for name, value in metrics.items():
        lines.append(f"{name.ljust(width)} | {value:8.3f}")

    return "\n".join(lines)
