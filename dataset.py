"""
Dataset handling: download the Kaggle dataset and locate images on disk.

Dataset: https://www.kaggle.com/datasets/goutham1208/multi-noises-for-image-denoising
"""

import os
import random

KAGGLE_DATASET = "goutham1208/multi-noises-for-image-denoising"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def download_dataset(dataset=KAGGLE_DATASET):
    """Download the dataset with kagglehub and return the local root path.

    kagglehub caches the download, so repeated runs do not re-download.
    Requires Kaggle credentials (~/.kaggle/kaggle.json) or a Colab/Kaggle
    environment.
    """
    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "kagglehub is not installed. Run: pip install kagglehub"
        ) from exc

    path = kagglehub.dataset_download(dataset)
    print("Dataset path:", path)
    return path


def find_images(root, extensions=IMAGE_EXTENSIONS):
    """Recursively collect every image file under `root`, sorted for
    reproducibility."""
    if not os.path.isdir(root):
        raise NotADirectoryError(f"Not a directory: {root}")

    images = []
    for current_root, _dirs, files in os.walk(root):
        for name in files:
            if name.lower().endswith(extensions):
                images.append(os.path.join(current_root, name))

    return sorted(images)


def pick_images(root, count=1, seed=None):
    """Pick `count` random image paths under `root`.

    Passing a `seed` makes the selection reproducible, so the figures in the
    report can be regenerated exactly.
    """
    images = find_images(root)
    if not images:
        raise FileNotFoundError(f"No image files found under: {root}")

    rng = random.Random(seed)
    count = min(count, len(images))

    return rng.sample(images, count)


def resolve_noise_dir(dataset_path):
    """Return the folder that actually holds the noisy images.

    The Kaggle archive nests them under `dataset/noises`, but the layout can
    change between versions, so fall back to the dataset root instead of
    crashing on a hard-coded path.
    """
    candidates = [
        os.path.join(dataset_path, "dataset", "noises"),
        os.path.join(dataset_path, "noises"),
        dataset_path,
    ]

    for candidate in candidates:
        if os.path.isdir(candidate) and find_images(candidate):
            return candidate

    raise FileNotFoundError(f"No images found anywhere under: {dataset_path}")
