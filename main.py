"""
Command line entry point.

Examples
--------
    # download the Kaggle dataset and process one random noisy image
    python main.py

    # process a specific image and save every stage
    python main.py --image path/to/noisy.png --save

    # process 3 reproducible random images from an already downloaded folder
    python main.py --dataset ./data/noises --count 3 --seed 42 --save --no-show
"""

import argparse
import os
import sys

import cv2

from src import dataset as ds
from src.metrics import evaluate, format_metrics
from src.pipeline import run_pipeline
from src.visualization import save_metrics, save_stage_images, show_stages


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Image processing pipeline for noisy image enhancement "
                    "and edge detection."
    )
    parser.add_argument("--image", help="Process a single image file.")
    parser.add_argument("--dataset", help="Folder of images to sample from. "
                                          "Omit to download from Kaggle.")
    parser.add_argument("--count", type=int, default=1,
                        help="How many random images to process (default: 1).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed, for reproducible image selection.")
    parser.add_argument("--out", default="results",
                        help="Output folder (default: results).")
    parser.add_argument("--size", type=int, default=256,
                        help="Square size images are resized to (default: 256).")
    parser.add_argument("--canny-low", type=int, default=80,
                        help="Canny lower threshold (default: 80).")
    parser.add_argument("--canny-high", type=int, default=150,
                        help="Canny upper threshold (default: 150).")
    parser.add_argument("--save", action="store_true",
                        help="Save the figure, the stage images and the metrics.")
    parser.add_argument("--no-show", action="store_true",
                        help="Do not open the plot window (useful on a server).")
    return parser.parse_args(argv)


def collect_image_paths(args):
    """Decide which images to process, based on the CLI arguments."""
    if args.image:
        if not os.path.isfile(args.image):
            raise FileNotFoundError(f"Image not found: {args.image}")
        return [args.image]

    root = args.dataset or ds.resolve_noise_dir(ds.download_dataset())
    return ds.pick_images(root, count=args.count, seed=args.seed)


def process(path, args):
    """Run the pipeline on one image and report the results."""
    img = cv2.imread(path)
    if img is None:
        print(f"OpenCV could not read this image, skipping: {path}",
              file=sys.stderr)
        return None

    result = run_pipeline(
        img,
        size=(args.size, args.size),
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        source_path=path,
    )

    metrics = evaluate(result)

    print(f"\nImage: {path}")
    print(format_metrics(metrics))

    name = os.path.splitext(os.path.basename(path))[0]
    figure_path = os.path.join(args.out, f"{name}_pipeline.png") if args.save else None

    show_stages(result, save_path=figure_path, show=not args.no_show)

    if args.save:
        stage_dir = os.path.join(args.out, name)
        save_stage_images(result, stage_dir)
        save_metrics(metrics, os.path.join(stage_dir, "metrics.txt"))
        print(f"Saved {len(result.stages())} stage images to: {stage_dir}")

    return result


def main(argv=None):
    args = parse_args(argv)

    try:
        paths = collect_image_paths(args)
    except (FileNotFoundError, NotADirectoryError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    for path in paths:
        process(path, args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
