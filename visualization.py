"""
Display and export of the pipeline results.
"""

import os

import cv2
import matplotlib.pyplot as plt


def show_stages(result, title="FINAL IMAGE PROCESSING PIPELINE",
                save_path=None, show=True, figsize=(14, 10)):
    """Plot the eight stage outputs in a 2x4 grid.

    A 2x4 grid is used instead of the notebook's 3x3 so there is no empty
    cell, and the stages read left-to-right in the order they are applied.
    """
    stages = result.stages()

    fig = plt.figure(figsize=figsize)

    for index, (name, image, is_color) in enumerate(stages):
        plt.subplot(2, 4, index + 1)

        if is_color:
            plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(image, cmap="gray", vmin=0, vmax=255)

        plt.title(name)
        plt.axis("off")

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print("Saved figure:", save_path)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def save_stage_images(result, out_dir, prefix="stage"):
    """Write every stage to its own PNG file, ready to drop into the report."""
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    for order, (name, image, _is_color) in enumerate(result.stages(), start=1):
        filename = f"{prefix}_{order}_{name.lower()}.png"
        path = os.path.join(out_dir, filename)
        cv2.imwrite(path, image)
        saved.append(path)

    return saved


def save_metrics(metrics, path):
    """Write the metric table next to the images as a plain-text file."""
    from .metrics import format_metrics

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(format_metrics(metrics) + "\n")

    print("Saved metrics:", path)
    return path
