"""Scores of the predictions on a set of images, computed after training.

``UNet/losses.py`` scores each image by the overlap of its areas. This module
adds what the overlap of one image cannot tell: how well the outlines match
(``boundary_f1``), and the scores of the whole set (``summarize``), averaged
over the images or computed from all their pixels pooled together.
"""

import numpy as np
from scipy import ndimage

# Largest distance, in pixels, between an outline pixel and the other outline for the two to
# count as matching. At 512 x 512 a pixel is 4 arcsec, so 3 pixels are about 9 Mm on the Sun.
BOUNDARY_TOLERANCE = 3


def outline(mask):
    """Pixels of a mask that touch its outside, the edge of the image counting as outside."""
    return mask & ~ndimage.binary_erosion(mask)


def boundary_f1(mask, predicted, tolerance=BOUNDARY_TOLERANCE):
    """F1 score of the outline of a predicted mask against the outline of the target.

    The precision is the fraction of the predicted outline within the tolerance of the target
    outline, the recall the fraction of the target outline within the tolerance of the
    predicted one, and the score their harmonic mean (Csurka et al. 2013). Unlike the IoU, it
    does not depend on the area of the coronal holes: a large one with a wrong edge scores low.

    :param mask, predicted: boolean images
    :return: score in [0, 1]; 1 when both masks are empty, 0 when only one is
    """
    target_outline, predicted_outline = outline(mask), outline(predicted)
    if not target_outline.any() or not predicted_outline.any():
        return float(target_outline.any() == predicted_outline.any())
    precision = (ndimage.distance_transform_edt(~target_outline)[predicted_outline] <= tolerance).mean()
    recall = (ndimage.distance_transform_edt(~predicted_outline)[target_outline] <= tolerance).mean()
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def summarize(metrics):
    """Scores of a set of images from the table of its images (metrics.csv of UNet.predict).

    The mean scores give every image the same weight: one with a few small coronal holes
    counts as much as one with a large polar hole, and an image with no coronal hole in the
    target nor in the prediction scores 1. The pooled scores are those of all the images taken
    as one: every coronal hole pixel has the same weight, so the large holes dominate.

    :param metrics: DataFrame with iou, dice_coef, boundary_f1, intersection_px, target_px and
                    predicted_px for each image
    :return: dictionary of scores
    """
    intersection, target, predicted = (metrics[f"{name}_px"].sum() for name in ("intersection", "target", "predicted"))
    return {
        "images": len(metrics),
        "mean_iou": metrics.iou.mean(),
        "pooled_iou": intersection / (target + predicted - intersection),
        "mean_dice": metrics.dice_coef.mean(),
        "pooled_dice": 2 * intersection / (target + predicted),
        "mean_boundary_f1": metrics.boundary_f1.mean(),
        "pooled_precision": intersection / predicted,
        "pooled_recall": intersection / target,
    }


SCORE_LABELS = {
    "mean_iou": "IoU, mean of images",
    "pooled_iou": "IoU, pooled pixels",
    "mean_dice": "Dice, mean of images",
    "pooled_dice": "Dice, pooled pixels",
    "mean_boundary_f1": f"Boundary F1 ({BOUNDARY_TOLERANCE} px)",
    "pooled_precision": "Precision, pooled",
    "pooled_recall": "Recall, pooled",
}


def format_scores(scores):
    return ", ".join(f"{label} {scores[name]:.3f}" for name, label in SCORE_LABELS.items())


if __name__ == "__main__":  # python -m UNet.scores: checks of boundary_f1 on simple shapes
    yy, xx = np.mgrid[:64, :64]
    disk = (yy - 32) ** 2 + (xx - 32) ** 2 < 15**2
    empty = np.zeros_like(disk)
    assert boundary_f1(disk, disk) == 1
    assert boundary_f1(empty, empty) == 1 and boundary_f1(disk, empty) == 0 and boundary_f1(empty, disk) == 0
    assert boundary_f1(disk, np.roll(disk, 2, axis=1)) == 1  # within the tolerance everywhere
    assert 0 < boundary_f1(disk, np.roll(disk, 8, axis=1)) < 0.6  # only where the two circles cross
    assert boundary_f1(disk & (xx < 24), disk & (xx > 40)) == 0  # two caps of the disk, 16 pixels apart
    print("boundary_f1: ok")
