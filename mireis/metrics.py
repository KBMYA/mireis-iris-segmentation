"""Per-image segmentation metrics."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def _div(a, b):
    return float(a) / b if b else np.nan


def _boundary(mask):
    return mask & ~ndimage.binary_erosion(mask)


def hausdorff(pred, gt):
    """Symmetric Hausdorff distance between the mask boundaries, in pixels; NaN if either mask is empty."""
    if not pred.any() or not gt.any():
        return np.nan
    a, b = np.argwhere(_boundary(pred)), np.argwhere(_boundary(gt))
    return float(max(cKDTree(b).query(a)[0].max(), cKDTree(a).query(b)[0].max()))


def score_pair(pred, gt, miou_mode="iris"):
    """Scores for one image. pred, gt: boolean arrays (True = iris).

    Returns IoU ("miou"), Dice, precision and recall as fractions (0-1) and the Hausdorff distance ("hd").
    miou_mode "iris" uses the IoU of the iris class; "two_class" averages the iris and background IoU.
    """
    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))
    tn = pred.size - tp - fp - fn
    iou = _div(tp, tp + fp + fn)
    miou = iou if miou_mode == "iris" else float(np.nanmean([iou, _div(tn, tn + fp + fn)]))
    return {"miou": miou, "dice": _div(2 * tp, 2 * tp + fp + fn), "precision": _div(tp, tp + fp),
            "recall": _div(tp, tp + fn), "hd": hausdorff(pred, gt)}
