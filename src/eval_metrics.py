import numpy as np

LABELS = ("floor", "ceiling", "wall", "furniture", "unknown", "noise")
EVAL_CLASSES = LABELS[:4]


def _validate_codes(values, n, name):
    codes = np.asarray(values)
    if codes.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array of label codes")

    if codes.dtype.kind in "iu":
        codes = codes.astype(np.int64, copy=False)
    elif codes.dtype.kind == "f":
        if np.any(~np.isfinite(codes)) or np.any(codes != np.floor(codes)):
            raise ValueError(f"{name} must contain integer label codes")
        codes = codes.astype(np.int64)
    else:
        raise ValueError(f"{name} must contain integer label codes")

    if np.any(codes < 0) or np.any(codes >= n):
        raise ValueError(f"{name} codes must be in 0..{n - 1}")

    return codes


def confusion_matrix(gt, pred, n=6):
    """
    Count label pairs with ground truth on rows and predictions on columns.
    """
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer")

    gt_codes = _validate_codes(gt, n, "gt")
    pred_codes = _validate_codes(pred, n, "pred")
    if gt_codes.shape != pred_codes.shape:
        raise ValueError("gt and pred must have the same shape")

    flat = gt_codes * n + pred_codes
    counts = np.bincount(flat, minlength=n * n)
    return counts.reshape(n, n).astype(int)


def _safe_ratio(numerator, denominator):
    if denominator == 0:
        return None
    value = float(numerator) / float(denominator)
    return value if np.isfinite(value) else None


def evaluate(gt, pred, ignore_codes=(4, 5)):
    """
    Compute IoU, mIoU, overall accuracy and support after dropping ignored GT.
    Predictions of ignored codes on valid GT are kept as errors.
    """
    n = len(LABELS)
    gt_codes = _validate_codes(gt, n, "gt")
    pred_codes = _validate_codes(pred, n, "pred")
    if gt_codes.shape != pred_codes.shape:
        raise ValueError("gt and pred must have the same shape")

    valid = ~np.isin(gt_codes, np.asarray(ignore_codes))
    cm = confusion_matrix(gt_codes[valid], pred_codes[valid], n=n)
    n_valid = int(np.count_nonzero(valid))

    support = [int(count) for count in cm.sum(axis=1)]
    iou = []
    accuracy = []
    for c in range(n):
        tp = int(cm[c, c])
        row = support[c]
        col = int(cm[:, c].sum())
        iou.append(_safe_ratio(tp, row + col - tp))
        accuracy.append(_safe_ratio(tp, row))

    iou_4 = [value for value in iou[:len(EVAL_CLASSES)] if value is not None]
    iou_6 = [value for value in iou if value is not None]
    miou_4 = float(np.mean(iou_4)) if iou_4 else None
    miou_6 = float(np.mean(iou_6)) if iou_6 else None

    overall_accuracy = _safe_ratio(float(np.trace(cm)), n_valid)
    if overall_accuracy is None:
        overall_accuracy = 0.0

    return {
        "cm": cm,
        "n_valid": n_valid,
        "iou": iou,
        "miou_4": miou_4,
        "miou_6": miou_6,
        "overall_accuracy": overall_accuracy,
        "support": support,
        "accuracy": accuracy,
    }
