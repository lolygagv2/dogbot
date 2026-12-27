"""Shared constants for the pose picture classifier (sit / stand / lie / other).

Runs on the training PC, not on the robot. Keep this file next to the three
scripts; the robot side (not built yet) must use the same CLASSES order, the
same letterbox and the same normalisation.
"""
CLASSES = ["sit", "stand", "lie", "other"]          # index = model output
IMG = 224                                            # model input, square
PAD_VALUE = 114                                      # grey letterbox border
# ImageNet statistics on 0-255 RGB. Training normalises with these; the
# compiled .hef has the same step built in (model script), so the robot
# feeds plain uint8 RGB.
MEAN_255 = [123.675, 116.28, 103.53]
STD_255 = [58.395, 57.12, 57.375]

# Relay nightly labels -> class. cant_tell is left out on purpose.
LABEL_MAP = {
    "sit": "sit", "stand": "stand", "down": "lie", "lie": "lie",
    "play_bow": "other", "jumping": "other", "moving": "other", "other": "other",
}
DROP_LABELS = {"cant_tell", None, ""}
# Owner tag text -> class. Only these three tags are compared with the label;
# any other tag (e.g. "spin": the bursts contain pauses) is never a reason
# for hand review.
TAG_MAP = {"sit": "sit", "stand": "stand", "lie down": "lie"}


def letterbox(img, size=IMG, pad=PAD_VALUE):
    """Resize keeping proportions, centre on a grey square. img: HxWx3 uint8."""
    import cv2
    import numpy as np
    h, w = img.shape[:2]
    s = size / max(h, w)
    r = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), pad, dtype=np.uint8)
    y0, x0 = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out
