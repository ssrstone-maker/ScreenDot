"""Optional Japanese vertical block proposals, in source pixel coordinates."""
import logging
from pathlib import Path

import cv2 as cv
import numpy as np

from screen_paths import MODELS
_MODEL = MODELS / 'models/detect/comic-text-detector.onnx'
_SIDE = 1024


def proposals(rgb, session):
    """Return whole vertical text groups and an aligned float32 text probability map.

    A box is (left, top, right, bottom), exclusive at right and bottom.
    Segmentation includes non-Japanese text. Limit any cleanup to accepted boxes.
    """
    if not _MODEL.is_file():
        return [], None

    h, w = rgb.shape[:2]
    # Enlarge tiny crops only. Filling the frame splits large glyphs.
    longest = max(h, w)
    scale = min(_SIDE / longest, max(1.0, min(2.5, 256 / longest)))
    nw, nh = (max(1, round(n * scale)) for n in (w, h))
    left, top = (_SIDE - nw) // 2, (_SIDE - nh) // 2
    frame = np.full((_SIDE, _SIDE, 3), 114, np.uint8)
    frame[top:top + nh, left:left + nw] = cv.resize(
        rgb, (nw, nh), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC
    )
    image = cv.dnn.blobFromImage(frame, 1 / 255.0)
    try:
        detector = session(_MODEL)
        # CPU-only inference can take tens of seconds on this model.
        if detector is None or 'DmlExecutionProvider' not in detector.get_providers():
            return [], None
        blocks, seg = detector.run(['blk', 'seg'], {'images': image})
    except Exception:
        # DirectML can fail during session creation or on the first execution.
        logging.getLogger(__name__).debug("Comic detector unavailable", exc_info=True)
        return [], None
    # The last class indicates Japanese text. Require a tall block too.
    scores = blocks[0, :, 4] * blocks[0, :, 6]
    keep = scores > .40
    if not keep.any():
        return [], None
    rect = blocks[0, keep, :4].copy()
    rect[:, :2] -= rect[:, 2:] / 2
    indices = cv.dnn.NMSBoxes(rect.tolist(), scores[keep].tolist(), .40, .40)
    mask = cv.resize(seg[0, 0, top:top + nh, left:left + nw], (w, h))
    boxes = []
    for i in np.asarray(indices).ravel():
        x, y, u, v = rect[i]
        if v < 1.36 * u:
            continue
        l, t = (x - left) * w / nw, (y - top) * h / nh
        r, b = l + u * w / nw, t + v * h / nh
        pad = max(2, round(.045 * (r - l)))
        if r - l > .75 * w:
            pad *= 2
        l, t = max(0, round(l) - pad), max(0, round(t) - pad)
        r, b = min(w, round(r) + pad), min(h, round(b) + pad)
        if r - l < 7 or b - t < 16:
            continue
        # Keep unusual short final characters, trim long tails with no text.
        support = mask[t:b, l:r] > .35
        rows = np.flatnonzero(support.mean(axis=1) > .04)
        if len(rows) < .26 * (b - t):
            continue
        boxes.append((l, max(t, t + int(rows[0]) - pad), r,
                      min(b, t + int(rows[-1]) + 1 + pad)))
    return sorted(boxes, key=lambda box: (box[1], -box[0])), mask


def split_bubbles(rgb, box):
    """Separate offset vertical stacks joined by a detector, right to left."""
    x, y, r, b = map(round, box)
    h, w = b - y, r - x
    if w < 10 or h < 14:
        return [box]

    # Reject outlines that continue outside the balloon's proposed text area.
    margin = max(6, min(h, w) // 7)
    x0, y0 = max(0, x - margin), max(0, y - margin)
    gray = cv.cvtColor(rgb[y0:b + margin, x0:r + margin], cv.COLOR_RGB2GRAY)
    if np.median(gray) < 128:
        gray = 255 - gray
    _, labels, stats, _ = cv.connectedComponentsWithStats((gray < 175).astype(np.uint8))
    labels = labels[y - y0:b - y0, x - x0:r - x0]
    a, c, u, v, area = stats[1:].T
    inside = (a >= x - x0) & (c >= y - y0) & (a + u <= r - x0) & (c + v <= b - y0)
    size = np.maximum(u, v)
    # Estimate character size from substantial glyphs, retaining small marks
    # for the final extents. A wider gap alone may just be column spacing.
    glyph = (inside & (np.minimum(u, v) > .35 * size) & (area > .17 * u * v)
             & (size < .47 * h) & (area >= 5))
    if glyph.sum() < 4:
        return [box]
    mass = np.bincount(size[glyph], weights=area[glyph]).cumsum()
    pitch = mass.searchsorted(.55 * mass[-1])
    keep = inside & (size <= 1.6 * pitch) & (area >= max(2, pitch * pitch * .012))
    ink = np.r_[False, keep][labels]
    cols = np.flatnonzero(ink.sum(axis=0) >= max(2, pitch * .27))

    def extent(left, right):
        rows = np.flatnonzero(ink[:, left:right].any(axis=1))
        runs = np.split(rows, 1 + np.flatnonzero(np.diff(rows) > pitch * .95))
        top, bottom = max(runs, key=len)[[0, -1]]
        return x + left, y + int(top), x + right, y + int(bottom) + 1

    for pos in np.flatnonzero(np.diff(cols) > .73 * pitch):
        left = extent(int(cols[0]), int(cols[pos]) + 1)
        right = extent(int(cols[pos + 1]), int(cols[-1]) + 1)
        if min(left[2] - left[0], right[2] - right[0]) < .57 * pitch:
            continue
        if min(left[3] - left[1], right[3] - right[1]) < 1.7 * pitch:
            continue
        # Both leading and trailing edges should be staggered in the same
        # direction. Aligned or centered columns form one utterance.
        dy, end = left[1] - right[1], left[3] - right[3]
        if abs(dy) < 1.4 * pitch or abs(end) < .7 * pitch or dy * end <= 0:
            continue
        pad = max(1, round(pitch * .15))
        return [(max(x, l - pad), max(y, t - pad), min(r, z + pad), min(b, d + pad))
                for l, t, z, d in (right, left)]
    return [box]

