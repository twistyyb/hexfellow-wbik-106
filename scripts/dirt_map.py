"""Find marks on the sheet in a head-camera frame, in sheet coordinates, and measure how much was cleaned.

The four ArUco tags on the sheet give a homography from the (undistorted) camera image to the sheet frame (u right,
v inward from the area corner, metres), so the camera's own height or pose error drops out and a frame taken before and
after a run lands on the same grid. The image is rectified onto that grid at 2 mm per pixel; marks are what is darker
or more saturated than the local background (hue/saturation/value thresholds, so glare and shading do not count).

Evidence comes from scripts/sense_table_zed.py: <folder>/frame.jpg and detections.json.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

from reach import to_odom, to_uv  # noqa: F401

RES_M = .002


# ---------------------------------------------------------------------------------------------- geometry
def tag_pixels(evidence):
    """{id: (x, y)} image position of each kept tag's centre: the median over the capture."""
    meta = json.loads((Path(evidence) / 'detections.json').read_text())
    keep = set(meta.get('kept_ids') or [])
    seen = {}
    for frame in meta['frames']:
        for tag in frame['tags']:
            if not keep or tag['id'] in keep:
                seen.setdefault(tag['id'], []).append(np.mean(tag['corners_px'], axis=0))
    return {i: np.median(v, axis=0) for i, v in seen.items()}


def homography(tag_px, tag_uv):
    """(H image -> sheet, rms error mm of the tag centres) from the tags both seen and placed."""
    ids = sorted(set(tag_px) & set(tag_uv))
    if len(ids) < 4:
        raise ValueError(f'Need all four tags to register the sheet; the camera and the layout share {ids}')
    src = np.array([tag_px[i] for i in ids], np.float32)
    dst = np.array([tag_uv[i] for i in ids], np.float32)
    H, _ = cv2.findHomography(src, dst, 0)
    back = cv2.perspectiveTransform(src[None], H)[0]
    return H, 1000 * float(np.sqrt(np.mean(np.sum((back - dst) ** 2, axis=1))))


def rectify(image, H, u0, v0, shape, res=RES_M):
    """The image warped onto the sheet grid: column = (u - u0) / res, row = (v - v0) / res."""
    T = np.array([[1 / res, 0, -u0 / res], [0, 1 / res, -v0 / res], [0, 0, 1]])
    return cv2.warpPerspective(image, T @ H, (shape[1], shape[0]), flags=cv2.INTER_AREA)


def grid_for(film_uv, res=RES_M, margin_m=.04):
    film = np.asarray(film_uv, float)
    u0, v0 = film.min(axis=0) - margin_m
    u1, v1 = film.max(axis=0) + margin_m
    return u0, v0, (int(math.ceil((v1 - v0) / res)), int(math.ceil((u1 - u0) / res)))


def valid_region(shape, u0, v0, film_uv, tags_uv, tag_size_m, res=RES_M, inset_m=.012, tag_margin_m=.02):
    """Pixels that may hold marks: inside the film, off its border, and off the tags."""
    valid = np.zeros(shape, np.uint8)
    px = lambda pts: np.round((np.asarray(pts, float) - [u0, v0]) / res).astype(np.int32)
    cv2.fillPoly(valid, [px(film_uv)], 1)
    valid = cv2.erode(valid, np.ones((2 * int(inset_m / res) + 1,) * 2, np.uint8))
    half = tag_size_m / 2 + tag_margin_m
    for u, v in tags_uv:
        cv2.rectangle(valid, tuple(px([[u - half, v - half]])[0]), tuple(px([[u + half, v + half]])[0]), 0, -1)
    return valid > 0


# ---------------------------------------------------------------------------------------------- marks
def mark_mask(rect_bgr, valid, value_drop=30, saturation=90, min_pixels=25, weak_fraction=.15, bridge_m=.012, max_stroke_m=.035):
    """Marks as a boolean mask. Ink is how much darker than the local background the pixel is in its strongest channel
    (green for purple and blue ink, which is dark there), or how saturated it is.

    Hysteresis: pixels past value_drop are sure marks; pixels past weak_fraction * value_drop count only when they touch
    a sure one, so a faint thin pen line is followed along its whole length. Gaps up to bridge_m are closed.

    Anything fatter than max_stroke_m is not a pen stroke (it is the eraser or an arm in the picture, run 233535): it and
    9 cm around it (its wrapper, the rim) are dropped. None keeps everything."""
    hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
    ink = np.zeros(rect_bgr.shape[:2], np.float32)
    for channel in range(3):
        plane = rect_bgr[..., channel]
        ink = np.maximum(ink, cv2.medianBlur(plane, 51).astype(np.float32) - cv2.GaussianBlur(plane, (0, 0), 1.2))
    coloured = ((hsv[..., 1] > saturation) & (hsv[..., 2] > 60)).astype(np.float32) * 255
    ink = np.maximum(ink, coloured) * valid
    strong = (ink > value_drop).astype(np.uint8)
    weak_level = weak_fraction * value_drop
    if strong.any():     # a bold mark lifts the bar for what may join it: creases and glare are faint next to it (run 000708)
        weak_level = max(weak_level, .12 * float(np.median(ink[strong > 0])))
    weak = (ink > weak_level).astype(np.uint8)
    count, labels = cv2.connectedComponents(weak, connectivity=8)
    touching = np.unique(labels[strong > 0])
    mask = np.isin(labels, touching[touching > 0]).astype(np.uint8)
    r = max(1, int(round(bridge_m / RES_M / 2)))
    bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_pixels
    result = keep[labels] & (mask > 0) | (keep[labels] & (bridged > 0) & (ink > weak_level * .5))
    if max_stroke_m:
        radius = max(1, int(round(max_stroke_m / RES_M / 2)))
        fat = cv2.morphologyEx(result.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
        if fat.any():
            grow = max(1, int(round(.09 / RES_M)))
            count, labels = cv2.connectedComponents(result.astype(np.uint8), connectivity=8)
            for label in np.unique(labels[fat > 0]):          # mostly blob (the eraser and its rim): all of it goes
                part = labels == label
                if (fat > 0)[part].sum() >= .5 * part.sum():
                    result = result & ~part
            fat = cv2.dilate(fat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
            result = result & (fat == 0)        # a line that runs into a blob keeps everything but the stretch next to it
            count, labels, stats, _ = cv2.connectedComponentsWithStats(result.astype(np.uint8), connectivity=8)
            small = np.zeros(count, bool)
            small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_pixels
            result = result & ~small[labels]
    return result


def thin(mask):
    """Zhang-Suen thinning: the one-pixel skeleton of a boolean mask."""
    image = mask.astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            p = np.pad(image, 1)
            n = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
            neighbours = sum(n)
            transitions = sum(((n[i] == 0) & (n[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                free = (n[0] * n[2] * n[4] == 0) & (n[2] * n[4] * n[6] == 0)
            else:
                free = (n[0] * n[2] * n[6] == 0) & (n[0] * n[4] * n[6] == 0)
            remove = (image == 1) & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1) & free
            if remove.any():
                image[remove] = 0
                changed = True
        if not changed:
            return image > 0


def longest_path(skeleton):
    """The skeleton's longest chain of pixels, in order, as (row, column) pairs."""
    pixels = {tuple(p) for p in np.argwhere(skeleton)}
    if not pixels:
        return []
    neighbours = lambda p: [(p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                            if (a or b) and (p[0] + a, p[1] + b) in pixels]

    def farthest(start):
        parent, order = {start: None}, [start]
        for p in order:
            for q in neighbours(p):
                if q not in parent:
                    parent[q] = p
                    order.append(q)
        return order[-1], parent

    a, _ = farthest(next(iter(pixels)))
    b, parent = farthest(a)
    path = []
    while b is not None:
        path.append(b)
        b = parent[b]
    return path


def smooth_resample(points, step_m=.004, sigma_m=.006):
    """Gaussian-smooth a polyline and resample it at a constant spacing."""
    pts = np.asarray(points, float)
    if len(pts) < 3:
        return pts
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    fine = np.arange(0, arc[-1], step_m / 2)
    even = np.c_[np.interp(fine, arc, pts[:, 0]), np.interp(fine, arc, pts[:, 1])]
    radius = max(1, int(3 * sigma_m / (step_m / 2)))
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) * (step_m / 2) / sigma_m) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(even, ((radius, radius), (0, 0)), mode='reflect', reflect_type='odd')
    smooth = np.c_[np.convolve(padded[:, 0], kernel, 'valid'), np.convolve(padded[:, 1], kernel, 'valid')]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
    out = np.arange(0, arc[-1], step_m)
    return np.c_[np.interp(out, arc, smooth[:, 0]), np.interp(out, arc, smooth[:, 1])]


def _length(path):
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))) if len(path) > 1 else 0.


def _chain(paths, join_gap_m):
    """Join polylines end to end, closest endpoints first, while the gap is under join_gap_m (a faint stretch of pen)."""
    paths = [np.asarray(p, float) for p in paths]
    while len(paths) > 1:
        best = None
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                for flip_i in (False, True):
                    for flip_j in (False, True):
                        a = paths[i][::-1] if flip_i else paths[i]
                        b = paths[j][::-1] if flip_j else paths[j]
                        gap = float(np.linalg.norm(a[-1] - b[0]))
                        if best is None or gap < best[0]:
                            best = (gap, i, j, a, b)
        gap, i, j, a, b = best
        if gap > join_gap_m:
            break
        paths = [p for k, p in enumerate(paths) if k not in (i, j)] + [np.vstack([a, b])]
    return paths


def squiggle(mask, u0, v0, res=RES_M, join_gap_m=.15, min_piece_m=.03):
    """The longest drawn line in the mask as an ordered, smoothed polyline in sheet coordinates (metres).
    Pieces of the same pen stroke separated by a faint gap (up to join_gap_m) are joined end to end."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    pieces = []
    for label in range(1, count):
        path = longest_path(thin(labels == label))
        if len(path) > 1:
            rc = np.array(path, float)
            uv = np.c_[u0 + rc[:, 1] * res, v0 + rc[:, 0] * res]
            if _length(uv) >= min_piece_m:
                pieces.append(uv)
    if not pieces:
        return np.zeros((0, 2))
    best = max(_chain(pieces, join_gap_m), key=_length)
    return smooth_resample(best)


def contours_uv(mask, u0, v0, res=RES_M, epsilon_m=.003):
    """Outlines of the marks, for drawing, as lists of [u, v]."""
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [[[round(float(u0 + c * res), 4), round(float(v0 + r * res), 4)]
             for c, r in cv2.approxPolyDP(c, epsilon_m / res, True).reshape(-1, 2)] for c in found if len(c) >= 3]


# ---------------------------------------------------------------------------------------------- one frame, end to end
def marks_from_evidence(evidence, view, **thresholds):
    """Rectify an evidence folder onto the plan's sheet frame and find the marks.

    view: a plan's area_view (table polygon, tags and frame vectors, all odometry frame, from the sensing of the
    run being planned). Returns dict(mask, valid, rectified, u0, v0, res, registration_mm)."""
    film = to_uv(view, view['table'])
    tag_uv = {t[0]: to_uv(view, [t[1:3]])[0] for t in view['tags']}
    H, error_mm = homography(tag_pixels(evidence), tag_uv)
    u0, v0, shape = grid_for(film)
    rect = rectify(cv2.imread(str(Path(evidence) / 'frame.jpg')), H, u0, v0, shape)
    valid = valid_region(shape, u0, v0, film, list(tag_uv.values()), view['tag_size'])
    return dict(mask=mark_mask(rect, valid, **thresholds), valid=valid, rectified=rect, u0=u0, v0=v0, res=RES_M,
                registration_mm=error_mm, H=H)


# ---------------------------------------------------------------------------------------------- verification
def cleared(before, after, roi, res=RES_M, tolerance_m=.002, new_tolerance_m=.006):
    """How much of the marks inside roi are gone. before/after: boolean masks on the same grid.

    cleared_pct: share of the original mark pixels that have no mark on them now (area), within the tolerance of a pixel or
    two for the camera's registration. A smear beside the old line is not the old line: it does not count as left.
    cleared_length_pct: the same along the mark's skeleton (length). new_mark_px: marks that appeared elsewhere
    (further than new_tolerance_m from any old mark)."""
    ring = lambda tol: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(tol / res)) + 1,) * 2)
    grow = lambda m: cv2.dilate(m.astype(np.uint8), ring(tolerance_m)) > 0
    before, after = before & roi, after & roi
    total = int(before.sum())
    if total == 0:
        return dict(before_px=0, cleared_pct=None, cleared_length_pct=None, new_mark_px=int(after.sum()))
    left = int((before & grow(after)).sum())
    skeleton = thin(before)
    length = int(skeleton.sum())
    length_left = int((skeleton & grow(after)).sum())
    return dict(before_px=total, remaining_px=left, cleared_pct=round(100 * (1 - left / total), 1),
                skeleton_px=length, cleared_length_pct=round(100 * (1 - length_left / max(length, 1)), 1),
                new_mark_px=int((after & ~(cv2.dilate(before.astype(np.uint8), ring(new_tolerance_m)) > 0)).sum()), mm2_per_px=1e6 * res * res)


def overlay_on_frame(evidence, H, lines, path):
    """Save the camera frame the plan was made from with planned lines drawn on it.

    lines: list of (points in sheet coordinates, BGR colour, thickness, closed?). The sheet-to-image map is the inverse of H."""
    frame = cv2.imread(str(Path(evidence) / 'frame.jpg'))
    back = np.linalg.inv(H)
    for points, color, thickness in lines:
        pts = cv2.perspectiveTransform(np.asarray(points, np.float32)[None], back)[0]
        cv2.polylines(frame, [np.round(pts).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return frame
