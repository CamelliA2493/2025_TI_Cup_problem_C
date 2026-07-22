import os

import cv2 as cv
import numpy as np

from maixcam_undistort import get_undistorter, CALIBRATION_PROFILES
from vision_config import *

camera_matrix = None
dist_coeffs = None
undistorter = None
_digit_templates = None

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

def refine_corners(image, corners, roi_size=21):
    h, w = image.shape[:2]
    refined_corners = []

    if len(image.shape) == 3:
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    else:
        gray = image

    for corner in corners:
        x, y = float(corner[0]), float(corner[1])

        half_size = roi_size // 2
        x1 = max(0, int(x - half_size))
        y1 = max(0, int(y - half_size))
        x2 = min(w, int(x + half_size + 1))
        y2 = min(h, int(y + half_size + 1))

        roi = gray[y1:y2, x1:x2]
        if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
            refined_corners.append(corner)
            continue

        corners_roi = cv.goodFeaturesToTrack(roi, maxCorners=1, qualityLevel=0.01, minDistance=5)

        if corners_roi is not None and len(corners_roi) > 0:
            best_corner = corners_roi[0][0]
            refined_x = x1 + best_corner[0]
            refined_y = y1 + best_corner[1]

            criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corner_point = np.array([[[refined_x, refined_y]]], dtype=np.float32)
            corner_point[0][0][0] = np.clip(corner_point[0][0][0], 0, w-1)
            corner_point[0][0][1] = np.clip(corner_point[0][0][1], 0, h-1)

            try:
                cv.cornerSubPix(gray, corner_point, (5, 5), (-1, -1), criteria)
                refined_x = corner_point[0][0][0]
                refined_y = corner_point[0][0][1]
            except:
                pass

            refined_corners.append(np.array([refined_x, refined_y], dtype=np.float32))
        else:
            refined_corners.append(corner)

    return np.array(refined_corners, dtype=np.float32)

def init_calibration(width, height):
    global camera_matrix, dist_coeffs, undistorter

    profile_key = f"{int(width)}x{int(height)}"
    if profile_key not in CALIBRATION_PROFILES:
        print(f"[警告] 无匹配的标定数据: {width}x{height}，将使用估算内参")
        fx = (width / 2.0) / np.tan(np.radians(70.0 / 2.0))
        K = np.array([[fx, 0, width/2.0], [0, fx, height/2.0], [0, 0, 1]], dtype=np.float64)
        camera_matrix = K
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        undistorter = None
        return


    calib = CALIBRATION_PROFILES[profile_key]
    cm = calib["camera_matrix"]
    K = np.array(cm, dtype=np.float64)

    dc = calib["dist_coeffs"]
    D = np.array(dc, dtype=np.float64)

    camera_matrix = K
    dist_coeffs = D
    undistorter = get_undistorter(profile=profile_key)

    print(f"标定数据: {profile_key} (RMS={calib.get('rms_px','?')}px, quality={calib.get('quality','?')})")
    print(f"相机内参: fx={K[0,0]:.1f}, fy={K[1,1]:.1f}, cx={K[0,2]:.1f}, cy={K[1,2]:.1f}")

def undistort_corners(corners):
    if undistorter is None or camera_matrix is None:
        return corners.copy()

    pts = [(float(c[0]), float(c[1])) for c in corners]
    corrected = undistorter.undistort_points(pts)
    return np.array(corrected, dtype=np.float32)

def object_points_for_corners(corners):
    real_w = INNER_RECT_SHORT
    real_h = INNER_RECT_LONG
    orientation = "portrait"
    hw = real_w / 2.0
    hh = real_h / 2.0
    obj_pts = np.array([
        [-hw, -hh, 0],
        [ hw, -hh, 0],
        [ hw,  hh, 0],
        [-hw,  hh, 0],
    ], dtype=np.float32)
    return obj_pts, orientation, real_w, real_h

def compute_distance_pnp(image_points, object_points, K, dist_coeffs=None):
    if dist_coeffs is None:
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    img_pts = image_points.astype(np.float32).reshape(4, 2)
    obj_pts = object_points.astype(np.float32).reshape(4, 3)

    pnp_flag = getattr(cv, "SOLVEPNP_IPPE", cv.SOLVEPNP_ITERATIVE)
    success, rvec, tvec = cv.solvePnP(
        obj_pts, img_pts, K, dist_coeffs,
        flags=pnp_flag
    )

    if not success:
        return None, None, None, None

    distance_mm = float(tvec[2][0])
    distance_cm = distance_mm / 10.0

    return distance_mm, distance_cm, rvec, tvec

def warp_rect_to_metric(frame, corners, real_w_mm, real_h_mm):
    warp_w = max(20, int(round(real_w_mm * SHAPE_WARP_SCALE)))
    warp_h = max(20, int(round(real_h_mm * SHAPE_WARP_SCALE)))
    src = corners.astype(np.float32).reshape(4, 2)
    dst = np.array([
        [0, 0],
        [warp_w - 1, 0],
        [warp_w - 1, warp_h - 1],
        [0, warp_h - 1],
    ], dtype=np.float32)
    mat = cv.getPerspectiveTransform(src, dst)
    warped = cv.warpPerspective(frame, mat, (warp_w, warp_h))
    return warped, mat, warp_w, warp_h

def contour_side_lengths_mm(points, scale):
    pts = points.reshape(-1, 2).astype(np.float32)
    lengths = []
    for i in range(len(pts)):
        p1 = pts[i]
        p2 = pts[(i + 1) % len(pts)]
        lengths.append(float(np.linalg.norm(p2 - p1) / scale))
    return lengths

def line_from_points_pca(points):
    pts = points.reshape(-1, 2).astype(np.float32)
    if len(pts) < 4:
        return None

    mean = pts.mean(axis=0)
    centered = pts - mean
    xx = float(np.mean(centered[:, 0] * centered[:, 0]))
    xy = float(np.mean(centered[:, 0] * centered[:, 1]))
    yy = float(np.mean(centered[:, 1] * centered[:, 1]))

    theta = 0.5 * np.arctan2(2.0 * xy, xx - yy)
    dx = float(np.cos(theta))
    dy = float(np.sin(theta))
    nx = -dy
    ny = dx
    norm = np.sqrt(nx * nx + ny * ny)
    if norm < 1e-6:
        return None
    nx /= norm
    ny /= norm
    c = -(nx * float(mean[0]) + ny * float(mean[1]))
    return nx, ny, c

def intersect_lines(line_a, line_b):
    a1, b1, c1 = line_a
    a2, b2, c2 = line_b
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float32)

def point_to_segment_distances(points, p1, p2):
    pts = points.reshape(-1, 2).astype(np.float32)
    a = p1.astype(np.float32)
    b = p2.astype(np.float32)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-6:
        return np.full((len(pts),), 1e9, dtype=np.float32)

    t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
    proj = a + t.reshape(-1, 1) * ab
    diff = pts - proj
    return np.sqrt(np.sum(diff * diff, axis=1))

def refined_triangle_side_lengths_mm(contour, approx, scale):
    vertices = approx.reshape(-1, 2).astype(np.float32)
    if len(vertices) != 3:
        return None

    contour_pts = contour.reshape(-1, 2).astype(np.float32)
    if len(contour_pts) < 18:
        return contour_side_lengths_mm(approx, scale)

    side_distances = []
    for i in range(3):
        side_distances.append(point_to_segment_distances(
            contour_pts,
            vertices[i],
            vertices[(i + 1) % 3],
        ))
    nearest_side = np.argmin(np.stack(side_distances, axis=1), axis=1)

    lines = []
    min_side_points = max(6, len(contour_pts) // 12)
    for i in range(3):
        side_points = contour_pts[nearest_side == i]
        if len(side_points) < min_side_points:
            return contour_side_lengths_mm(approx, scale)
        line = line_from_points_pca(side_points)
        if line is None:
            return contour_side_lengths_mm(approx, scale)
        lines.append(line)

    refined_vertices = []
    for i in range(3):
        point = intersect_lines(lines[(i - 1) % 3], lines[i])
        if point is None:
            return contour_side_lengths_mm(approx, scale)
        refined_vertices.append(point)

    refined_vertices = np.array(refined_vertices, dtype=np.float32)
    if not np.all(np.isfinite(refined_vertices)):
        return contour_side_lengths_mm(approx, scale)

    approx_sides = contour_side_lengths_mm(approx, scale)
    refined_sides = []
    for i in range(3):
        length = float(np.linalg.norm(refined_vertices[(i + 1) % 3] - refined_vertices[i]) / scale)
        refined_sides.append(length)

    approx_mean = sum(approx_sides) / len(approx_sides)
    refined_mean = sum(refined_sides) / len(refined_sides)
    if approx_mean <= 0 or refined_mean <= 0:
        return approx_sides
    if refined_mean / approx_mean < 0.75 or refined_mean / approx_mean > 1.25:
        return approx_sides
    return refined_sides

def classify_shape_contour(contour, scale):
    area_px = float(cv.contourArea(contour))
    perimeter = float(cv.arcLength(contour, True))
    if perimeter <= 1:
        return None

    approx = cv.approxPolyDP(contour, SHAPE_APPROX_EPS_RATIO * perimeter, True)
    vertices = len(approx)
    circularity = 4.0 * np.pi * area_px / (perimeter * perimeter + 1e-6)
    area_mm2 = area_px / (scale * scale)

    result = {
        "type": "unknown",
        "measure_label": "size",
        "measure_mm": None,
        "area_mm2": area_mm2,
        "vertices": vertices,
        "circularity": float(circularity),
        "side_min_mm": None,
        "side_max_mm": None,
    }

    if vertices == 3:
        sides = refined_triangle_side_lengths_mm(contour, approx, scale)
        area_side = np.sqrt(4.0 * area_mm2 / np.sqrt(3.0))
        result.update({
            "type": "triangle",
            "measure_label": "side",
            "measure_mm": sum(sides) / len(sides),
            "side_min_mm": min(sides),
            "side_max_mm": max(sides),
            "triangle_area_side_mm": float(area_side),
        })
        return result

    if vertices == 4:
        rect = cv.minAreaRect(contour)
        rw, rh = rect[1]
        if rw > 1 and rh > 1:
            ratio = min(rw, rh) / max(rw, rh)
            if ratio >= 0.72:
                result.update({
                    "type": "square",
                    "measure_label": "side",
                    "measure_mm": (rw + rh) / (2.0 * scale),
                    "side_min_mm": min(rw, rh) / scale,
                    "side_max_mm": max(rw, rh) / scale,
                })
                return result

    if circularity >= 0.82:
        radius_area = np.sqrt(area_px / np.pi) / scale
        (_cx, _cy), radius_enclosing_px = cv.minEnclosingCircle(contour)
        result.update({
            "type": "circle",
            "measure_label": "radius",
            "measure_mm": radius_area,
            "radius_enclosing_mm": float(radius_enclosing_px / scale),
        })
        return result

    return result

def detect_center_shape(frame, rect_corners, real_w_mm, real_h_mm):
    debug = {
        "contours": 0,
        "candidates": 0,
        "roi": None,
        "reason": "none",
    }
    if rect_corners is None or real_w_mm <= 0 or real_h_mm <= 0:
        debug["reason"] = "no_rect"
        return None, debug

    warped, mat, warp_w, warp_h = warp_rect_to_metric(frame, rect_corners, real_w_mm, real_h_mm)
    margin_px = int(round(SHAPE_ROI_MARGIN_MM * SHAPE_WARP_SCALE))
    margin_x = min(max(2, margin_px), max(2, warp_w // 3))
    margin_y = min(max(2, margin_px), max(2, warp_h // 3))
    x1, y1 = margin_x, margin_y
    x2, y2 = warp_w - margin_x, warp_h - margin_y
    debug["roi"] = (x1, y1, x2 - x1, y2 - y1)
    if x2 <= x1 or y2 <= y1:
        debug["reason"] = "bad_roi"
        return None, debug

    roi = warped[y1:y2, x1:x2]
    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    blur_kernel = max(1, int(SHAPE_BLUR_KERNEL))
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    if blur_kernel > 1:
        blur = cv.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    else:
        blur = gray
    _, mask = cv.threshold(blur, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    if SHAPE_MORPH_OPEN_ITER > 0:
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, iterations=SHAPE_MORPH_OPEN_ITER)
    if SHAPE_MORPH_CLOSE_ITER > 0:
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=SHAPE_MORPH_CLOSE_ITER)

    contours, _hier = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    debug["contours"] = len(contours)

    best = None
    best_score = float("inf")
    center_x = warp_w / 2.0
    center_y = warp_h / 2.0

    for contour in contours:
        contour_full = contour.copy()
        contour_full[:, :, 0] += x1
        contour_full[:, :, 1] += y1
        area_px = float(cv.contourArea(contour_full))
        area_mm2 = area_px / (SHAPE_WARP_SCALE * SHAPE_WARP_SCALE)
        if area_mm2 < SHAPE_MIN_AREA_MM2:
            continue

        moments = cv.moments(contour_full)
        if moments["m00"] == 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        center_offset_mm = float(np.sqrt((cx - center_x) ** 2 + (cy - center_y) ** 2) / SHAPE_WARP_SCALE)
        if center_offset_mm > SHAPE_MAX_CENTER_OFFSET_MM:
            continue

        debug["candidates"] += 1
        score = center_offset_mm - area_mm2 * 0.0005
        if score < best_score:
            best_score = score
            best = (contour_full, cx, cy, center_offset_mm)

    if best is None:
        debug["reason"] = "no_center_shape"
        return None, debug

    contour_full, cx, cy, center_offset_mm = best
    shape = classify_shape_contour(contour_full, SHAPE_WARP_SCALE)
    if shape is None:
        debug["reason"] = "bad_contour"
        return None, debug

    inv_mat = np.linalg.inv(mat)
    contour_image = cv.perspectiveTransform(
        contour_full.astype(np.float32).reshape(-1, 1, 2),
        inv_mat,
    ).astype(np.int32)
    center_image = cv.perspectiveTransform(
        np.array([[[cx, cy]]], dtype=np.float32),
        inv_mat,
    )[0][0]

    shape.update({
        "center_warp": (float(cx), float(cy)),
        "center_image": (float(center_image[0]), float(center_image[1])),
        "center_offset_mm": center_offset_mm,
        "contour_image": contour_image,
    })
    debug["reason"] = "ok"
    return shape, debug

def parse_requested_square_number(value):
    if value is None:
        return None
    try:
        number = int(str(value).strip())
    except Exception:
        return None
    if 0 <= number <= 9:
        return number
    return None

def load_requested_square_number():
    number = parse_requested_square_number(REQUESTED_SQUARE_NUMBER)
    if number is not None:
        return number

    paths = []
    try:
        paths.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "target_number.txt"))
    except Exception:
        pass
    paths.append("target_number.txt")
    paths.append("/root/data/target_number.txt")

    for path in paths:
        try:
            with open(path, "r") as f:
                text = f.read().strip()
        except Exception:
            continue
        number = parse_requested_square_number(text[:1])
        if number is not None:
            return number
    return None

def shape_mask_from_warped(warped):
    gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
    blur_kernel = max(1, int(SHAPE_BLUR_KERNEL))
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    if blur_kernel > 1:
        blur = cv.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    else:
        blur = gray
    _, mask = cv.threshold(blur, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    if SHAPE_MORPH_OPEN_ITER > 0:
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, iterations=SHAPE_MORPH_OPEN_ITER)
    if SHAPE_MORPH_CLOSE_ITER > 0:
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=SHAPE_MORPH_CLOSE_ITER)
    return gray, mask

def clear_mask_margin(mask, margin_mm):
    margin_px = int(round(margin_mm * SHAPE_WARP_SCALE))
    if margin_px <= 0:
        return
    margin_x = min(margin_px, max(1, mask.shape[1] // 3))
    margin_y = min(margin_px, max(1, mask.shape[0] // 3))
    mask[:margin_y, :] = 0
    mask[-margin_y:, :] = 0
    mask[:, :margin_x] = 0
    mask[:, -margin_x:] = 0

def normal_rect(x1, y1, x2, y2):
    return (
        int(round(min(x1, x2))),
        int(round(min(y1, y2))),
        int(round(max(x1, x2))),
        int(round(max(y1, y2))),
    )

def square_fill_ratio(mask, rect):
    x1, y1, x2, y2 = rect
    if x1 < 0 or y1 < 0 or x2 >= mask.shape[1] or y2 >= mask.shape[0]:
        return 0.0
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = mask[y1:y2 + 1, x1:x2 + 1]
    if roi.size == 0:
        return 0.0
    return float(cv.countNonZero(roi)) / float(roi.size)

def square_candidate_from_polygon(poly_warp, side_mm, source, fill_ratio=1.0):
    poly = np.array(poly_warp, dtype=np.float32).reshape(4, 2)
    center = poly.mean(axis=0)
    return {
        "type": "square",
        "measure_label": "side",
        "measure_mm": float(side_mm),
        "side_min_mm": float(side_mm),
        "side_max_mm": float(side_mm),
        "area_mm2": float(side_mm * side_mm),
        "vertices": 4,
        "circularity": 0.0,
        "center_warp": (float(center[0]), float(center[1])),
        "poly_warp": poly,
        "source": source,
        "fill_ratio": float(fill_ratio),
        "number": None,
    }

def contour_square_candidate(contour):
    area_px = float(cv.contourArea(contour))
    if area_px <= 1:
        return None

    rect = cv.minAreaRect(contour)
    rw, rh = rect[1]
    if rw <= 1 or rh <= 1:
        return None
    ratio = min(rw, rh) / max(rw, rh)
    rect_fill = area_px / (rw * rh + 1e-6)
    side_mm = (rw + rh) / (2.0 * SHAPE_WARP_SCALE)
    if ratio < 0.75:
        return None
    if rect_fill < SQUARE_COMPONENT_RECT_FILL_MIN:
        return None
    if side_mm < SQUARE_MIN_SIDE_MM or side_mm > SQUARE_MAX_SIDE_MM:
        return None

    box = cv.boxPoints(rect)
    return square_candidate_from_polygon(box, side_mm, "component", rect_fill)

def axis_segment_square_candidates(mask, contour):
    candidates = []
    perimeter = cv.arcLength(contour, True)
    if perimeter <= 1:
        return candidates

    approx = cv.approxPolyDP(contour, 0.002 * perimeter, True).reshape(-1, 2).astype(np.float32)
    if len(approx) < 4:
        return candidates

    min_side_px = SQUARE_MIN_SIDE_MM * SHAPE_WARP_SCALE
    max_side_px = SQUARE_MAX_SIDE_MM * SHAPE_WARP_SCALE
    axis_tol_px = max(2.0, SQUARE_AXIS_TOL_MM * SHAPE_WARP_SCALE)

    for i in range(len(approx)):
        p1 = approx[i]
        p2 = approx[(i + 1) % len(approx)]
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])

        if abs(dy) <= axis_tol_px and min_side_px <= abs(dx) <= max_side_px:
            x1, x2 = sorted([float(p1[0]), float(p2[0])])
            y = (float(p1[1]) + float(p2[1])) / 2.0
            side_px = x2 - x1
            for sign in (-1, 1):
                rect = normal_rect(x1, y, x2, y + sign * side_px)
                fill = square_fill_ratio(mask, rect)
                if fill >= SQUARE_FILL_MIN:
                    rx1, ry1, rx2, ry2 = rect
                    poly = np.array([[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]], dtype=np.float32)
                    candidates.append(square_candidate_from_polygon(poly, side_px / SHAPE_WARP_SCALE, "axis_edge", fill))

        elif abs(dx) <= axis_tol_px and min_side_px <= abs(dy) <= max_side_px:
            y1, y2 = sorted([float(p1[1]), float(p2[1])])
            x = (float(p1[0]) + float(p2[0])) / 2.0
            side_px = y2 - y1
            for sign in (-1, 1):
                rect = normal_rect(x, y1, x + sign * side_px, y2)
                fill = square_fill_ratio(mask, rect)
                if fill >= SQUARE_FILL_MIN:
                    rx1, ry1, rx2, ry2 = rect
                    poly = np.array([[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]], dtype=np.float32)
                    candidates.append(square_candidate_from_polygon(poly, side_px / SHAPE_WARP_SCALE, "axis_edge", fill))

    return candidates

def candidates_are_same_square(a, b):
    ax, ay = a["center_warp"]
    bx, by = b["center_warp"]
    center_dist = np.sqrt((ax - bx) ** 2 + (ay - by) ** 2) / SHAPE_WARP_SCALE
    side_diff = abs(a["measure_mm"] - b["measure_mm"])
    return center_dist <= SQUARE_DEDUP_TOL_MM and side_diff <= SQUARE_DEDUP_TOL_MM

def candidate_bounds(candidate):
    poly = candidate["poly_warp"].reshape(-1, 2)
    return (
        float(np.min(poly[:, 0])),
        float(np.min(poly[:, 1])),
        float(np.max(poly[:, 0])),
        float(np.max(poly[:, 1])),
    )

def candidate_contains(bigger, smaller):
    if bigger["measure_mm"] <= smaller["measure_mm"] + SQUARE_DEDUP_TOL_MM:
        return False
    tol_px = SQUARE_DEDUP_TOL_MM * SHAPE_WARP_SCALE
    bx1, by1, bx2, by2 = candidate_bounds(bigger)
    sx1, sy1, sx2, sy2 = candidate_bounds(smaller)
    return (
        bx1 <= sx1 + tol_px and
        by1 <= sy1 + tol_px and
        bx2 >= sx2 - tol_px and
        by2 >= sy2 - tol_px
    )

def candidate_quality(candidate):
    source_bonus = 0.15 if candidate.get("source") == "component" else 0.0
    number_bonus = 0.10 if candidate.get("number") is not None else 0.0
    return candidate.get("fill_ratio", 0.0) + source_bonus + number_bonus

def dedupe_square_candidates(candidates):
    out = []
    for candidate in sorted(candidates, key=lambda item: -candidate_quality(item)):
        if not any(candidates_are_same_square(candidate, kept) for kept in out):
            out.append(candidate)

    filtered = []
    for candidate in out:
        if any(candidate_contains(other, candidate) for other in out):
            continue
        filtered.append(candidate)
    return sorted(filtered, key=lambda item: item["measure_mm"])

def square_candidate_bbox(candidate):
    poly = candidate["poly_warp"]
    x, y, w, h = cv.boundingRect(poly.astype(np.float32).reshape(-1, 1, 2))
    return x, y, w, h

def normalized_digit_mask(mask):
    canvas = np.zeros((60, 40), np.uint8)
    pts = cv.findNonZero(mask)
    if pts is None:
        return canvas

    x, y, w, h = cv.boundingRect(pts)
    if w < 1 or h < 1:
        return canvas
    digit = mask[y:y + h, x:x + w]
    scale = min(34.0 / float(w), 54.0 / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv.resize(digit, (nw, nh), interpolation=cv.INTER_AREA)
    _, resized = cv.threshold(resized, 128, 255, cv.THRESH_BINARY)
    ox = (40 - nw) // 2
    oy = (60 - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas

def digit_templates():
    global _digit_templates
    if _digit_templates is not None:
        return _digit_templates

    templates = []
    fonts = [cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX, cv.FONT_HERSHEY_PLAIN]
    for digit in range(10):
        for font in fonts:
            for thickness in (1, 2, 3):
                img = np.zeros((90, 70), np.uint8)
                (tw, th), _base = cv.getTextSize(str(digit), font, 1.8, thickness)
                cv.putText(img, str(digit), ((70 - tw) // 2, (90 + th) // 2),
                           font, 1.8, 255, thickness, cv.LINE_AA)
                _, img = cv.threshold(img, 50, 255, cv.THRESH_BINARY)
                templates.append((digit, normalized_digit_mask(img)))
    _digit_templates = templates
    return _digit_templates

def recognize_square_digit(gray_warped, candidate):
    x, y, w, h = square_candidate_bbox(candidate)
    if w < 10 or h < 10:
        return None, 0.0

    margin = int(round(min(w, h) * 0.15))
    x1 = max(0, x + margin)
    y1 = max(0, y + margin)
    x2 = min(gray_warped.shape[1], x + w - margin)
    y2 = min(gray_warped.shape[0], y + h - margin)
    if x2 <= x1 or y2 <= y1:
        return None, 0.0

    crop = gray_warped[y1:y2, x1:x2]
    white_mask = (crop > 180).astype(np.uint8) * 255
    if cv.countNonZero(white_mask) < 12:
        return None, 0.0

    norm = normalized_digit_mask(white_mask)
    best_digit = None
    best_score = 0.0
    for digit, template in digit_templates():
        inter = cv.countNonZero(cv.bitwise_and(norm, template))
        union = cv.countNonZero(cv.bitwise_or(norm, template))
        score = float(inter) / float(max(1, union))
        if score > best_score:
            best_score = score
            best_digit = digit

    if best_score < 0.32:
        return None, best_score
    return best_digit, best_score

def project_square_candidate_to_image(candidate, inv_mat):
    poly = candidate["poly_warp"].astype(np.float32).reshape(-1, 1, 2)
    contour_image = cv.perspectiveTransform(poly, inv_mat).astype(np.int32)
    center_warp = np.array([[[candidate["center_warp"][0], candidate["center_warp"][1]]]], dtype=np.float32)
    center_image = cv.perspectiveTransform(center_warp, inv_mat)[0][0]
    candidate["contour_image"] = contour_image
    candidate["center_image"] = (float(center_image[0]), float(center_image[1]))
    return candidate

def sorted_numbered_squares(candidates):
    numbered = [candidate for candidate in candidates if candidate.get("number") is not None]
    return sorted(
        numbered,
        key=lambda item: (
            int(item.get("number", 0)),
            float(item.get("measure_mm", 0.0)),
            float(item.get("center_warp", (0.0, 0.0))[1]),
            float(item.get("center_warp", (0.0, 0.0))[0]),
        ),
    )

def build_square_result(selected, candidates, debug, requested_number=None, requested_missing=False):
    result = dict(selected)
    numbered = sorted_numbered_squares(candidates)
    result["all_squares"] = candidates
    result["numbered_squares"] = numbered
    result["numbered_count"] = len(numbered)
    result["square_count"] = len(candidates)
    result["selected_mode"] = debug["selected"]
    result["requested_number"] = requested_number
    result["requested_missing"] = bool(requested_missing)
    return result

def detect_square_targets(frame, rect_corners, real_w_mm, real_h_mm, requested_number=None):
    debug = {
        "reason": "none",
        "contours": 0,
        "candidates": 0,
        "numbered": 0,
        "requested_number": requested_number,
        "selected": "min_area" if requested_number is None else "number",
    }
    if rect_corners is None or real_w_mm <= 0 or real_h_mm <= 0:
        debug["reason"] = "no_rect"
        return None, debug

    warped, mat, _warp_w, _warp_h = warp_rect_to_metric(frame, rect_corners, real_w_mm, real_h_mm)
    gray, mask = shape_mask_from_warped(warped)
    clear_mask_margin(mask, SHAPE_ROI_MARGIN_MM)

    contours, _hier = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    debug["contours"] = len(contours)

    candidates = []
    for contour in contours:
        area_mm2 = cv.contourArea(contour) / (SHAPE_WARP_SCALE * SHAPE_WARP_SCALE)
        if area_mm2 < SHAPE_MIN_AREA_MM2:
            continue

        component_candidate = contour_square_candidate(contour)
        if component_candidate is not None:
            candidates.append(component_candidate)

        candidates.extend(axis_segment_square_candidates(mask, contour))

    candidates = dedupe_square_candidates(candidates)

    for candidate in candidates:
        number, score = recognize_square_digit(gray, candidate)
        candidate["number"] = number
        candidate["number_score"] = float(score)

    candidates = dedupe_square_candidates(candidates)
    debug["candidates"] = len(candidates)
    if not candidates:
        debug["reason"] = "no_square"
        return None, debug

    inv_mat = np.linalg.inv(mat)
    candidates = [project_square_candidate_to_image(candidate, inv_mat) for candidate in candidates]
    numbered_candidates = sorted_numbered_squares(candidates)
    debug["numbered"] = len(numbered_candidates)

    requested_missing = False
    if requested_number is not None:
        numbered = [candidate for candidate in numbered_candidates if candidate.get("number") == requested_number]
        if numbered:
            selected = min(numbered, key=lambda item: item["measure_mm"])
        else:
            debug["reason"] = "number_not_found"
            requested_missing = True
            selected = min(candidates, key=lambda item: item["measure_mm"])
    else:
        selected = min(candidates, key=lambda item: item["measure_mm"])

    if not requested_missing:
        debug["reason"] = "ok"
    return build_square_result(selected, candidates, debug, requested_number, requested_missing), debug

def distance_rect_metrics(approx, frame_shape):
    h, w = frame_shape[:2]
    area = float(cv.contourArea(approx))
    min_rect = cv.minAreaRect(approx.reshape(4, 1, 2).astype(np.float32))
    rw, rh = min_rect[1]
    if rw < 1 or rh < 1:
        return None

    aspect_ratio = float(min(rw, rh) / max(rw, rh))
    ar_diff = abs(aspect_ratio - RECT_EXPECTED_AR)
    area_ratio = area / float(w * h)

    moments = cv.moments(approx)
    if moments["m00"] != 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        center_dist = float(np.sqrt((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2))
    else:
        cx = cy = 0.0
        center_dist = float("inf")
    center_norm = center_dist / max(w, h)

    return {
        "area": area,
        "aspect_ratio": aspect_ratio,
        "ar_diff": ar_diff,
        "area_ratio": area_ratio,
        "center": (cx, cy),
        "center_dist": center_dist,
        "center_norm": center_norm,
    }

def is_distance_rect_candidate(approx, frame_shape):
    metrics = distance_rect_metrics(approx, frame_shape)
    if metrics is None:
        return False, None
    if metrics["area_ratio"] < RECT_MIN_AREA_RATIO:
        return False, metrics
    if metrics["ar_diff"] > RECT_AR_MAX_DIFF:
        return False, metrics
    if metrics["center_norm"] > RECT_CENTER_MAX_NORM:
        return False, metrics
    return True, metrics

def detect_rectangle(frame):
    debug = {
        "total_contours": 0,
        "rect_candidates": 0,
        "inner_rects": 0,
        "method": "none",
        "area": 0,
        "aspect_ratio": 0,
        "rect_ratio": 0,
        "center_offset": 0,
    }
    if frame is None:
        return None, debug

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)


    blur = cv.bilateralFilter(gray, 9, 75, 75)


    _, thresh_otsu = cv.threshold(blur, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    thresh_adaptive = cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv.THRESH_BINARY_INV, 15, 3)
    thresh = cv.bitwise_or(thresh_otsu, thresh_adaptive)


    kernel = np.ones((3,3), np.uint8)
    thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)
    thresh = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)


    contours, hierarchy = cv.findContours(thresh, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)


    rect_candidates = []

    for i, cnt in enumerate(contours):
        area = cv.contourArea(cnt)
        if area < 500:
            continue

        perimeter = cv.arcLength(cnt, True)
        if perimeter < 100:
            continue

        epsilon = 0.01 * perimeter
        approx = cv.approxPolyDP(cnt, epsilon, True)

        if len(approx) != 4:
            continue

        if not cv.isContourConvex(approx):
            continue

        rect = cv.minAreaRect(cnt)
        rect_area = rect[1][0] * rect[1][1]
        if rect_area < 1:
            continue
        rect_ratio = area / rect_area

        if rect_ratio < 0.6:
            continue

        width_r, height_r = rect[1]
        aspect_ratio = min(width_r, height_r) / max(width_r, height_r)

        if aspect_ratio < 0.2:
            continue


        points = approx.reshape(-1, 2)
        valid_angles = True
        for j in range(4):
            p1 = points[j]
            p2 = points[(j+1) % 4]
            p3 = points[(j+2) % 4]
            v1 = p1 - p2
            v2 = p3 - p2
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
            if abs(angle - 90) >= 25:
                valid_angles = False
                break

        if valid_angles:
            ok_rect, metrics = is_distance_rect_candidate(approx, frame.shape)
            if ok_rect:
                rect_candidates.append((i, approx, area, metrics))

    if rect_candidates:
        max_candidate_area = max(item[2] for item in rect_candidates)
        rect_candidates = [
            item for item in rect_candidates
            if item[2] >= max_candidate_area * RECT_MIN_REL_AREA
        ]

    debug["total_contours"] = len(contours)
    debug["rect_candidates"] = len(rect_candidates)
    if not rect_candidates:
        return None, debug


    inner_rects = []

    if hierarchy is not None:
        hier = hierarchy[0]


        for idx, approx, area, metrics in rect_candidates:
            parent_idx = hier[idx][3]
            if parent_idx != -1:
                for p_idx, p_approx, p_area, p_metrics in rect_candidates:
                    if p_idx == parent_idx and p_area > area:
                        inner_rects.append((approx, area, metrics))
                        break


        for idx, approx, area, metrics in rect_candidates:
            child_idx = hier[idx][2]
            while child_idx != -1:
                for c_idx, c_approx, c_area, c_metrics in rect_candidates:
                    if c_idx == child_idx:
                        inner_rects.append((c_approx, c_area, c_metrics))
                        break
                child_idx = hier[child_idx][0]

    debug["inner_rects"] = len(inner_rects)


    best_rect = None
    best_area = 0

    if inner_rects:


        debug["method"] = "inner"

        best_score = float('inf')
        for approx, area, metrics in inner_rects:
            score = metrics["ar_diff"] * 10 + metrics["center_norm"] - metrics["area_ratio"] * 0.5
            if score < best_score:
                best_score = score
                best_rect = approx
                best_area = area
                debug["aspect_ratio"] = round(metrics["aspect_ratio"], 4)
                debug["center_offset"] = round(metrics["center_dist"], 1)

    if best_rect is None:
        debug["method"] = "outer"


        rect_list = [(approx, area, metrics) for _, approx, area, metrics in rect_candidates]
        scored_rects = []
        for rect_approx, area, metrics in rect_list:
            score = metrics["ar_diff"] * 5.0 + metrics["center_norm"] - metrics["area_ratio"] * 0.5
            scored_rects.append((score, rect_approx, area, metrics["aspect_ratio"], metrics["center_dist"]))

        if scored_rects:
            scored_rects.sort(key=lambda item: item[0])
            _, best_rect, best_area, best_ar, best_center_dist = scored_rects[0]
            debug["aspect_ratio"] = round(best_ar, 4)
            debug["center_offset"] = round(best_center_dist, 1)
        else:
            return None, debug

        if best_rect is None:
            return None, debug

    debug["area"] = int(best_area)


    outer_rect = cv.minAreaRect(best_rect.reshape(4, 1, 2).astype(np.float32))
    outer_area = outer_rect[1][0] * outer_rect[1][1]
    if outer_area > 0:
        debug["rect_ratio"] = round(best_area / outer_area, 4)


    initial_corners = order_points(best_rect.reshape(-1, 2).astype("float32"))
    refined_corners = refine_corners(frame, initial_corners, roi_size=21)

    return refined_corners, debug
