import cv2 as cv
import numpy as np

from vision_config import *
from vision_detect import sorted_numbered_squares

_image2cv_unsupported = False

def maix_to_numpy(maix_img):
    global _image2cv_unsupported

    if maix_img is None:
        raise RuntimeError("camera read returned None")

    if not _image2cv_unsupported:
        try:
            from maix import image as maix_image
            if hasattr(maix_image, "image2cv"):
                return maix_image.image2cv(maix_img, ensure_bgr=True, copy=True)
        except Exception as exc:
            _image2cv_unsupported = True
            print(f"[warn] image2cv unsupported for this camera format, using raw YVU420SP: {exc}")

    w, h = maix_img.width(), maix_img.height()
    raw = maix_img.to_bytes()

    expected = w * h * 3 // 2
    if len(raw) != expected:
        raise RuntimeError(f"unexpected YVU420SP byte size: got {len(raw)}, expected {expected}")
    np_yuv = np.frombuffer(raw, dtype=np.uint8).reshape(int(h * 1.5), w)
    return cv.cvtColor(np_yuv, cv.COLOR_YUV2BGR_NV21)

def numpy_to_maix(np_bgr, maix_image_module):
    small = cv.resize(np_bgr, (DISP_WIDTH, DISP_HEIGHT))
    if hasattr(maix_image_module, "cv2image"):
        return maix_image_module.cv2image(small, bgr=True, copy=True)

    rgb = cv.cvtColor(small, cv.COLOR_BGR2RGB)
    if not rgb.flags["C_CONTIGUOUS"]:
        rgb = np.ascontiguousarray(rgb)
    if not hasattr(maix_image_module, "from_bytes"):
        raise RuntimeError("maix.image has neither cv2image nor from_bytes")
    return maix_image_module.from_bytes(
        DISP_WIDTH,
        DISP_HEIGHT,
        maix_image_module.Format.FMT_RGB888,
        rgb.tobytes(),
        True,
    )

def shape_summary_text(shape_info):
    if not shape_info:
        return "Shape:--"
    if shape_info.get("requested_missing"):
        return f"Shape:#{shape_info.get('requested_number')} not found"
    shape_type = shape_info.get("type", "unknown")
    if shape_info.get("number") is not None:
        shape_type = f"{shape_type}#{shape_info['number']}"
    measure = shape_info.get("measure_mm", None)
    label = shape_info.get("measure_label", "size")
    if measure is None:
        return f"Shape:{shape_type}"
    return f"Shape:{shape_type} {label}:{measure:.1f}mm"

def distance_result_text(dist_cm):
    if dist_cm is None:
        return "DIST=--"
    return f"DIST={dist_cm:.1f}cm"

def shape_result_text(shape_info):
    if not shape_info:
        return "SHAPE=none"

    if shape_info.get("requested_missing"):
        return f"SHAPE=square#{shape_info.get('requested_number')} NOT_FOUND"

    shape_type = shape_info.get("type", "unknown")
    if shape_info.get("number") is not None:
        shape_type = f"{shape_type}#{shape_info['number']}"
    measure = shape_info.get("measure_mm", None)
    label = shape_info.get("measure_label", "size")
    if measure is None:
        return f"SHAPE={shape_type} SIZE=--"

    if label == "side":
        value_name = "SIDE"
    elif label == "radius":
        value_name = "RADIUS"
    else:
        value_name = "SIZE"
    return f"SHAPE={shape_type} {value_name}={measure:.1f}mm"

def shape_result_extra_text(shape_info):
    if not shape_info:
        return ""

    extras = []
    if (not shape_info.get("requested_missing")) and shape_info.get("side_min_mm") is not None:
        extras.append(f"sides={shape_info['side_min_mm']:.1f}-{shape_info['side_max_mm']:.1f}mm")
    if shape_info.get("triangle_area_side_mm") is not None:
        extras.append(f"area_ref={shape_info['triangle_area_side_mm']:.1f}mm")
    if shape_info.get("center_offset_mm") is not None:
        extras.append(f"off={shape_info['center_offset_mm']:.1f}mm")
    if shape_info.get("square_count") is not None:
        extras.append(f"squares={shape_info['square_count']}")
    if shape_info.get("numbered_count"):
        extras.append(f"numbered={shape_info['numbered_count']}")
    if shape_info.get("selected_mode") is not None:
        extras.append(f"mode={shape_info['selected_mode']}")
    return " | ".join(extras)

def numbered_squares_result_text(shape_info):
    if not shape_info:
        return ""
    numbered = shape_info.get("numbered_squares") or []
    if not numbered:
        return ""

    parts = []
    for item in sorted_numbered_squares(numbered):
        number = item.get("number")
        measure = item.get("measure_mm")
        if number is None or measure is None:
            continue
        parts.append(f"#{number} SIDE={measure:.1f}mm")
    if not parts:
        return ""
    return "NUMBERED " + " | ".join(parts)

def draw_on_numpy(np_bgr, corners, det_dbg, dist_cm, dist_mm, tvec,
                  width, height, fps, frame_count, log_lines, shape_info=None):
    overlay_y = 4
    line_h =  16
    GREEN  = (0, 255, 0)
    RED    = (0, 0, 255)
    YELLOW = (0, 255, 255)
    WHITE  = (255, 255, 255)
    BLUE   = (255, 0, 0)
    BLACK  = (0, 0, 0)
    MAGENTA = (255, 0, 255)
    CYAN = (255, 255, 0)
    font = cv.FONT_HERSHEY_SIMPLEX

    def draw_target_shape(candidate, text, main_color, mid_color):
        if not candidate or candidate.get("contour_image") is None:
            return
        contour = candidate["contour_image"]
        cv.drawContours(np_bgr, [contour], 0, BLACK, OVERLAY_TARGET_OUTLINE_THICKNESS + 2)
        cv.drawContours(np_bgr, [contour], 0, mid_color, OVERLAY_TARGET_OUTLINE_THICKNESS)
        cv.drawContours(np_bgr, [contour], 0, main_color, OVERLAY_TARGET_THICKNESS)
        sx, sy = candidate["center_image"]
        cv.circle(np_bgr, (int(sx), int(sy)), OVERLAY_CENTER_RADIUS + 3, BLACK, -1)
        cv.circle(np_bgr, (int(sx), int(sy)), OVERLAY_CENTER_RADIUS, main_color, -1)
        cv.putText(np_bgr, text,
                   (int(sx) + 14, int(sy) - 10), font, 0.8, BLACK, OVERLAY_TEXT_THICKNESS + 2)
        cv.putText(np_bgr, text,
                   (int(sx) + 14, int(sy) - 10), font, 0.8, mid_color, OVERLAY_TEXT_THICKNESS)


    pts = corners.reshape(-1, 1, 2).astype(np.int32)
    cv.drawContours(np_bgr, [pts], 0, GREEN, OVERLAY_RECT_THICKNESS)
    for c in corners:
        cv.circle(np_bgr, (int(c[0]), int(c[1])), 6, RED, -1)

    numbered_squares = shape_info.get("numbered_squares", []) if shape_info else []
    if numbered_squares:
        requested_number = shape_info.get("requested_number")
        selected_number = shape_info.get("number")
        for item in numbered_squares:
            number = item.get("number")
            measure = item.get("measure_mm")
            if number is None or measure is None:
                continue
            label = f"#{number} {measure:.1f}mm"
            is_primary = (
                (requested_number is not None and number == requested_number)
                or (requested_number is None and number == selected_number)
            )
            draw_target_shape(item, label, MAGENTA if is_primary else CYAN, YELLOW if is_primary else CYAN)
    elif shape_info and shape_info.get("contour_image") is not None:
        draw_target_shape(shape_info, shape_summary_text(shape_info), MAGENTA, YELLOW)


    if dist_cm is not None:
        cv.putText(np_bgr, f"Distance: {dist_cm:.1f} cm",
                   (4, height - 36), font, 0.8, GREEN, 2)
    if shape_info:
        cv.putText(np_bgr, shape_summary_text(shape_info),
                   (4, height - 70), font, 0.8, BLACK, OVERLAY_TEXT_THICKNESS + 2)
        cv.putText(np_bgr, shape_summary_text(shape_info),
                   (4, height - 70), font, 0.8, MAGENTA, OVERLAY_TEXT_THICKNESS)


    right_x = width - 260
    bottom_y = height - 10
    log_lines.clear()
    log_lines.append((right_x, bottom_y, f"Dist:{dist_cm:.1f}cm" if dist_cm else "Dist:--"))
    log_lines.append((right_x, bottom_y - line_h, shape_summary_text(shape_info)))
    numbered_text = numbered_squares_result_text(shape_info)
    if numbered_text:
        log_lines.append((right_x, bottom_y - line_h * 2, numbered_text))
    log_lines.append((right_x, bottom_y - line_h * 3, f"FPS:{fps:.1f}"))

    for lx, ly, txt in log_lines:
        cv.putText(np_bgr, txt, (lx, ly), font, 0.45, WHITE, 1)


    for i, c in enumerate(corners):
        cv.putText(np_bgr, f"P{i+1}:({c[0]:.1f},{c[1]:.1f})",
                   (4, overlay_y + line_h * i), font, 0.45, YELLOW, 1)


    if dist_cm is None and tvec is None:
        cv.putText(np_bgr, "No rect", (4, 30), font, 0.6, RED, 2)
    return overlay_y + line_h * 4
