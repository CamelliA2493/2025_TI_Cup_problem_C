import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2 as cv
import vision_config as cfg
import vision_detect as detect
import vision_render as render


def main():
    from maix import camera, display, image as maix_image, time as maix_time

    print("[init] opening camera ...")
    cam = camera.Camera(cfg.TARGET_WIDTH, cfg.TARGET_HEIGHT, maix_image.Format.FMT_YVU420SP, fps=30, buff_num=3)
    cam.skip_frames(10)

    w = cam.width()
    h = cam.height()
    fps = cam.fps()
    print(f"[init] camera: {w}x{h} @ {fps}fps")

    if detect.camera_matrix is None:
        detect.init_calibration(w, h)

    disp = display.Display()
    fps_timer = maix_time.FPS()

    print("[init] started. Press Ctrl+C to stop.")
    print("=" * 55)

    frame_count = 0
    log_lines = []
    requested_square_number = detect.load_requested_square_number()
    if requested_square_number is None:
        print("[init] square mode: smallest square")
    else:
        print(f"[init] square mode: requested number {requested_square_number}")

    while True:
        fps_timer.start()
        t0 = time.time()

        maix_img = cam.read()
        np_bgr = render.maix_to_numpy(maix_img)
        t_cap = (time.time() - t0) * 1000

        t1 = time.time()
        corners, det_dbg = detect.detect_rectangle(np_bgr)
        t_detect = (time.time() - t1) * 1000

        dist_mm = dist_cm = None
        tvec = None
        undistorted_corners = None
        rect_orientation = "none"
        obj_w = obj_h = 0
        t_shape = 0
        shape_info = None
        shape_dbg = {"reason": "not_run", "contours": 0, "candidates": 0}

        if corners is not None:
            if detect.camera_matrix is not None:
                undistorted_corners = detect.undistort_corners(corners)
                _object_points, rect_orientation, obj_w, obj_h = detect.object_points_for_corners(undistorted_corners)
                pnp_dist_coeffs = None if detect.undistorter is not None else detect.dist_coeffs
                dist_mm, dist_cm, _rvec, tvec = detect.compute_distance_pnp(
                    undistorted_corners, _object_points, detect.camera_matrix, pnp_dist_coeffs
                )
            else:
                undistorted_corners = corners.copy()
                _object_points, rect_orientation, obj_w, obj_h = detect.object_points_for_corners(corners)

            t2 = time.time()
            shape_info, shape_dbg = detect.detect_square_targets(
                np_bgr,
                corners,
                obj_w,
                obj_h,
                requested_square_number,
            )
            if shape_info is None and requested_square_number is None:
                shape_info, shape_dbg = detect.detect_center_shape(np_bgr, corners, obj_w, obj_h)
            t_shape = (time.time() - t2) * 1000

            render.draw_on_numpy(np_bgr, corners, det_dbg, dist_cm, dist_mm, tvec, w, h, fps, frame_count, log_lines, shape_info)

            if frame_count % cfg.RESULT_LOG_INTERVAL == 0:
                print(f"RESULT F{frame_count} | {render.distance_result_text(dist_cm)} | {render.shape_result_text(shape_info)}")
                if shape_info:
                    numbered_text = render.numbered_squares_result_text(shape_info)
                    if numbered_text:
                        print(numbered_text)
                if cfg.LOG_VERBOSE and frame_count % cfg.DETAIL_LOG_INTERVAL == 0:
                    print(f"DEBUG cap={t_cap:.0f}ms rect={t_detect:.0f}ms shape={t_shape:.0f}ms")
                    print(f"DEBUG method={det_dbg['method']} cands={det_dbg['rect_candidates']}/{det_dbg['total_contours']} inner={det_dbg['inner_rects']}")
                    print(f"DEBUG object={rect_orientation} {obj_w:.0f}x{obj_h:.0f}mm")
        else:
            cv.putText(np_bgr, "No rect", (4, 30), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv.putText(np_bgr, f"F{frame_count} {w}x{h} {fps:.1f}fps", (4, h - 10), cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        frame_count += 1

        out_img = render.numpy_to_maix(np_bgr, maix_image)
        disp.show(out_img)

        fps_timer.end()
        del maix_img, out_img


if __name__ == "__main__":
    main()
