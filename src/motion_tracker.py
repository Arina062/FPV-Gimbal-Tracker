import argparse
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np
import serial
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "gimbal_config.yaml"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


class GimbalController:
    def __init__(self, serial_cfg: dict, gimbal_cfg: dict) -> None:
        self.pitch_min = float(gimbal_cfg["pitch_min_us"])
        self.pitch_max = float(gimbal_cfg["pitch_max_us"])
        self.pitch_center = float(gimbal_cfg["pitch_center_us"])

        self.yaw_min = float(gimbal_cfg["yaw_min_us"])
        self.yaw_max = float(gimbal_cfg["yaw_max_us"])
        self.yaw_center = float(gimbal_cfg["yaw_center_us"])

        self.pitch = self.pitch_center
        self.yaw = self.yaw_center

        self.ser = serial.Serial(
            serial_cfg["port"],
            int(serial_cfg["baud_rate"]),
            timeout=float(serial_cfg["timeout"]),
        )
        time.sleep(float(serial_cfg["init_delay"]))
        self.ser.reset_input_buffer()
        self.center()

    def send(self, pitch_us: float, yaw_us: float) -> None:
        self.pitch = clamp(pitch_us, self.pitch_min, self.pitch_max)
        self.yaw = clamp(yaw_us, self.yaw_min, self.yaw_max)

        cmd = f"{int(round(self.pitch))},{int(round(self.yaw))}\n"
        self.ser.write(cmd.encode("ascii"))
        if self.ser.in_waiting:
            self.ser.reset_input_buffer()

    def step(self, delta_pitch: float, delta_yaw: float) -> None:
        self.send(self.pitch + delta_pitch, self.yaw + delta_yaw)

    def center(self) -> None:
        self.send(self.pitch_center, self.yaw_center)

    def at_limit(self) -> bool:
        return (
            self.pitch in (self.pitch_min, self.pitch_max)
            or self.yaw in (self.yaw_min, self.yaw_max)
        )

    def close(self) -> None:
        try:
            self.center()
        finally:
            self.ser.close()


def preprocess_gray(frame: np.ndarray, blur_k: int) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    offset = int(round(128.0 - float(np.mean(gray))))
    norm = np.clip(gray.astype(np.int16) + offset, 0, 255).astype(np.uint8)
    return cv2.medianBlur(norm, blur_k)


def main() -> None:
    parser = argparse.ArgumentParser(description="FPV Gimbal Motion Tracker")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)

    video_cfg = cfg["video"]
    gimbal_cfg = cfg["gimbal"]
    ctrl_cfg = cfg["control"]
    motion_cfg = cfg["motion"]

    invert_yaw = int(gimbal_cfg["invert_yaw"])
    invert_pitch = int(gimbal_cfg["invert_pitch"])
    kp_yaw = float(ctrl_cfg["kp_yaw"])
    kp_pitch = float(ctrl_cfg["kp_pitch"])
    max_step = float(ctrl_cfg["max_step_us"])
    deadzone = int(ctrl_cfg["deadzone_px"])
    cooldown = float(ctrl_cfg["move_cooldown"])
    confirm_frames = max(1, int(ctrl_cfg["confirm_frames"]))

    min_area = float(motion_cfg["min_contour_area"])
    max_area_ratio = float(motion_cfg["max_area_ratio"])
    motion_thresh = int(motion_cfg["threshold"])
    blur_k = max(3, int(motion_cfg["blur_kernel"]) | 1)
    border_crop = int(motion_cfg["border_crop_px"])

    gimbal = GimbalController(cfg["serial"], gimbal_cfg)

    cap = cv2.VideoCapture(int(video_cfg["device_index"]), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, int(video_cfg["buffer_size"]))
    if not cap.isOpened():
        gimbal.close()
        raise RuntimeError(f"Не удалось открыть /dev/video{video_cfg['device_index']}")

    flip_frame = bool(video_cfg["flip_frame"])
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    frame_buf: deque[np.ndarray] = deque(maxlen=3)
    tracking_enabled = False
    settle_until = time.monotonic() + 0.5
    hit_streak = 0

    print("Клавиши: [Space] — старт/пауза, [c] — центр, '[' / ']' — порог -/+, [q] — выход.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            if flip_frame:
                frame = cv2.flip(frame, -1)

            h, w = frame.shape[:2]
            frame_cx, frame_cy = w // 2, h // 2
            max_area = w * h * max_area_ratio

            now = time.monotonic()
            thresh = np.zeros((h, w), dtype=np.uint8)
            raw_max_area = 0.0
            status = "PAUSED" if not tracking_enabled else "TRACKING"

            if tracking_enabled and now < settle_until:
                status = "SETTLING"
                frame_buf.clear()
                hit_streak = 0
            else:
                gray = preprocess_gray(frame, blur_k)
                frame_buf.append(gray)

                if len(frame_buf) == 3:
                    d1 = cv2.absdiff(frame_buf[2], frame_buf[1])
                    d2 = cv2.absdiff(frame_buf[1], frame_buf[0])
                    diff = cv2.bitwise_and(d1, d2)

                    _, thresh = cv2.threshold(diff, motion_thresh, 255, cv2.THRESH_BINARY)

                    if border_crop > 0:
                        thresh[:border_crop, :] = 0
                        thresh[-border_crop:, :] = 0
                        thresh[:, :border_crop] = 0
                        thresh[:, -border_crop:] = 0

                    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_kernel)
                    thresh = cv2.dilate(thresh, dilate_kernel, iterations=2)

                    contours, _ = cv2.findContours(
                        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )

                    best_cnt = None
                    best_area = 0.0
                    for cnt in contours:
                        area = cv2.contourArea(cnt)
                        if area > raw_max_area:
                            raw_max_area = area
                        if min_area <= area <= max_area and area > best_area:
                            best_area = area
                            best_cnt = cnt

                    if best_cnt is not None:
                        x, y, bw, bh = cv2.boundingRect(best_cnt)
                        obj_cx = x + bw // 2
                        obj_cy = y + bh // 2
                        dx = obj_cx - frame_cx
                        dy = obj_cy - frame_cy

                        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
                        cv2.circle(frame, (obj_cx, obj_cy), 5, (0, 0, 255), -1)
                        cv2.line(frame, (frame_cx, frame_cy), (obj_cx, obj_cy), (0, 255, 255), 2)

                        if abs(dx) > deadzone or abs(dy) > deadzone:
                            hit_streak += 1
                        else:
                            hit_streak = 0

                        if tracking_enabled and hit_streak >= confirm_frames:
                            step_yaw = 0.0
                            step_pitch = 0.0
                            if abs(dx) > deadzone:
                                err_x = dx / (w / 2.0)
                                step_yaw = clamp(err_x * kp_yaw * invert_yaw, -max_step, max_step)
                            if abs(dy) > deadzone:
                                err_y = dy / (h / 2.0)
                                step_pitch = clamp(err_y * kp_pitch * invert_pitch, -max_step, max_step)

                            gimbal.step(step_pitch, step_yaw)
                            print(
                                f"[MOVE] dx={dx:+4d} dy={dy:+4d} area={int(best_area):5d} "
                                f"-> P:{int(gimbal.pitch)} Y:{int(gimbal.yaw)}"
                            )
                            settle_until = now + cooldown
                            frame_buf.clear()
                            hit_streak = 0
                    else:
                        hit_streak = 0

            cv2.rectangle(
                frame,
                (frame_cx - deadzone, frame_cy - deadzone),
                (frame_cx + deadzone, frame_cy + deadzone),
                (255, 200, 0),
                1,
            )
            cv2.drawMarker(frame, (frame_cx, frame_cy), (255, 200, 0), cv2.MARKER_CROSS, 16, 1)

            limit_flag = " [LIMIT]" if gimbal.at_limit() else ""
            hud = (
                f"{status}{limit_flag} | P:{int(gimbal.pitch)} Y:{int(gimbal.yaw)} "
                f"| Thr:{motion_thresh} | RawArea:{int(raw_max_area)}"
            )
            cv2.putText(frame, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.imshow("FPV Gimbal Motion Tracker", frame)
            cv2.imshow("Motion Mask", thresh)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                tracking_enabled = not tracking_enabled
                frame_buf.clear()
                hit_streak = 0
                settle_until = time.monotonic() + 0.3
                print(f"[STATE] {'TRACKING' if tracking_enabled else 'PAUSED'}")
            elif key == ord("c"):
                gimbal.center()
                frame_buf.clear()
                hit_streak = 0
                settle_until = time.monotonic() + cooldown
                print(f"[STATE] CENTERED ({int(gimbal.pitch)}, {int(gimbal.yaw)})")
            elif key == ord("]"):
                motion_thresh = min(120, motion_thresh + 2)
            elif key == ord("["):
                motion_thresh = max(5, motion_thresh - 2)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        gimbal.close()


if __name__ == "__main__":
    main()
