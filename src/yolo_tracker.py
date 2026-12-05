import argparse
from pathlib import Path
import time

import cv2
import serial
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "gimbal_config.yaml"

# Пресеты классов COCO (переключаются клавишей [m])
CLASS_MODES: list[tuple[str, list[int] | None]] = [
    ("person", [0]),                # человек
    ("objects", [67, 41, 39, 32]),  # cell phone, cup, bottle, sports ball
    ("all", None),                  # любые объекты
]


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
        self._last_sent: tuple[int, int] | None = None

        self.ser = serial.Serial(
            serial_cfg["port"],
            int(serial_cfg["baud_rate"]),
            timeout=float(serial_cfg["timeout"]),
        )
        time.sleep(float(serial_cfg["init_delay"]))
        self.ser.reset_input_buffer()
        self.center()

    def send(self, pitch_us: float, yaw_us: float, force: bool = False) -> None:
        self.pitch = clamp(pitch_us, self.pitch_min, self.pitch_max)
        self.yaw = clamp(yaw_us, self.yaw_min, self.yaw_max)

        pair = (int(round(self.pitch)), int(round(self.yaw)))
        if not force and pair == self._last_sent:
            return

        self._last_sent = pair
        self.ser.write(f"{pair[0]},{pair[1]}\n".encode("ascii"))
        if self.ser.in_waiting:
            self.ser.reset_input_buffer()

    def step(self, delta_pitch: float, delta_yaw: float) -> None:
        self.send(self.pitch + delta_pitch, self.yaw + delta_yaw)

    def center(self) -> None:
        self.send(self.pitch_center, self.yaw_center, force=True)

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


def pick_target(
    boxes,
    last_center: tuple[float, float] | None,
    max_jump_px: float,
) -> tuple[int, int, int, int, int, float] | None:
    candidates = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        area = max(1.0, (x2 - x1) * (y2 - y1))
        candidates.append((int(x1), int(y1), int(x2), int(y2), cls_id, conf, cx, cy, area))

    if not candidates:
        return None

    # Если цель уже велась — держимся за ближайшую к прошлому центру
    if last_center is not None:
        lx, ly = last_center
        nearest = min(
            candidates,
            key=lambda c: ((c[6] - lx) ** 2 + (c[7] - ly) ** 2) ** 0.5,
        )
        dist = ((nearest[6] - lx) ** 2 + (nearest[7] - ly) ** 2) ** 0.5
        if dist <= max_jump_px:
            return nearest[:6]

    # Иначе выбираем самую крупную уверенную цель
    best = max(candidates, key=lambda c: c[8] * c[5])
    return best[:6]


def main() -> None:
    parser = argparse.ArgumentParser(description="FPV Gimbal YOLO Tracker")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)

    video_cfg = cfg["video"]
    gimbal_cfg = cfg["gimbal"]
    yolo_cfg = cfg["yolo"]

    invert_yaw = int(gimbal_cfg["invert_yaw"])
    invert_pitch = int(gimbal_cfg["invert_pitch"])

    model_path = Path(yolo_cfg["model_path"])
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Загрузка модели {model_path} ...")
    model = YOLO(str(model_path))

    imgsz = int(yolo_cfg["imgsz"])
    conf_thresh = float(yolo_cfg["conf"])
    speed_yaw = float(yolo_cfg["speed_yaw_us"])
    speed_pitch = float(yolo_cfg["speed_pitch_us"])
    max_step = float(yolo_cfg["max_step_us"])
    deadzone = int(yolo_cfg["deadzone_px"])
    smooth_alpha = float(yolo_cfg["smooth_alpha"])

    default_mode_name = str(yolo_cfg.get("default_mode", "person"))
    mode_idx = next(
        (i for i, (name, _) in enumerate(CLASS_MODES) if name == default_mode_name),
        0,
    )

    gimbal = GimbalController(cfg["serial"], gimbal_cfg)

    cap = cv2.VideoCapture(int(video_cfg["device_index"]), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, int(video_cfg["buffer_size"]))
    if not cap.isOpened():
        gimbal.close()
        raise RuntimeError(f"Не удалось открыть /dev/video{video_cfg['device_index']}")

    flip_frame = bool(video_cfg["flip_frame"])
    tracking_enabled = False
    smooth_center: tuple[float, float] | None = None
    last_seen = 0.0
    prev_time = time.monotonic()
    fps_ema = 0.0

    print("Клавиши: [Space] — старт/пауза, [m] — режим классов, [c] — центр, [q] — выход.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            if flip_frame:
                frame = cv2.flip(frame, -1)

            now = time.monotonic()
            dt = min(0.15, max(0.001, now - prev_time))
            prev_time = now
            fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt) if fps_ema > 0 else (1.0 / dt)

            h, w = frame.shape[:2]
            frame_cx, frame_cy = w // 2, h // 2

            mode_name, allowed_classes = CLASS_MODES[mode_idx]
            results = model.predict(
                frame,
                imgsz=imgsz,
                conf=conf_thresh,
                classes=allowed_classes,
                verbose=False,
            )

            # Сбрасываем память о прошлой цели, если она пропадала больше 1 сек
            active_last = smooth_center if (now - last_seen) < 1.0 else None
            target = pick_target(results[0].boxes, active_last, max_jump_px=0.45 * max(w, h))

            status = "TRACKING" if tracking_enabled else "PAUSED"

            if target is not None:
                x1, y1, x2, y2, cls_id, conf = target
                raw_cx = 0.5 * (x1 + x2)
                raw_cy = 0.5 * (y1 + y2)

                if active_last is None:
                    smooth_center = (raw_cx, raw_cy)
                else:
                    smooth_center = (
                        smooth_alpha * raw_cx + (1.0 - smooth_alpha) * active_last[0],
                        smooth_alpha * raw_cy + (1.0 - smooth_alpha) * active_last[1],
                    )
                last_seen = now

                obj_cx, obj_cy = int(round(smooth_center[0])), int(round(smooth_center[1]))
                dx = obj_cx - frame_cx
                dy = obj_cy - frame_cy

                label = f"{model.names[cls_id]} {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                )
                cv2.circle(frame, (obj_cx, obj_cy), 5, (0, 0, 255), -1)
                cv2.line(frame, (frame_cx, frame_cy), (obj_cx, obj_cy), (0, 255, 255), 2)

                if tracking_enabled:
                    delta_yaw = 0.0
                    delta_pitch = 0.0

                    if abs(dx) > deadzone:
                        err_x = dx / (w / 2.0)
                        delta_yaw = clamp(
                            err_x * speed_yaw * dt * invert_yaw, -max_step, max_step
                        )

                    if abs(dy) > deadzone:
                        err_y = dy / (h / 2.0)
                        delta_pitch = clamp(
                            err_y * speed_pitch * dt * invert_pitch, -max_step, max_step
                        )

                    if delta_yaw != 0.0 or delta_pitch != 0.0:
                        gimbal.step(delta_pitch, delta_yaw)
            else:
                if tracking_enabled:
                    status = "SEARCHING"

            # Мёртвая зона и прицел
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
                f"{status}{limit_flag} | Mode:{mode_name} | "
                f"P:{int(gimbal.pitch)} Y:{int(gimbal.yaw)} | FPS:{fps_ema:.1f}"
            )
            cv2.putText(frame, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.imshow("FPV Gimbal YOLO Tracker", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                tracking_enabled = not tracking_enabled
                print(f"[STATE] {'TRACKING' if tracking_enabled else 'PAUSED'}")
            elif key == ord("m"):
                mode_idx = (mode_idx + 1) % len(CLASS_MODES)
                smooth_center = None
                print(f"[MODE] {CLASS_MODES[mode_idx][0]}")
            elif key == ord("c"):
                gimbal.center()
                smooth_center = None
                print(f"[STATE] CENTERED ({int(gimbal.pitch)}, {int(gimbal.yaw)})")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        gimbal.close()


if __name__ == "__main__":
    main()
