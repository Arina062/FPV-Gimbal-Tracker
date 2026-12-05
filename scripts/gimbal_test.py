import time
from pathlib import Path

import serial
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "gimbal_config.yaml"


def main() -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ser_cfg = cfg["serial"]
    gim_cfg = cfg["gimbal"]
    pitch_min = int(gim_cfg["pitch_min_us"])
    pitch_max = int(gim_cfg["pitch_max_us"])
    pitch_center = int(gim_cfg["pitch_center_us"])
    yaw_min = int(gim_cfg["yaw_min_us"])
    yaw_max = int(gim_cfg["yaw_max_us"])
    yaw_center = int(gim_cfg["yaw_center_us"])

    ser = serial.Serial(ser_cfg["port"], int(ser_cfg["baud_rate"]), timeout=1.0)
    time.sleep(float(ser_cfg["init_delay"]))
    ser.reset_input_buffer()

    def send(pitch_us: int, yaw_us: int) -> None:
        ser.write(f"{pitch_us},{yaw_us}\n".encode("ascii"))
        reply = ser.readline().decode("ascii", errors="ignore").strip()
        print(f"-> {pitch_us},{yaw_us} | Arduino: {reply}")

    try:
        send(pitch_center, yaw_center)
        print(
            f"Ручной тест (Pitch: {pitch_min}..{pitch_max}, Yaw: {yaw_min}..{yaw_max}).\n"
            f"Ввод: 'pitch yaw', 'c' — центр ({pitch_center} {yaw_center}), 'q' — выход."
        )
        while True:
            raw = input("pitch yaw > ").strip().lower()
            if raw == "q":
                break
            if raw == "c":
                send(pitch_center, yaw_center)
                continue
            parts = raw.split()
            if len(parts) == 2 and all(p.isdigit() for p in parts):
                send(int(parts[0]), int(parts[1]))
            else:
                print(f"Нужны два числа, например: {pitch_center} {yaw_center}")
    finally:
        send(pitch_center, yaw_center)
        ser.close()


if __name__ == "__main__":
    main()
