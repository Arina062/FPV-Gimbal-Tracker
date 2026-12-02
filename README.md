# FPV Gimbal Tracker

Тестовый стенд автономного слежения за объектами на базе 2-осевого FPV-подвеса **XR-Robot C-20D**, аналоговой камеры **RunCam Phoenix 2 SP**, **EasyCap** и **Arduino Nano**.

## Статус проекта
- [x] Собрана разборная аппаратная схема (12V питание, общая земля, видеозахват `/dev/video2`)
- [x] Определена распиновка C-20D (`PWM3`/`Pitch` → `D9`, `PWM4`/`Yaw` → `D10`)
- [x] Реализована прошивка-мост Arduino (`firmware/gimbal_controller/`) и ручной тест осей (`scripts/gimbal_test.py`)
- [ ] Отладка алгоритма слежения и режимов управления (`src/motion_tracker.py` — WIP)
- [ ] Интеграция детектора на базе YOLO (`weights/`)

## Структура репозитория
- `configs/gimbal_config.yaml` — параметры Serial, видеопотока, осей подвеса и детектора
- `docs/wiring_and_pinout.md` — схема подключения, распиновка C-20D и фото в `docs/schematics/`
- `firmware/gimbal_controller/` — скетч Arduino Nano (USB Serial → PWM)
- `hardware/bom.md` — список комплектующих
- `scripts/gimbal_test.py` — ручной CLI-тест углов/скоростей по обеим осям
- `src/motion_tracker.py` — прототип трекера по движению (OpenCV)

## Быстрый старт
```bash
pip install -r requirements.txt
python3 scripts/gimbal_test.py     # ручная проверка осей
python3 src/motion_tracker.py      # запуск трекера (Space — вкл/выкл моторы, c — центр, q — выход)

