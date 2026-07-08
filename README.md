# AI-Powered Autonomous Pacing Bot

An embedded AI pacing robot that provides a visual pacing reference for runners and real-time running form feedback.

## What it does

- Follows track lines autonomously using a front-facing camera.
- Maintains target running pace with encoder feedback and PID control.
- Analyzes running form in real time using side-view video.
- Runs computer vision and inference on an RK3588 embedded platform.
- Uses Arduino Nano microcontrollers for low-level steering and speed control.

## Key results

- 92.67% trackline segmentation accuracy.
- 1.96% average speed error.
- 88.9% running-form classification agreement with expert evaluation.
- About 40 FPS for the trackline recognition pipeline.

## Repository contents

- `src/car/`: RK3588 trackline-following and NPU inference code.
- `src/posture/`: running posture analysis code.
- `src/handle/`: controller and serial communication code.
- `src/arduino/`: microcontroller sketch.
- `docs/research-paper.pdf`: project paper.
- `assets/gsef-poster.png`: poster preview.

Large videos, virtual environments, model weights, and raw experiment media are intentionally excluded.

## Tech stack

Python, OpenCV, YOLO-style segmentation, MediaPipe Pose, RKNN/RK3588, Arduino, serial communication, PID control.
