![SENTINEL — LOCAL MOTION PERCEPTION](assets/header.svg)

# SENTINEL

An OpenCV webcam prototype using adaptive background subtraction, morphology and contour area filtering to identify moving regions.

**Stack:** Python / OpenCV · **Stage:** Educational prototype · **Origin:** AI-assisted engineering lab

## Architecture

```text
Camera → foreground mask → regions
```

## Quick start

```bash
git clone https://github.com/JVP11/sentinel-vision.git
cd sentinel-vision
```

```bash
python -m pip install -r requirements.txt
python sentinel.py
```

## Expected behavior

Press Q to quit. Bounding boxes indicate candidate motion, not object classes or identities.

## Constraints & validation

Requires a webcam and desktop display. Lighting changes and camera motion may trigger false positives. No footage is saved. See the verification section for automated checks; full runtime validation is not recorded. Header graphics illustrate concepts, not measured outputs.

## Verification

[![Verify](https://github.com/JVP11/sentinel-vision/actions/workflows/verify.yml/badge.svg)](https://github.com/JVP11/sentinel-vision/actions/workflows/verify.yml)

Mocked camera failure and stream cleanup; not a real webcam test.

Run locally: `python -m unittest discover -v`.

## Offline analytics

Run `python analyze_video.py sample.mp4 --min-area 700` on footage you own or have permission to analyze. It outputs frame count, moving-region count and measured processing FPS as JSON. The first 30 frames warm up the background model. This is motion-region analytics, not semantic object recognition, identity tracking or a validated accuracy benchmark.

## Next steps

Add measured performance and an independently reviewed demonstration before claiming production readiness.

---

[JVP / Engineering portfolio](https://github.com/JVP11)

## NVIDIA acceleration benchmark

Use a compatible ONNX Runtime installation for the target platform and a local authorized single-input float32 ONNX model. CPU environments can install onnxruntime; CUDA and TensorRT require platform-compatible GPU builds and their matching runtime libraries. Do not install conflicting CPU/GPU packages in the same environment.

Run `python benchmark_inference.py model.onnx --backend cpu --shape 1 3 224 224`; select cuda or tensorrt when supported. The tool reports median/p95 session latency on seeded synthetic input and inspects ONNX Runtime profiling events for observed execution providers. It fails if the requested provider was not observed; mixed-provider graphs are reported explicitly. Profiling overhead is included. It does not measure camera end-to-end latency or model accuracy. GPU execution has not been validated on target hardware.
