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

Requires a webcam and desktop display. Lighting changes and camera motion may trigger false positives. No footage is saved. Runtime validation is not yet recorded. Header graphics illustrate concepts, not measured outputs.

## Next steps

Add reproducible tests, measured performance and an independently reviewed demonstration before claiming production readiness.

---

[JVP / Engineering portfolio](https://github.com/JVP11)
