"""Offline motion-region analytics for owned or authorized sample footage."""
import argparse
import json
import time
import cv2

def analyze(path, min_area=700):
    if min_area <= 0:
        raise ValueError("min-area must be positive")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open video")
    model = cv2.createBackgroundSubtractorMOG2()
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(5,5))
    frames = motion_frames = regions = 0
    start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            mask = model.apply(frame)
            mask = cv2.threshold(mask,200,255,cv2.THRESH_BINARY)[1]
            mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
            contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            count = sum(cv2.contourArea(c)>=min_area for c in contours)
            frames += 1
            # First 30 frames warm up background model.
            if frames > 30:
                motion_frames += int(count>0)
                regions += count
    finally:
        cap.release()
    seconds = time.perf_counter()-start
    return {"frames":frames,"analyzed_frames":max(0,frames-30),"motion_frames":motion_frames,
            "motion_regions":regions,"elapsed_s":round(seconds,3),"processing_fps":round(frames/max(seconds,1e-9),2)}

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--min-area",type=int,default=700)
    args=p.parse_args()
    print(json.dumps(analyze(args.video,args.min_area),indent=2))
