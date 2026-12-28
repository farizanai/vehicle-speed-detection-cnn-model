"""Measure vehicle speeds in a video.

    python -m speedcam.run video.mp4 --camera camera.json --output results
"""
import argparse
import csv
import json
from pathlib import Path

import cv2

from .detector import DETECTORS
from .geometry import RoadPlane
from .speed import measure
from .tracker import Tracker


def load_camera(path):
    c = json.loads(Path(path).read_text())
    plane = RoadPlane(c["image_points"], c["road_points"])
    return plane, [tuple(l) for l in c["lanes"]], tuple(c["zone"]), c.get("fps")


def process(video, camera, detector):
    """Returns the readings, the finished tracks and the frame rate."""
    plane, lanes, zone, fps = load_camera(camera)
    source = cv2.VideoCapture(str(video))
    if not source.isOpened():
        raise SystemExit(f"Can't open {video}")
    fps = fps or source.get(cv2.CAP_PROP_FPS)
    if not fps:
        raise SystemExit('The video has no frame rate. Add "fps" to the camera file.')
    tracker, number = Tracker(), 0
    while True:
        ok, frame = source.read()
        if not ok:
            break
        tracker.update(number, *detector(frame))
        number += 1
    source.release()
    tracks = tracker.close()
    readings = [r for r in (measure(t, plane, lanes, zone, fps) for t in tracks) if r]
    return sorted(readings, key=lambda r: r.start_frame), tracks, fps


def annotate(video, output, readings, tracks, fps):
    """Writes a copy of the video with boxes and speeds."""
    speeds = {r.track_id: r for r in readings if r.kmh}
    by_frame = {}
    for t in tracks:
        for f, box in zip(t.frames, t.boxes):
            by_frame.setdefault(f, []).append((t, box))
    source, writer, number = cv2.VideoCapture(str(video)), None, 0
    while True:
        ok, frame = source.read()
        if not ok:
            break
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        for track, box in by_frame.get(number, []):
            x0, y0, x1, y1 = (int(v) for v in box)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 255), 2)
            r = speeds.get(track.id)
            text = f"{r.kmh:.0f} km/h" if r and number >= r.end_frame else track.label
            cv2.putText(frame, text, (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        writer.write(frame)
        number += 1
    source.release()
    if writer:
        writer.release()


def main():
    parser = argparse.ArgumentParser(description="Measure vehicle speeds in a video.")
    parser.add_argument("video")
    parser.add_argument("--camera", required=True, help="camera file, see data/example_camera.json")
    parser.add_argument("--detector", choices=DETECTORS, default="cnn")
    parser.add_argument("--output", default="results")
    parser.add_argument("--no-video", action="store_true", help="save only the table")
    args = parser.parse_args()

    readings, tracks, fps = process(args.video, args.camera, DETECTORS[args.detector]())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "speeds.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["vehicle", "type", "lane", "start_frame", "end_frame", "speed_kmh", "note"])
        for r in readings:
            speed = f"{r.kmh:.1f}" if r.kmh else ""
            writer.writerow([r.track_id, r.label, r.lane, r.start_frame, r.end_frame, speed, r.note])
    if not args.no_video:
        annotate(args.video, out / "annotated.mp4", readings, tracks, fps)
    print(f"{sum(r.kmh is not None for r in readings)} speeds saved to {out}")


if __name__ == "__main__":
    main()
