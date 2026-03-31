"""
Table Monitoring System — Prototype
Detects table state (empty/occupied) using YOLOv8n person detection.
Tracks events and calculates average time between guest departure and next approach.

Usage:
    python main.py --video video1.mp4 [--roi] [--no-display]

Arguments:
    --video       Path to input video file (required)
    --roi         Force re-selection of ROI (table zone) even if saved coords exist
    --no-display  Run without showing live preview window (faster, for servers)
"""

import argparse
import json
import os
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
ROI_SAVE_FILE = "roi_coords.json"   # saved ROI so you don't re-select every run
EMPTY_THRESHOLD_SEC = 3.0           # seconds without person → table is "empty"
PERSON_CLASS_ID = 0                 # YOLO class 0 = person
DETECTION_CONFIDENCE = 0.40         # min confidence for person detection
FOOT_POINT_RATIO = 0.85             # use bottom 15% of bbox as "person position"
                                    # (feet are better than center for table zones)
OUTPUT_VIDEO = "output.mp4"
REPORT_FILE = "report.txt"

# Visual colours  (BGR)
COLOR_EMPTY = (50, 200, 50)         # green  — table is free
COLOR_OCCUPIED = (30, 30, 220)      # red    — table is occupied
COLOR_APPROACH = (30, 200, 220)     # yellow — someone just approached
COLOR_TEXT_BG = (20, 20, 20)
COLOR_TEXT = (255, 255, 255)


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def load_yolo():
    """Load YOLOv8n model. Downloads weights on first run (~6 MB)."""
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        print("[INFO] YOLOv8n loaded successfully.")
        return model
    except ImportError:
        raise SystemExit(
            "[ERROR] ultralytics not installed.\n"
            "  Run:  pip install ultralytics"
        )


def select_roi(frame: np.ndarray, saved_path: str, force: bool) -> tuple:
    """
    Let user draw a rectangle (ROI) around the table.
    Saves coords to JSON so subsequent runs skip the selection step.
    Returns (x, y, w, h).
    """
    if not force and os.path.exists(saved_path):
        with open(saved_path) as f:
            roi = json.load(f)
        print(f"[INFO] Loaded saved ROI: {roi}")
        return tuple(roi)

    print("[INFO] Draw a rectangle around the table you want to monitor.")
    print("       Press SPACE or ENTER to confirm, C to cancel.")
    roi = cv2.selectROI("Select Table ROI — press SPACE to confirm", frame,
                        fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    if roi == (0, 0, 0, 0):
        raise SystemExit("[ERROR] No ROI selected. Exiting.")
    with open(saved_path, "w") as f:
        json.dump(list(roi), f)
    print(f"[INFO] ROI saved: {roi}")
    return roi


def foot_point(bbox) -> tuple:
    """
    Returns the 'foot point' of a detection bounding box —
    a point near the bottom-centre that represents where the person stands.
    bbox = (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = bbox
    cx = int((x1 + x2) / 2)
    cy = int(y1 + (y2 - y1) * FOOT_POINT_RATIO)
    return cx, cy


def point_in_roi(point: tuple, roi: tuple) -> bool:
    """Check if (px, py) is inside the ROI rectangle."""
    px, py = point
    rx, ry, rw, rh = roi
    return rx <= px <= rx + rw and ry <= py <= ry + rh


def draw_overlay(frame: np.ndarray, roi: tuple, state: str,
                 stats: dict, fps: float) -> np.ndarray:
    """Draw ROI box, state label, and live stats onto the frame."""
    x, y, w, h = roi

    # choose colour by state
    color = {
        "EMPTY": COLOR_EMPTY,
        "OCCUPIED": COLOR_OCCUPIED,
        "APPROACH": COLOR_APPROACH,
    }.get(state, COLOR_EMPTY)

    # ROI rectangle (thick border)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)

    # state label above the box
    label = f"TABLE: {state}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), COLOR_TEXT_BG, -1)
    cv2.putText(frame, label, (x + 3, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # stats panel (top-left corner)
    lines = [
        f"Events logged : {stats['total_events']}",
        f"Avg wait time : {stats['avg_wait']:.1f}s" if stats['avg_wait'] else "Avg wait time : n/a",
        f"FPS           : {fps:.1f}",
    ]
    for i, line in enumerate(lines):
        ypos = 24 + i * 22
        cv2.rectangle(frame, (8, ypos - 16), (300, ypos + 4), COLOR_TEXT_BG, -1)
        cv2.putText(frame, line, (10, ypos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)

    return frame


# ──────────────────────────────────────────────────────────────────────────────
# EVENT TRACKER
# ──────────────────────────────────────────────────────────────────────────────

class TableTracker:
    """
    Finite-state machine for one table zone.

    States:
        EMPTY    — no person detected for >= EMPTY_THRESHOLD_SEC
        OCCUPIED — at least one person is in the zone
        APPROACH — first frame of a new occupancy after a period of emptiness
    """

    def __init__(self):
        self.state = "EMPTY"
        self.last_person_ts: float = None   # timestamp of last detection in zone
        self.became_empty_ts: float = None  # timestamp when zone became empty
        self.events: list = []              # list of event dicts → DataFrame later
        self.wait_times: list = []          # durations from empty → next approach

    def update(self, person_in_zone: bool, timestamp: float):
        """
        Call once per frame with whether a person was detected in the zone.
        timestamp — video time in seconds.
        """
        prev_state = self.state

        if person_in_zone:
            self.last_person_ts = timestamp

            if self.state == "EMPTY":
                # someone just approached an empty table
                wait = None
                if self.became_empty_ts is not None:
                    wait = timestamp - self.became_empty_ts
                    self.wait_times.append(wait)
                self.state = "APPROACH"
                self._log("APPROACH", timestamp, wait_sec=wait)

            elif self.state == "APPROACH":
                # continue being occupied
                self.state = "OCCUPIED"
                self._log("OCCUPIED", timestamp)

            elif self.state == "OCCUPIED":
                pass  # stay occupied, no new event

        else:
            # no person in zone this frame
            if self.state in ("OCCUPIED", "APPROACH"):
                if self.last_person_ts is not None:
                    gap = timestamp - self.last_person_ts
                    if gap >= EMPTY_THRESHOLD_SEC:
                        self.state = "EMPTY"
                        self.became_empty_ts = timestamp
                        self._log("EMPTY", timestamp)
                else:
                    self.state = "EMPTY"
                    self.became_empty_ts = timestamp
                    self._log("EMPTY", timestamp)

        return self.state

    def _log(self, event_type: str, ts: float, wait_sec=None):
        self.events.append({
            "event":      event_type,
            "video_time": round(ts, 2),
            "wall_time":  str(timedelta(seconds=int(ts))),
            "wait_sec":   round(wait_sec, 2) if wait_sec is not None else None,
        })

    def get_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.events)

    def avg_wait_time(self) -> float:
        if not self.wait_times:
            return 0.0
        return float(np.mean(self.wait_times))

    def stats(self) -> dict:
        return {
            "total_events": len(self.events),
            "avg_wait":     self.avg_wait_time(),
        }


# ──────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def run(video_path: str, force_roi: bool, no_display: bool):
    # ── 1. Open video ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Video: {width}x{height} @ {fps_src:.1f} fps, {total_frames} frames")

    # ── 2. Read first frame and select ROI ────────────────────────────────────
    ret, first_frame = cap.read()
    if not ret:
        raise SystemExit("[ERROR] Cannot read first frame.")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind

    roi = select_roi(first_frame, ROI_SAVE_FILE, force=force_roi)

    # ── 3. Load YOLO ──────────────────────────────────────────────────────────
    model = load_yolo()

    # ── 4. Output video writer ────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps_src, (width, height))

    # ── 5. Main loop ──────────────────────────────────────────────────────────
    tracker = TableTracker()
    frame_idx = 0
    fps_display = fps_src
    t_loop_start = time.time()

    print("[INFO] Processing video… (press Q in preview window to quit early)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        video_ts = frame_idx / fps_src  # current video position in seconds

        # ── YOLO inference ────────────────────────────────────────────────────
        results = model(frame, classes=[PERSON_CLASS_ID],
                        conf=DETECTION_CONFIDENCE, verbose=False)

        person_in_zone = False

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                fp = foot_point((x1, y1, x2, y2))

                in_zone = point_in_roi(fp, roi)
                if in_zone:
                    person_in_zone = True

                # draw thin bbox for every detected person
                box_color = (0, 255, 255) if in_zone else (180, 180, 180)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)
                cv2.circle(frame, fp, 5, box_color, -1)  # foot point dot

        # ── Update state machine ──────────────────────────────────────────────
        state = tracker.update(person_in_zone, video_ts)

        # ── Draw overlay ──────────────────────────────────────────────────────
        # live fps estimate (rolling average of last 30 frames)
        if frame_idx % 30 == 0:
            elapsed = time.time() - t_loop_start
            fps_display = 30 / elapsed if elapsed > 0 else fps_src
            t_loop_start = time.time()

        frame = draw_overlay(frame, roi, state, tracker.stats(), fps_display)

        # progress bar (bottom strip)
        progress = int(width * frame_idx / max(total_frames, 1))
        cv2.rectangle(frame, (0, height - 4), (progress, height), (100, 200, 100), -1)

        writer.write(frame)

        if not no_display:
            cv2.imshow("Table Monitor — press Q to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            # ловим Q (строчную и заглавную) и ESC
            if key in (ord("q"), ord("Q"), 27):
                print("[INFO] User quit early.")
                break

        frame_idx += 1
        if frame_idx % 200 == 0:
            pct = 100 * frame_idx / max(total_frames, 1)
            print(f"  … {frame_idx}/{total_frames} frames ({pct:.0f}%)")

    # ── 6. Cleanup ────────────────────────────────────────────────────────────
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Output video saved → {OUTPUT_VIDEO}")

    # ── 7. Analytics & report ─────────────────────────────────────────────────
    df = tracker.get_dataframe()
    avg_wait = tracker.avg_wait_time()

    print("\n" + "═" * 55)
    print("  EVENT LOG")
    print("═" * 55)
    if df.empty:
        print("  No events recorded.")
    else:
        print(df.to_string(index=False))

    print("\n" + "═" * 55)
    print("  SUMMARY")
    print("═" * 55)
    n_approaches = len(df[df["event"] == "APPROACH"]) if not df.empty else 0
    n_empty      = len(df[df["event"] == "EMPTY"])    if not df.empty else 0
    print(f"  Total approach events   : {n_approaches}")
    print(f"  Total empty events      : {n_empty}")
    if avg_wait:
        print(f"  Avg wait time (empty→approach): {avg_wait:.1f} seconds")
    else:
        print("  Avg wait time           : not enough data")
    print("═" * 55)

    # save report
    report_lines = [
        "TABLE MONITORING REPORT",
        "=" * 55,
        f"Video file      : {video_path}",
        f"Processed frames: {frame_idx}",
        f"ROI             : x={roi[0]}, y={roi[1]}, w={roi[2]}, h={roi[3]}",
        "",
        "EVENT LOG:",
        df.to_string(index=False) if not df.empty else "No events.",
        "",
        "SUMMARY:",
        f"  Approach events : {n_approaches}",
        f"  Empty events    : {n_empty}",
        f"  Avg wait time   : {avg_wait:.1f}s" if avg_wait else "  Avg wait time   : n/a",
    ]
    Path(REPORT_FILE).write_text("\n".join(report_lines), encoding="utf-8")
    print(f"[INFO] Report saved → {REPORT_FILE}")

    # save DataFrame as CSV for further analysis
    if not df.empty:
        df.to_csv("events.csv", index=False)
        print("[INFO] Events CSV saved → events.csv")


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Table monitoring prototype with YOLOv8n")
    parser.add_argument("--video",      required=True,      help="Path to input .mp4 file")
    parser.add_argument("--roi",        action="store_true", help="Force ROI re-selection")
    parser.add_argument("--no-display", action="store_true", help="Disable live preview window")
    args = parser.parse_args()

    run(
        video_path=args.video,
        force_roi=args.roi,
        no_display=args.no_display,
    )
