
"""Build a heatmap for one football player from a fixed wide-camera video.

The script:
1. asks the user to click the four pitch corners;
2. detects players and asks the user to click the target player;
3. tracks the selected YOLO/BoT-SORT track ID;
4. maps the player's image position to a 105 x 68 metre pitch;
5. writes coordinates, annotated video, heatmap and player statistics.

Important: this MVP assumes that the camera is fixed and the entire pitch is
visible. A moving broadcast camera requires per-frame camera calibration and
player re-identification, which are separate problems.
"""

from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch
from ultralytics import YOLO


# You may edit these defaults instead of passing command-line arguments.
VIDEO_PATH = r"your link"
OUTPUT_DIRECTORY = "football_heatmap_output"
MODEL_NAME = "yolo11n.pt"  # Fast model. Try yolo11s.pt for better accuracy.
FIELD_LENGTH = 105.0
FIELD_WIDTH = 68.0
# Change these switches if the heatmap orientation does not match the video.
# For demo-gsr_and_bas.mp4 the horizontal axis needs to be mirrored.
FLIP_FIELD_X = False
FLIP_FIELD_Y = True
CONFIDENCE = 0.15
INFERENCE_IMAGE_SIZE = 1920 # 640 is often too small for panoramic football video.
START_FRAME_SEARCH_SECONDS = 30
DESIRED_START_DETECTIONS = 4
DISPLAY_MAX_WIDTH = 1500
DISPLAY_MAX_HEIGHT = 850

# Automatic player re-identification after BoT-SORT changes the track ID.
# The fallback combines jersey colour, predicted pitch position and box size.
REID_AFTER_MISSING_FRAMES = 3
REID_MAX_GAP_SECONDS = 8.0
REID_MIN_APPEARANCE_SCORE = 0.42
REID_MIN_TOTAL_SCORE = 0.58
REID_MIN_SCORE_MARGIN = 0.05
REID_REFERENCE_UPDATE_ALPHA = 0.02

# Movement-analysis thresholds. Edit these if your methodology uses other zones.
MAX_VALID_SPEED_KMH = 40.0
WALKING_MAX_KMH = 7.0
JOGGING_MAX_KMH = 15.0
RUNNING_MAX_KMH = 20.0
HIGH_SPEED_MAX_KMH = 25.0
SPRINT_MIN_KMH = 25.0
MIN_SPRINT_DURATION_SECONDS = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track one football player and create a pitch heatmap."
    )
    parser.add_argument(
        "--video",
        default=VIDEO_PATH,
        help="Path to the source MP4 video.",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_DIRECTORY,
        help="Directory for CSV, annotated video and heatmap.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help="Ultralytics model name or local weights path.",
    )
    return parser.parse_args()


def display_scale(frame: np.ndarray) -> float:
    height, width = frame.shape[:2]
    return min(
        1.0,
        DISPLAY_MAX_WIDTH / width,
        DISPLAY_MAX_HEIGHT / height,
    )


def resize_for_display(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return frame.copy()
    return cv2.resize(
        frame,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )


def choose_pitch_corners(frame: np.ndarray) -> np.ndarray:
    """Collect pitch corners in TL, TR, BR, BL order in image coordinates."""
    scale = display_scale(frame)
    base = resize_for_display(frame, scale)
    clicks: list[tuple[float, float]] = []
    window = "1/2: Click pitch corners"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x / scale, y / scale))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)

    instructions = [
        "TOP-LEFT",
        "TOP-RIGHT",
        "BOTTOM-RIGHT",
        "BOTTOM-LEFT",
    ]

    while True:
        shown = base.copy()
        for index, (original_x, original_y) in enumerate(clicks):
            x = int(original_x * scale)
            y = int(original_y * scale)
            cv2.circle(shown, (x, y), 7, (0, 0, 255), -1)
            cv2.putText(
                shown,
                str(index + 1),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        next_text = instructions[len(clicks)] if len(clicks) < 4 else "PRESS ENTER"
        cv2.rectangle(shown, (0, 0), (shown.shape[1], 76), (0, 0, 0), -1)
        cv2.putText(
            shown,
            f"Click: {next_text}",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            shown,
            "R = reset, ESC = cancel",
            (18, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(window, shown)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            clicks.clear()
        elif key == 27:
            cv2.destroyWindow(window)
            raise KeyboardInterrupt("Pitch calibration cancelled.")
        elif key in (10, 13) and len(clicks) == 4:
            break

    cv2.destroyWindow(window)
    return np.asarray(clicks, dtype=np.float32)


def compute_homography(image_points: np.ndarray) -> np.ndarray:
    field_points = np.asarray(
        [
            [0.0, 0.0],
            [FIELD_LENGTH, 0.0],
            [FIELD_LENGTH, FIELD_WIDTH],
            [0.0, FIELD_WIDTH],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(image_points, field_points)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Could not calculate a valid pitch homography.")
    return matrix


def find_start_frame(
    capture: cv2.VideoCapture,
    model: YOLO,
    fps: float,
    frame_count: int,
) -> tuple[np.ndarray, int, int]:
    """Find an early frame containing players instead of assuming frame zero."""
    search_end = min(frame_count, max(1, int(fps * START_FRAME_SEARCH_SECONDS)))
    sample_step = max(1, int(fps / 2))  # Check two frames per second.
    best_frame: np.ndarray | None = None
    best_frame_index = 0
    best_detection_count = 0

    print(
        f"Searching the first {START_FRAME_SEARCH_SECONDS} seconds "
        "for a frame containing players..."
    )
    for frame_index in range(0, search_end, sample_step):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            continue

        prediction = model.predict(
            frame,
            classes=[0],
            conf=max(0.12, CONFIDENCE - 0.08),
            imgsz=INFERENCE_IMAGE_SIZE,
            verbose=False,
        )[0]
        detection_count = 0 if prediction.boxes is None else len(prediction.boxes)

        if detection_count > best_detection_count:
            best_frame = frame.copy()
            best_frame_index = frame_index
            best_detection_count = detection_count

        if detection_count >= DESIRED_START_DETECTIONS:
            best_frame = frame.copy()
            best_frame_index = frame_index
            best_detection_count = detection_count
            break

    if best_frame is None or best_detection_count == 0:
        raise RuntimeError(
            "No players were detected in the first 30 seconds. "
            "Try MODEL_NAME='yolo11s.pt', lower CONFIDENCE to 0.15, "
            "or use a clearer 1080p/full-pitch video."
        )

    # Position the capture immediately after the chosen frame for the main loop.
    capture.set(cv2.CAP_PROP_POS_FRAMES, best_frame_index + 1)
    print(
        f"Using frame {best_frame_index} at {best_frame_index / fps:.1f}s "
        f"({best_detection_count} person detections)."
    )
    return best_frame, best_frame_index, best_detection_count


def result_boxes(result: object) -> list[tuple[int, float, float, float, float]]:
    boxes = result.boxes
    if boxes is None or boxes.id is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.detach().cpu().numpy()
    ids = boxes.id.detach().cpu().numpy().astype(int)
    return [
        (int(track_id), float(x1), float(y1), float(x2), float(y2))
        for track_id, (x1, y1, x2, y2) in zip(ids, xyxy)
    ]


def choose_target_player(
    frame: np.ndarray,
    tracked_boxes: list[tuple[int, float, float, float, float]],
) -> int:
    if not tracked_boxes:
        raise RuntimeError(
            "No tracked players were detected in the first frame. "
            "Trim the video so that the target player is visible at the start."
        )

    scale = display_scale(frame)
    shown_base = resize_for_display(frame, scale)
    selected: list[int] = []
    window = "2/2: Click target player"

    for track_id, x1, y1, x2, y2 in tracked_boxes:
        p1 = (int(x1 * scale), int(y1 * scale))
        p2 = (int(x2 * scale), int(y2 * scale))
        cv2.rectangle(shown_base, p1, p2, (0, 255, 255), 2)
        cv2.putText(
            shown_base,
            f"ID {track_id}",
            (p1[0], max(20, p1[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        original_x = x / scale
        original_y = y / scale

        containing = [
            track_id
            for track_id, x1, y1, x2, y2 in tracked_boxes
            if x1 <= original_x <= x2 and y1 <= original_y <= y2
        ]
        if containing:
            selected[:] = [containing[0]]
            return

        nearest = min(
            tracked_boxes,
            key=lambda box: ((box[1] + box[3]) / 2 - original_x) ** 2
            + ((box[2] + box[4]) / 2 - original_y) ** 2,
        )
        selected[:] = [nearest[0]]

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        shown = shown_base.copy()
        cv2.rectangle(shown, (0, 0), (shown.shape[1], 42), (0, 0, 0), -1)
        text = (
            f"Selected ID {selected[0]} - press ENTER"
            if selected
            else "Click the target player"
        )
        cv2.putText(
            shown,
            text,
            (18, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window, shown)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow(window)
            raise KeyboardInterrupt("Player selection cancelled.")
        if key in (10, 13) and selected:
            break

    cv2.destroyWindow(window)
    return selected[0]

def image_to_field(
    image_x: float,
    image_y: float,
    homography: np.ndarray,
) -> tuple[float, float]:
    source = np.asarray([[[image_x, image_y]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(source, homography)[0, 0]

    field_x = float(transformed[0])
    field_y = float(transformed[1])

    if FLIP_FIELD_X:
        field_x = FIELD_LENGTH - field_x

    if FLIP_FIELD_Y:
        field_y = FIELD_WIDTH - field_y

    return field_x, field_y

def target_location(
    tracked_boxes: list[tuple[int, float, float, float, float]],
    target_id: int,
) -> tuple[float, float, tuple[int, int, int, int]] | None:
    for track_id, x1, y1, x2, y2 in tracked_boxes:
        if track_id == target_id:
            # Bottom-centre is a practical approximation of the foot position.
            return (x1 + x2) / 2, y2, (int(x1), int(y1), int(x2), int(y2))
    return None


def torso_histogram(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray | None:
    """Return a colour signature from the central jersey area of a player box."""
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)

    # Ignore the head, legs and box edges, which usually contain grass/background.
    left = max(0, min(frame_width, int(x1 + box_width * 0.20)))
    right = max(0, min(frame_width, int(x1 + box_width * 0.80)))
    top = max(0, min(frame_height, int(y1 + box_height * 0.12)))
    bottom = max(0, min(frame_height, int(y1 + box_height * 0.60)))
    if right - left < 4 or bottom - top < 4:
        return None

    crop = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    colour_mask = cv2.inRange(hsv, (0, 30, 25), (179, 255, 255))
    if cv2.countNonZero(colour_mask) < max(4, colour_mask.size // 10):
        colour_mask = None

    histogram = cv2.calcHist(
        [hsv],
        [0, 1],
        colour_mask,
        [24, 16],
        [0, 180, 0, 256],
    )
    if histogram is None or float(histogram.sum()) <= 0:
        return None
    cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)
    return histogram


def histogram_similarity(reference: np.ndarray, candidate: np.ndarray) -> float:
    distance = cv2.compareHist(reference, candidate, cv2.HISTCMP_BHATTACHARYYA)
    return float(np.clip(1.0 - distance, 0.0, 1.0))


class PlayerReidentifier:
    """Recover the selected player when the tracker assigns a new ID."""

    def __init__(
        self,
        target_id: int,
        frame: np.ndarray,
        tracked_boxes: list[tuple[int, float, float, float, float]],
        frame_index: int,
        homography: np.ndarray,
        fps: float,
    ) -> None:
        self.current_id = target_id
        self.homography = homography
        self.fps = fps
        self.reference_histogram: np.ndarray | None = None
        self.last_field_position: np.ndarray | None = None
        self.velocity = np.zeros(2, dtype=np.float64)
        self.last_box_area: float | None = None
        self.last_seen_frame = frame_index
        self.frames_since_switch = 1000
        self.switch_count = 0

        location = target_location(tracked_boxes, target_id)
        if location is None:
            raise RuntimeError("The selected player disappeared before re-identification started.")
        self._observe(frame, location, frame_index, update_appearance=True)

    @staticmethod
    def _box_area(bbox: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = bbox
        return float(max(1, x2 - x1) * max(1, y2 - y1))

    def _observe(
        self,
        frame: np.ndarray,
        location: tuple[float, float, tuple[int, int, int, int]],
        frame_index: int,
        update_appearance: bool,
    ) -> None:
        image_x, image_y, bbox = location
        field_position = np.asarray(
            image_to_field(image_x, image_y, self.homography),
            dtype=np.float64,
        )

        elapsed_frames = frame_index - self.last_seen_frame
        if self.last_field_position is not None and 0 < elapsed_frames <= self.fps * 1.5:
            instant_velocity = (field_position - self.last_field_position) / elapsed_frames
            speed_metres_per_second = float(np.linalg.norm(instant_velocity) * self.fps)
            if speed_metres_per_second <= 13.0:
                self.velocity = 0.75 * self.velocity + 0.25 * instant_velocity

        histogram = torso_histogram(frame, bbox)
        if histogram is not None:
            if self.reference_histogram is None:
                self.reference_histogram = histogram
            elif update_appearance and self.frames_since_switch >= 15:
                alpha = REID_REFERENCE_UPDATE_ALPHA
                self.reference_histogram = (
                    (1.0 - alpha) * self.reference_histogram + alpha * histogram
                )
                cv2.normalize(
                    self.reference_histogram,
                    self.reference_histogram,
                    alpha=1.0,
                    norm_type=cv2.NORM_L1,
                )

        area = self._box_area(bbox)
        if self.last_box_area is None:
            self.last_box_area = area
        else:
            self.last_box_area = 0.90 * self.last_box_area + 0.10 * area

        self.last_field_position = field_position
        self.last_seen_frame = frame_index
        self.frames_since_switch += 1

    def resolve(
        self,
        frame: np.ndarray,
        tracked_boxes: list[tuple[int, float, float, float, float]],
        frame_index: int,
    ) -> tuple[int, tuple[float, float, tuple[int, int, int, int]] | None]:
        direct_location = target_location(tracked_boxes, self.current_id)
        if direct_location is not None:
            self._observe(frame, direct_location, frame_index, update_appearance=True)
            return self.current_id, direct_location

        missing_frames = frame_index - self.last_seen_frame
        if missing_frames < REID_AFTER_MISSING_FRAMES:
            return self.current_id, None

        gap_seconds = missing_frames / self.fps
        if (
            gap_seconds > REID_MAX_GAP_SECONDS
            or self.reference_histogram is None
            or self.last_field_position is None
            or self.last_box_area is None
        ):
            return self.current_id, None

        prediction_frames = min(missing_frames, max(1, int(self.fps * 2.0)))
        predicted_position = self.last_field_position + self.velocity * prediction_frames
        maximum_distance = min(35.0, 4.0 + 10.0 * gap_seconds)
        candidates: list[
            tuple[
                float,
                int,
                tuple[float, float, tuple[int, int, int, int]],
                float,
                float,
            ]
        ] = []

        for track_id, x1, y1, x2, y2 in tracked_boxes:
            bbox = (int(x1), int(y1), int(x2), int(y2))
            histogram = torso_histogram(frame, bbox)
            if histogram is None:
                continue

            appearance_score = histogram_similarity(self.reference_histogram, histogram)
            if appearance_score < REID_MIN_APPEARANCE_SCORE:
                continue

            image_x = (x1 + x2) / 2
            image_y = y2
            field_position = np.asarray(
                image_to_field(image_x, image_y, self.homography),
                dtype=np.float64,
            )
            if not (
                -5 <= field_position[0] <= FIELD_LENGTH + 5
                and -5 <= field_position[1] <= FIELD_WIDTH + 5
            ):
                continue

            distance = float(np.linalg.norm(field_position - predicted_position))
            if distance > maximum_distance:
                continue
            position_scale = max(2.0, maximum_distance * 0.55)
            position_score = float(np.exp(-0.5 * (distance / position_scale) ** 2))

            area = self._box_area(bbox)
            size_score = float(
                np.exp(-abs(np.log(max(area, 1.0) / max(self.last_box_area, 1.0))))
            )
            total_score = (
                0.50 * appearance_score
                + 0.40 * position_score
                + 0.10 * size_score
            )
            location = (image_x, image_y, bbox)
            candidates.append(
                (total_score, track_id, location, appearance_score, distance)
            )

        if not candidates:
            return self.current_id, None

        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_id, best_location, appearance_score, distance = candidates[0]
        second_score = candidates[1][0] if len(candidates) > 1 else 0.0
        if (
            best_score < REID_MIN_TOTAL_SCORE
            or best_score - second_score < REID_MIN_SCORE_MARGIN
        ):
            return self.current_id, None

        previous_id = self.current_id
        self.current_id = best_id
        self.switch_count += 1
        self.frames_since_switch = 0
        self._observe(frame, best_location, frame_index, update_appearance=False)
        print(
            f"Re-identified player at {frame_index / self.fps:.1f}s: "
            f"ID {previous_id} -> {best_id} "
            f"(score={best_score:.2f}, colour={appearance_score:.2f}, "
            f"distance={distance:.1f}m)"
        )
        return self.current_id, best_location


def annotate_frame(
    frame: np.ndarray,
    tracked_boxes: list[tuple[int, float, float, float, float]],
    target_id: int,
    field_position: tuple[float, float] | None,
) -> np.ndarray:
    output = frame.copy()
    for track_id, x1, y1, x2, y2 in tracked_boxes:
        is_target = track_id == target_id
        color = (0, 0, 255) if is_target else (0, 180, 255)
        thickness = 3 if is_target else 1
        cv2.rectangle(
            output,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color,
            thickness,
        )
        cv2.putText(
            output,
            f"ID {track_id}",
            (int(x1), max(20, int(y1) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    if field_position is not None:
        cv2.putText(
            output,
            f"Target {target_id}: x={field_position[0]:.1f}m y={field_position[1]:.1f}m",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return output


def load_tracking_data(csv_path: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)
    if data.empty:
        raise RuntimeError("The target player was not tracked in any frame.")

    data = data[
        data["field_x"].between(0, FIELD_LENGTH)
        & data["field_y"].between(0, FIELD_WIDTH)
    ].copy()
    if data.empty:
        raise RuntimeError(
            "All transformed points are outside the pitch. Repeat pitch calibration."
        )

    data = data.sort_values("frame").drop_duplicates("frame", keep="last")
    # A small rolling median reduces bounding-box jitter without erasing movement.
    data["x_smooth"] = data["field_x"].rolling(7, center=True, min_periods=1).median()
    data["y_smooth"] = data["field_y"].rolling(7, center=True, min_periods=1).median()
    return data


def build_heatmap(csv_path: Path, output_path: Path, target_id: int, fps: float) -> None:
    data = load_tracking_data(csv_path)

    frame_gap = data["frame"].diff()
    segment_distance = np.hypot(
        data["x_smooth"].diff(),
        data["y_smooth"].diff(),
    )
    # Do not join trajectories across long periods where the player was not visible.
    valid_segment = frame_gap.between(1, max(2, int(fps * 0.25)))
    distance_metres = float(segment_distance[valid_segment].sum())
    visible_seconds = len(data) / fps

    pitch = Pitch(
        pitch_type="custom",
        pitch_length=FIELD_LENGTH,
        pitch_width=FIELD_WIDTH,
        pitch_color="#163d26",
        line_color="white",
        linewidth=1.5,
    )
    figure, axis = pitch.draw(figsize=(13, 8))
    statistic = pitch.bin_statistic(
        data["x_smooth"],
        data["y_smooth"],
        statistic="count",
        bins=(30, 20),
        normalize=True,
    )
    mesh = pitch.heatmap(
        statistic,
        ax=axis,
        cmap="hot",
        alpha=0.78,
        edgecolors="none",
    )
    colorbar = figure.colorbar(mesh, ax=axis, shrink=0.72, pad=0.02)
    colorbar.set_label("Share of visible tracking samples")
    axis.set_title(
        f"Player heatmap - Track ID {target_id}\n"
        f"Visible: {visible_seconds / 60:.1f} min | Approx. tracked distance: {distance_metres:.0f} m",
        color="white",
        fontsize=15,
        pad=12,
    )
    figure.savefig(output_path, dpi=220, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def count_sprints(segments: pd.DataFrame, fps: float) -> int:
    if segments.empty:
        return 0

    sprinting = segments["speed_kmh"] >= SPRINT_MIN_KMH
    maximum_continuation_gap = max(2, int(fps * 0.25))
    starts_sprint = sprinting & (
        ~sprinting.shift(fill_value=False)
        | (segments["frame_gap"] > maximum_continuation_gap)
    )
    sprint_group = starts_sprint.cumsum()
    durations = segments.loc[sprinting].groupby(sprint_group[sprinting])["duration_seconds"].sum()
    return int((durations >= MIN_SPRINT_DURATION_SECONDS).sum())


def build_statistics(
    coordinates_path: Path,
    statistics_csv_path: Path,
    statistics_txt_path: Path,
    fps: float,
    processed_frame_count: int,
    video_name: str,
    initial_target_id: int,
    id_switches: int,
) -> dict[str, float | int | str]:
    data = load_tracking_data(coordinates_path)
    frame_gap = data["frame"].diff()
    duration_seconds = frame_gap / fps
    segment_distance = np.hypot(
        data["x_smooth"].diff(),
        data["y_smooth"].diff(),
    )
    raw_speed_kmh = segment_distance / duration_seconds * 3.6

    maximum_segment_gap = max(2, int(fps * 0.25))
    valid_segment = (
        frame_gap.between(1, maximum_segment_gap)
        & raw_speed_kmh.between(0, MAX_VALID_SPEED_KMH)
    )
    segments = pd.DataFrame(
        {
            "frame": data["frame"],
            "frame_gap": frame_gap,
            "duration_seconds": duration_seconds,
            "distance_metres": segment_distance,
            "speed_kmh": raw_speed_kmh,
        }
    ).loc[valid_segment].copy()

    if not segments.empty:
        # A short median suppresses single-frame speed spikes that survive filtering.
        segments["speed_kmh"] = (
            segments["speed_kmh"]
            .rolling(5, center=True, min_periods=1)
            .median()
        )

    visible_seconds = len(data) / fps
    total_distance_metres = float(segments["distance_metres"].sum())
    average_speed_kmh = (
        total_distance_metres / visible_seconds * 3.6
        if visible_seconds > 0
        else 0.0
    )
    maximum_speed_kmh = (
        float(segments["speed_kmh"].max())
        if not segments.empty
        else 0.0
    )

    def distance_for_speed(minimum: float, maximum: float | None) -> float:
        if segments.empty:
            return 0.0
        mask = segments["speed_kmh"] >= minimum
        if maximum is not None:
            mask &= segments["speed_kmh"] < maximum
        return float(segments.loc[mask, "distance_metres"].sum()) / 1000.0

    sample_count = len(data)
    left_third_percent = float((data["x_smooth"] < FIELD_LENGTH / 3).mean() * 100)
    middle_third_percent = float(
        data["x_smooth"].between(FIELD_LENGTH / 3, FIELD_LENGTH * 2 / 3).mean()
        * 100
    )
    right_third_percent = max(0.0, 100.0 - left_third_percent - middle_third_percent)

    upper_flank_percent = float((data["y_smooth"] < FIELD_WIDTH / 3).mean() * 100)
    central_channel_percent = float(
        data["y_smooth"].between(FIELD_WIDTH / 3, FIELD_WIDTH * 2 / 3).mean()
        * 100
    )
    lower_flank_percent = max(0.0, 100.0 - upper_flank_percent - central_channel_percent)

    third_names = ["left third", "middle third", "right third"]
    channel_names = ["upper flank", "central channel", "lower flank"]
    dominant_third = third_names[
        int(np.argmax([left_third_percent, middle_third_percent, right_third_percent]))
    ]
    dominant_channel = channel_names[
        int(np.argmax([upper_flank_percent, central_channel_percent, lower_flank_percent]))
    ]

    statistics: dict[str, float | int | str] = {
        "video": video_name,
        "initial_track_id": initial_target_id,
        "track_ids_used": int(data["track_id"].nunique()),
        "automatic_id_switches": id_switches,
        "tracked_samples": sample_count,
        "visible_minutes": visible_seconds / 60.0,
        "tracking_coverage_percent": min(
            100.0,
            sample_count / max(1, processed_frame_count) * 100.0,
        ),
        "distance_km": total_distance_metres / 1000.0,
        "average_speed_kmh": average_speed_kmh,
        "maximum_speed_kmh": maximum_speed_kmh,
        "walking_distance_km": distance_for_speed(0.0, WALKING_MAX_KMH),
        "jogging_distance_km": distance_for_speed(WALKING_MAX_KMH, JOGGING_MAX_KMH),
        "running_distance_km": distance_for_speed(JOGGING_MAX_KMH, RUNNING_MAX_KMH),
        "high_speed_distance_km": distance_for_speed(RUNNING_MAX_KMH, HIGH_SPEED_MAX_KMH),
        "sprint_distance_km": distance_for_speed(SPRINT_MIN_KMH, None),
        "sprint_count": count_sprints(segments, fps),
        "average_field_x_m": float(data["x_smooth"].mean()),
        "average_field_y_m": float(data["y_smooth"].mean()),
        "left_third_percent": left_third_percent,
        "middle_third_percent": middle_third_percent,
        "right_third_percent": right_third_percent,
        "upper_flank_percent": upper_flank_percent,
        "central_channel_percent": central_channel_percent,
        "lower_flank_percent": lower_flank_percent,
        "dominant_pitch_zone": f"{dominant_third}, {dominant_channel}",
    }

    units = {
        "visible_minutes": "min",
        "tracking_coverage_percent": "%",
        "distance_km": "km",
        "average_speed_kmh": "km/h",
        "maximum_speed_kmh": "km/h",
        "walking_distance_km": "km",
        "jogging_distance_km": "km",
        "running_distance_km": "km",
        "high_speed_distance_km": "km",
        "sprint_distance_km": "km",
        "average_field_x_m": "m",
        "average_field_y_m": "m",
        "left_third_percent": "%",
        "middle_third_percent": "%",
        "right_third_percent": "%",
        "upper_flank_percent": "%",
        "central_channel_percent": "%",
        "lower_flank_percent": "%",
    }
    rows = []
    for metric, value in statistics.items():
        if isinstance(value, float):
            value = round(value, 3)
        rows.append({"metric": metric, "value": value, "unit": units.get(metric, "")})
    pd.DataFrame(rows).to_csv(statistics_csv_path, index=False, encoding="utf-8-sig")

    report = "\n".join(
        [
            "ОБЩАЯ СТАТИСТИКА ИГРОКА",
            f"Видео: {video_name}",
            f"Начальный Track ID: {initial_target_id}",
            "",
            f"Отслежено: {statistics['visible_minutes']:.2f} мин",
            f"Покрытие видео: {statistics['tracking_coverage_percent']:.1f}%",
            f"Дистанция: {statistics['distance_km']:.3f} км",
            f"Средняя скорость: {statistics['average_speed_kmh']:.2f} км/ч",
            f"Максимальная скорость: {statistics['maximum_speed_kmh']:.2f} км/ч",
            f"Спринты: {statistics['sprint_count']}",
            f"Дистанция в спринте: {statistics['sprint_distance_km']:.3f} км",
            "",
            "ДИСТАНЦИЯ ПО ИНТЕНСИВНОСТИ",
            f"0-{WALKING_MAX_KMH:g} км/ч: {statistics['walking_distance_km']:.3f} км",
            f"{WALKING_MAX_KMH:g}-{JOGGING_MAX_KMH:g} км/ч: {statistics['jogging_distance_km']:.3f} км",
            f"{JOGGING_MAX_KMH:g}-{RUNNING_MAX_KMH:g} км/ч: {statistics['running_distance_km']:.3f} км",
            f"{RUNNING_MAX_KMH:g}-{HIGH_SPEED_MAX_KMH:g} км/ч: {statistics['high_speed_distance_km']:.3f} км",
            f"от {SPRINT_MIN_KMH:g} км/ч: {statistics['sprint_distance_km']:.3f} км",
            "",
            "ПОЗИЦИЯ НА ПОЛЕ",
            f"Средняя точка: x={statistics['average_field_x_m']:.1f} м, y={statistics['average_field_y_m']:.1f} м",
            f"Основная физическая зона: {statistics['dominant_pitch_zone']}",
            f"Левая/средняя/правая треть: {left_third_percent:.1f}% / {middle_third_percent:.1f}% / {right_third_percent:.1f}%",
            f"Верхний фланг/центр/нижний фланг: {upper_flank_percent:.1f}% / {central_channel_percent:.1f}% / {lower_flank_percent:.1f}%",
            "",
            f"Автоматических смен ID: {id_switches}",
            f"Всего использовано Track ID: {statistics['track_ids_used']}",
            "",
            "Примечание: дистанция и скорость приблизительные и зависят от калибровки поля.",
        ]
    )
    statistics_txt_path.write_text(report, encoding="utf-8")
    return statistics


def run(video_path: Path, output_directory: Path, model_name: str) -> None:
    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}\n"
            "Edit VIDEO_PATH at the top of the script or pass --video."
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    csv_path = output_directory / "player_coordinates.csv"
    annotated_path = output_directory / "tracked_player.mp4"
    heatmap_path = output_directory / "player_heatmap.png"
    statistics_csv_path = output_directory / "player_statistics.csv"
    statistics_txt_path = output_directory / "player_statistics.txt"

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("Invalid video metadata.")

    print(f"Loading {model_name}. The first run may download model weights...")
    model = YOLO(model_name)
    first_frame, start_frame_index, _detection_count = find_start_frame(
        capture,
        model,
        fps,
        frame_count,
    )

    print("\nCalibration: click all four visible pitch corners in the requested order.")
    image_corners = choose_pitch_corners(first_frame)
    homography = compute_homography(image_corners)

    first_result = model.track(
        first_frame,
        persist=True,
        classes=[0],
        tracker="botsort.yaml",
        conf=CONFIDENCE,
        imgsz=INFERENCE_IMAGE_SIZE,
        verbose=False,
    )[0]
    first_boxes = result_boxes(first_result)
    target_id = choose_target_player(first_frame, first_boxes)
    print(f"Selected target track ID: {target_id}")
    reidentifier = PlayerReidentifier(
        target_id,
        first_frame,
        first_boxes,
        start_frame_index,
        homography,
        fps,
    )

    writer = cv2.VideoWriter(
        str(annotated_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create the annotated MP4 file.")

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "frame",
                "timestamp_seconds",
                "track_id",
                "image_x",
                "image_y",
                "field_x",
                "field_y",
            ]
        )

        def save_frame(
            frame: np.ndarray,
            boxes: list[tuple[int, float, float, float, float]],
            frame_index: int,
        ) -> None:
            current_target_id, location = reidentifier.resolve(
                frame,
                boxes,
                frame_index,
            )
            field_position: tuple[float, float] | None = None
            if location is not None:
                image_x, image_y, _bbox = location
                field_x, field_y = image_to_field(image_x, image_y, homography)
                field_position = (field_x, field_y)
                if -5 <= field_x <= FIELD_LENGTH + 5 and -5 <= field_y <= FIELD_WIDTH + 5:
                    csv_writer.writerow(
                        [
                            frame_index,
                            frame_index / fps,
                            current_target_id,
                            image_x,
                            image_y,
                            field_x,
                            field_y,
                        ]
                    )
            writer.write(
                annotate_frame(
                    frame,
                    boxes,
                    current_target_id,
                    field_position,
                )
            )

        save_frame(first_frame, first_boxes, start_frame_index)

        frame_index = start_frame_index + 1
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            result = model.track(
                frame,
                persist=True,
                classes=[0],
                tracker="botsort.yaml",
                conf=CONFIDENCE,
                imgsz=INFERENCE_IMAGE_SIZE,
                verbose=False,
            )[0]
            save_frame(frame, result_boxes(result), frame_index)

            if frame_index % 100 == 0:
                percent = 100 * frame_index / max(frame_count, 1)
                print(f"Processed {frame_index}/{frame_count} frames ({percent:.1f}%)")
            frame_index += 1

    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    build_heatmap(csv_path, heatmap_path, target_id, fps)
    statistics = build_statistics(
        csv_path,
        statistics_csv_path,
        statistics_txt_path,
        fps,
        max(1, frame_count - start_frame_index),
        video_path.name,
        target_id,
        reidentifier.switch_count,
    )
    print("\nDone.")
    print(f"Coordinates: {csv_path.resolve()}")
    print(f"Annotated video: {annotated_path.resolve()}")
    print(f"Heatmap: {heatmap_path.resolve()}")
    print(f"Statistics CSV: {statistics_csv_path.resolve()}")
    print(f"Statistics report: {statistics_txt_path.resolve()}")
    print(
        f"Summary: {statistics['distance_km']:.2f} km, "
        f"max {statistics['maximum_speed_kmh']:.1f} km/h, "
        f"sprints {statistics['sprint_count']}"
    )
    print(f"Automatic ID switches: {reidentifier.switch_count}")


def main() -> int:
    args = parse_args()
    try:
        run(Path(args.video).expanduser(), Path(args.output).expanduser(), args.model)
    except KeyboardInterrupt as error:
        print(f"\nCancelled: {error}")
        return 130
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
