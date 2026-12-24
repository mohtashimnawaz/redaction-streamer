from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import TextIO
from uuid import uuid4

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    category: str
    x: int
    y: int
    width: int
    height: int

    def audit_record(self) -> dict[str, int | str]:
        return asdict(self)


class PrivacyDetectors:
    def __init__(self) -> None:
        cascade_dir = Path(cv2.data.haarcascades)
        self.face_cascade = self._load_cascade(
            cascade_dir / "haarcascade_frontalface_default.xml"
        )
        plate_path = cascade_dir / "haarcascade_russian_plate_number.xml"
        self.plate_cascade = (
            self._load_cascade(plate_path) if plate_path.is_file() else None
        )

    @staticmethod
    def _load_cascade(path: Path) -> cv2.CascadeClassifier:
        cascade = cv2.CascadeClassifier(str(path))
        if cascade.empty():
            raise RuntimeError(f"Unable to load OpenCV cascade: {path}")
        return cascade

    def detect(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections: list[Detection] = []

        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)
        )
        detections.extend(self._from_rects("face", faces))

        if self.plate_cascade is not None:
            plates = self.plate_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=3, minSize=(48, 16)
            )
            detections.extend(self._from_rects("plate", plates))
        detections.extend(self._detect_plate_shapes(gray))
        detections.extend(self._detect_documents(gray))
        return self._deduplicate(detections)

    @staticmethod
    def _from_rects(
        category: str, rects: tuple[tuple[int, int, int, int], ...] | np.ndarray
    ) -> list[Detection]:
        return [
            Detection(category, int(x), int(y), int(width), int(height))
            for x, y, width, height in rects
        ]

    @staticmethod
    def _detect_plate_shapes(gray: np.ndarray) -> list[Detection]:
        height, width = gray.shape
        blackhat = cv2.morphologyEx(
            gray,
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)),
        )
        gradient = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=-1)
        gradient = cv2.convertScaleAbs(gradient)
        _, threshold = cv2.threshold(
            gradient, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        threshold = cv2.morphologyEx(
            threshold,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (21, 5)),
        )
        contours, _ = cv2.findContours(
            threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates: list[Detection] = []
        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            area = box_width * box_height
            aspect = box_width / max(box_height, 1)
            if (
                2.0 <= aspect <= 6.5
                and width * height * 0.0004 <= area <= width * height * 0.08
            ):
                candidates.append(
                    Detection("plate", x, y, box_width, box_height)
                )
        return candidates

    @staticmethod
    def _detect_documents(gray: np.ndarray) -> list[Detection]:
        height, width = gray.shape
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(
            edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        )
        contours, _ = cv2.findContours(
            edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        min_area = width * height * 0.06
        max_area = width * height * 0.92
        candidates: list[Detection] = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if area < min_area:
                break
            if area > max_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            x, y, box_width, box_height = cv2.boundingRect(polygon)
            aspect = box_width / max(box_height, 1)
            if 0.5 <= aspect <= 2.0:
                candidates.append(
                    Detection("document", x, y, box_width, box_height)
                )
        return candidates

    @staticmethod
    def _deduplicate(detections: list[Detection]) -> list[Detection]:
        kept: list[Detection] = []
        for detection in sorted(
            detections,
            key=lambda item: item.width * item.height,
            reverse=True,
        ):
            duplicate = False
            for existing in kept:
                if detection.category != existing.category:
                    continue
                left = max(detection.x, existing.x)
                top = max(detection.y, existing.y)
                right = min(
                    detection.x + detection.width,
                    existing.x + existing.width,
                )
                bottom = min(
                    detection.y + detection.height,
                    existing.y + existing.height,
                )
                intersection = max(0, right - left) * max(0, bottom - top)
                union = (
                    detection.width * detection.height
                    + existing.width * existing.height
                    - intersection
                )
                if union and intersection / union > 0.6:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(detection)
        return kept


def redact_regions(
    frame: np.ndarray,
    detections: list[Detection],
    method: str,
) -> np.ndarray:
    redacted = frame.copy()
    frame_height, frame_width = redacted.shape[:2]
    for detection in detections:
        x1 = max(0, detection.x)
        y1 = max(0, detection.y)
        x2 = min(frame_width, detection.x + detection.width)
        y2 = min(frame_height, detection.y + detection.height)
        if x1 >= x2 or y1 >= y2:
            continue
        roi = redacted[y1:y2, x1:x2]
        if method == "blur":
            redacted[y1:y2, x1:x2] = cv2.GaussianBlur(
                roi, (0, 0), sigmaX=18, sigmaY=18
            )
        else:
            small_width = max(1, roi.shape[1] // 16)
            small_height = max(1, roi.shape[0] // 16)
            small = cv2.resize(
                roi, (small_width, small_height), interpolation=cv2.INTER_AREA
            )
            redacted[y1:y2, x1:x2] = cv2.resize(
                small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST
            )
    return redacted


class AuditLog:
    def __init__(self, path: Path, session_id: str) -> None:
        self._file: TextIO = path.open("a", encoding="utf-8")
        self._session_id = session_id

    def write(self, frame_index: int, detections: list[Detection]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "session_id": self._session_id,
            "frame_index": frame_index,
            "detections": [detection.audit_record() for detection in detections],
        }
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def run(camera_index: int, method: str, audit_path: Path) -> None:
    detectors = PrivacyDetectors()
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open camera {camera_index}")

    try:
        audit = AuditLog(audit_path, str(uuid4()))
    except OSError:
        capture.release()
        raise
    frame_index = 0
    window_name = "Live Privacy Redaction (q to quit)"
    try:
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                raise RuntimeError("Camera stopped returning frames")
            detections = detectors.detect(frame)
            output = redact_regions(frame, detections, method)
            audit.write(frame_index, detections)
            cv2.imshow(window_name, output)
            frame_index += 1
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        audit.close()
        capture.release()
        cv2.destroyAllWindows()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Redact live camera frames without saving image data."
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Camera index (default: 0)"
    )
    parser.add_argument(
        "--mask",
        choices=("blur", "mosaic"),
        default="blur",
        help="ROI redaction style (default: blur)",
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("redaction-audit.jsonl"),
        help="Append metadata-only audit records to this JSONL file",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args.camera, args.mask, args.audit)
    except (OSError, RuntimeError, cv2.error) as error:
        print(f"redaction-streamer: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
