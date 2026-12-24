import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from redaction_streamer import AuditLog, Detection, redact_regions


class RedactionTests(unittest.TestCase):
    def test_mask_changes_only_the_detected_roi(self) -> None:
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        frame[10:30, 10:30] = np.indices((20, 20)).sum(axis=0)[:, :, None] % 2 * 255
        detection = Detection("face", 10, 10, 20, 20)

        for method in ("blur", "mosaic"):
            with self.subTest(method=method):
                result = redact_regions(frame, [detection], method)
                self.assertTrue(np.array_equal(result[:10], frame[:10]))
                self.assertTrue(np.array_equal(result[:, :10], frame[:, :10]))
                self.assertFalse(
                    np.array_equal(
                        result[10:30, 10:30], frame[10:30, 10:30]
                    )
                )
        self.assertTrue(
            np.array_equal(
                frame[10:30, 10:30, 0],
                np.indices((20, 20)).sum(axis=0) % 2 * 255,
            )
        )

    def test_audit_contains_metadata_and_no_frame_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            audit = AuditLog(path, "session-test")
            audit.write(3, [Detection("plate", 4, 8, 24, 10)])
            audit.close()

            record = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(
            set(record),
            {"timestamp", "session_id", "frame_index", "detections"},
        )
        self.assertEqual(record["frame_index"], 3)
        self.assertEqual(record["detections"][0]["category"], "plate")
        self.assertEqual(
            set(record["detections"][0]),
            {"category", "x", "y", "width", "height"},
        )
        self.assertNotIn("frame", record)
        self.assertNotIn("image", record)
        self.assertNotIn("pixels", record)


if __name__ == "__main__":
    unittest.main()
