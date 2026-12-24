# Live Privacy Redaction Streamer

A local webcam prototype that detects faces, likely vehicle plates, and large
rectangular document regions, then blurs or mosaics those regions before
display. It writes one JSONL audit record per processed frame with a timestamp,
session ID, frame index, detection categories, and bounding boxes.

## Run

```sh
python3 -m pip install -r requirements.txt
python3 redaction_streamer.py --camera 0 --mask blur
```

Press `q` in the preview window to stop. Use `--mask mosaic` for pixelation or
`--audit /path/to/audit.jsonl` to choose the metadata log path. Audit records
are appended; the default file is `redaction-audit.jsonl` in the current
directory.

## Privacy and limitations

Frames are processed in memory and only the redacted preview is displayed.
This program does not save raw frames, snapshots, or video. Audit records
contain detection metadata only and intentionally omit image data and OCR
content. The audit file itself can reveal when and where regions appeared;
protect and delete it according to your retention policy.

Face detection uses OpenCV's frontal-face cascade. Plate detection combines
OpenCV's plate cascade (when packaged) with a shape heuristic, while document
detection uses large quadrilateral contours. These are best-effort heuristics,
not guaranteed detectors: missed regions remain visible. Do not use this
prototype as the sole privacy control for sensitive or regulated video.
