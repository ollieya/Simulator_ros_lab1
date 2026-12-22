#!/usr/bin/env python3
"""Offline detector diagnostics on saved real frames (not a test verdict)."""
import json
import pathlib
import cv2
from robot_panel.object_detection import ObjectDetector

root = pathlib.Path(__file__).resolve().parents[1]
records = json.loads((root/'evidence/objects/capture_manifest.json').read_text())
detector = ObjectDetector()
print('config error:', detector.error)
for index, record in enumerate(records):
    if not record['file'].endswith('_2.png') and record['category'] != 'negative': continue
    bgr = cv2.imread(str(root/'evidence/objects'/record['file']))
    detector.reset()
    for repeat in range(2):
        frame = detector.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 1000000000+repeat, repeat*.1, repeat)
    print(record['file'], [{k: o[k] for k in ('type', 'state', 'bbox', 'quality', 'validity', 'bearing_deg', 'distance_m')} for o in frame.result['objects']])
    if not frame.result['objects']:
        print('reject', frame.candidates)
