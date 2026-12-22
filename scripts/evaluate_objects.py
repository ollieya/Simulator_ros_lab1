#!/usr/bin/env python3
"""Replay saved real frames, export observations and explicit development metrics.

Pose/expected class are consumed ONLY after detect() returns. No oracle is passed
to the detector. This small fixture development set is not a held-out track test.
"""
import csv
import json
import math
import pathlib
import time
from collections import Counter

import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication

from robot_panel.object_detection import ObjectDetector, iou
from robot_panel.object_rendering import draw_objects, debug_image
from robot_panel.image_rendering import render_image

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT/'evidence/objects'


def reference_bbox(record, detector):
    """Analytical fixture label from original UV extent, independent of detect()."""
    category = record['category']
    if category == 'BARRIER': return None  # Detector box covers visible stripes.
    centre = np.array(record['centre_world'])
    rotation = np.array(record['rotation_world'])
    dimensions = record['size_m']
    normal = rotation[:, 1]
    side = -1 if np.dot(normal[:2], centre[:2]-np.array([.043, 0])) > 0 else 1
    if category == 'TRAFFIC_LIGHT':
        left, right, bottom, top = -dimensions[0]/2, dimensions[0]/2, -dimensions[2]/2, dimensions[2]/2
    else:
        template = next(t for t in detector.templates if t['category'] == category)
        x, y, w, h = template['texture_box']; tw, th = template['texture_size']
        left, right = (x/tw-.5)*dimensions[0], ((x+w)/tw-.5)*dimensions[0]
        bottom, top = (.5-(y+h)/th)*dimensions[2], (.5-y/th)*dimensions[2]
    pixels = []
    for x in (left, right):
        for z in (bottom, top):
            point = centre+rotation @ np.array([x, side*dimensions[1]/2, z])
            dx, dy, dz = point-np.array([.043, 0, .129])
            transverse = math.hypot(dy, dz)
            theta = math.atan2(transverse, dx)
            radius = 160*math.tan(theta/4)/math.tan(3.183/8)
            pixels.append([160-radius*dy/transverse, 120-radius*dz/transverse])
    pixels = np.array(pixels)
    low, high = pixels.min(axis=0), pixels.max(axis=0)
    return [float(low[0]), float(low[1]), float(high[0]-low[0]), float(high[1]-low[1])]


def main():
    cv2.setNumThreads(1)
    app = QApplication.instance() or QApplication(['objects-evaluation', '-platform', 'offscreen'])
    detector = ObjectDetector()
    records = json.loads((OUT/'capture_manifest.json').read_text())
    extra = json.loads((OUT/'extra_manifest.json').read_text())
    report = dict(dataset='Development fixture, 4 positions/angles x 11 original model variants x 3 frames + empty; extra physical occlusions separately',
        held_out=False, counts={}, frames=[], extra=[], errors=[], processing_ms=[])
    counts = Counter()
    previous_group = None
    for index, record in enumerate(records):
        group = record['file'].rsplit('_', 1)[0]
        if group != previous_group:
            detector.reset()
        previous_group = group
        rgb = cv2.cvtColor(cv2.imread(str(OUT/record['file'])), cv2.COLOR_BGR2RGB)
        frame = detector.detect(rgb, int(record['stamp_ns']), index*.1, index)
        report['processing_ms'].append(frame.result['processing_ms'])
        result = frame.result
        report['frames'].append(dict(file=record['file'], result=result))
        stable = record['file'].endswith(('_1.png', '_2.png')) or record['file'] == 'empty_fixture.png'
        if stable:
            truth = record['category']
            confirmed = [obj for obj in result['objects'] if obj['validity'] != 'ambiguous']
            counts['stable_frames'] += 1
            if truth == 'negative':
                counts['negative_frames'] += 1
                counts['false_confirmed_on_negatives'] += len(confirmed)
                counts['ambiguous_on_negatives'] += len(result['objects'])-len(confirmed)
            else:
                counts[truth+'_opportunities'] += 1
                matches = [obj for obj in confirmed if obj['type'] == truth]
                counts[truth+'_confirmed'] += int(bool(matches))
                counts['wrong_class_confirmed'] += sum(obj['type'] != truth for obj in confirmed)
                expected_state = ('open' if record['model'] == 'traffic_bar_down' else 'closed') if truth == 'BARRIER' else (
                    record['model'].rsplit('_', 1)[1] if truth == 'TRAFFIC_LIGHT' else '')
                counts['correct_states'] += sum(obj['state'] == expected_state for obj in matches)
                for obj in matches:
                    # Compare to the visible front-face centre, not box centre.
                    rotation = np.array(record['rotation_world'])
                    normal = rotation[:, 1]
                    centre = np.array(record['centre_world'])
                    sign = -1 if np.dot(normal[:2], centre[:2]-np.array([.043, 0])) > 0 else 1
                    target = centre+sign*normal*record['size_m'][1]/2
                    true_distance = math.hypot(target[0], target[1])
                    true_angle = math.degrees(math.atan2(target[1], target[0]))
                    row = dict(file=record['file'], type=truth, state=obj['state'],
                        estimated_angle_deg=obj['bearing_deg'], reference_angle_deg=true_angle,
                        angle_error_deg=obj['bearing_deg']-true_angle if obj['bearing_deg'] is not None else None,
                        estimated_distance_m=obj['distance_m'], reference_distance_m=true_distance,
                        distance_error_m=obj['distance_m']-true_distance if obj['distance_m'] is not None else None,
                        uncertainty_m=obj['distance_uncertainty_m'], reference='known fixture visual front-face centre',
                        bbox_iou=None if truth == 'BARRIER' else iou(obj['bbox'], reference_bbox(record, detector)))
                    report['errors'].append(row)
        if record['file'].endswith('_2.png'):
            image = draw_objects(render_image(rgb, (), False), result)
            image.save(str(OUT/(group+'_annotated.png')))
            if group.endswith('_00'):
                debug_image(rgb, frame).save(str(OUT/(group+'_debug.png')))
    for index, record in enumerate(extra):
        if record['file'].endswith('_0.png'): detector.reset()
        rgb = cv2.cvtColor(cv2.imread(str(OUT/record['file'])), cv2.COLOR_BGR2RGB)
        frame = detector.detect(rgb, record['stamp_ns'], index*.1, index)
        report['extra'].append(dict(file=record['file'], expected=record['expected'], result=frame.result))
        if record['file'].endswith('_2.png'):
            draw_objects(render_image(rgb, (), False), frame.result).save(str(OUT/record['file'].replace('.png', '_annotated.png')))
            debug_image(rgb, frame).save(str(OUT/record['file'].replace('.png', '_debug.png')))
    report['counts'] = dict(counts)
    report['performance'] = dict(mean_ms=float(np.mean(report['processing_ms'])),
        p95_ms=float(np.percentile(report['processing_ms'], 95)), maximum_ms=max(report['processing_ms']),
        method='Offline replay on same PC, OpenCV single thread, excludes ROS decode and Qt render')
    for metric in ('angle_error_deg', 'distance_error_m'):
        values = [row[metric] for row in report['errors'] if row[metric] is not None]
        report[metric] = dict(n=len(values), mae=float(np.mean(np.abs(values))), maximum_absolute=float(np.max(np.abs(values))))
    boxes = [row['bbox_iou'] for row in report['errors'] if row['bbox_iou'] is not None]
    report['bbox_iou'] = dict(n=len(boxes), mean=float(np.mean(boxes)), minimum=float(np.min(boxes)),
        provenance='Projected original texture UV extent / light face in known fixture; not independent manual annotation')
    with (OUT/'geometry_errors.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report['errors'][0]))
        writer.writeheader(); writer.writerows(report['errors'])
    (OUT/'evaluation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('counts', 'performance', 'angle_error_deg', 'distance_error_m', 'bbox_iou')}, indent=2))
    print('Extra:', [(r['file'], [(o['type'], o['state'], o['validity']) for o in r['result']['objects']]) for r in report['extra'] if r['file'].endswith('_2.png')])


if __name__ == '__main__': main()
