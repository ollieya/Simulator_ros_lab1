"""Colour/shape lane observations in ONE image coordinate system. No ROS or driving."""
import copy
from dataclasses import dataclass
import json
import math
import time
import pathlib

import cv2
import numpy as np

from .image_processing import validate_rgb

DEFAULT_CONFIG = pathlib.Path(__file__).resolve().parents[2]/"config/lane_detection.json"
LANE_STALE_SECONDS = 1.5


def _number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Число вне допустимого диапазона {}…{}".format(low, high))
    return value


def _integer(value, low, high):
    if type(value) is not int:
        raise ValueError("Требуется целое число")
    return _number(value, low, high)


class LaneConfig:
    def __init__(self, data):
        data = copy.deepcopy(data)
        if type(data["version"]) is not int or data["version"] != 1 or not isinstance(data["configuration_id"], str):
            raise ValueError("Неверная версия настроек детектора")
        for color in ("yellow", "white"):
            low, high = data["hsv"][color]["lower"], data["hsv"][color]["upper"]
            if len(low) != 3 or len(high) != 3:
                raise ValueError("HSV должен содержать три компоненты")
            for a, b, maximum in zip(low, high, (179, 255, 255)):
                _integer(a, 0, maximum)
                _integer(b, a, maximum)
        morphology = data["morphology"]
        kernel = _integer(morphology["kernel"], 1, 15)
        if kernel % 2 != 1:
            raise ValueError("Ядро морфологии должно быть нечётным")
        for key in ("open_iterations", "close_iterations"):
            _integer(morphology[key], 0, 3)
        candidates = data["candidates"]
        _integer(candidates["minimum_area_at_640x480"], 1, 100000)
        _integer(candidates["minimum_rows"], 4, 200)
        _integer(candidates["maximum_components"], 1, 64)
        for name, low, high in (("minimum_height_ratio", .02, 1), ("maximum_thickness_ratio", .005, .5),
                ("maximum_fit_rms_ratio", .001, .1), ("minimum_inlier_ratio", .5, 1),
                ("minimum_quality", .1, 1), ("ambiguity_margin", 0, .5)):
            _number(candidates[name], low, high)
        for camera in ("front", "line"):
            for source in ("original", "bev"):
                profile = data["profiles"][camera][source]
                polygon = np.asarray(profile["roi"], float)
                if (polygon.shape != (4, 2) or not np.isfinite(polygon).all() or
                        np.any(polygon < 0) or np.any(polygon > 1) or
                        not cv2.isContourConvex(polygon.astype(np.float32)) or
                        cv2.contourArea(polygon.astype(np.float32)) < .01):
                    raise ValueError("Неверный четырёхугольник ROI")
                _number(profile["reference_x_ratio"], 0, 1)
                _number(profile["reference_y_ratio"], float(polygon[:, 1].min()), float(polygon[:, 1].max()))
                samples = profile["sample_y_ratios"]
                if not isinstance(samples, list) or not 2 <= len(samples) <= 10:
                    raise ValueError("Неверные сечения полосы")
                for y in samples:
                    _number(y, float(polygon[:, 1].min()), float(polygon[:, 1].max()))
                widths = profile["width_ratio"]
                if len(widths) != 2:
                    raise ValueError("Неверные пределы ширины")
                _number(widths[0], .01, .95)
                _number(widths[1], widths[0]+.01, 1)
                _number(profile["maximum_heading_difference_deg"], 1, 180)
        self.data = data
        self.identifier = data["configuration_id"]

    @classmethod
    def load(cls, path=DEFAULT_CONFIG):
        with open(str(path), encoding="utf-8") as stream:
            return cls(json.load(stream))


def empty_boundary(color, state="missing", reason="Линия не обнаружена"):
    return {"color": color, "state": state, "reason": reason, "points": [], "fit_points": [],
            "position_x": None, "offset_px": None, "direction_deg": None, "quality": 0.,
            "fit_rms_px": None, "inlier_ratio": 0., "coverage": 0., "row_range": None,
            "coefficients": None, "pixel_count": 0}


def empty_result(state="off", reason="Детектор выключен", camera="line", source="bev"):
    boundary_state = "missing" if state == "missing" else "unavailable"
    return {"state": state, "reason": reason, "camera": camera, "source": source,
            "left": empty_boundary("yellow", boundary_state, reason),
            "right": empty_boundary("white", boundary_state, reason), "center": None,
            "center_points": [], "width_px": None, "offset_px": None, "direction_deg": None,
            "quality": 0., "sections": [], "reference": None, "image_size": None,
            "coordinate_system": camera+"/"+source+"/pixels", "metric_values": None}


@dataclass
class LaneFrame:
    result: dict
    roi_mask: np.ndarray
    yellow_mask: np.ndarray
    white_mask: np.ndarray


def color_masks(rgb, config, roi):
    validate_rgb(rgb)
    if roi.shape != rgb.shape[:2] or roi.dtype != np.bool_:
        raise ValueError("Неверная маска ROI")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    morphology = config.data["morphology"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morphology["kernel"],)*2)
    masks = {}
    for color in ("yellow", "white"):
        bounds = config.data["hsv"][color]
        mask = cv2.inRange(hsv, tuple(bounds["lower"]), tuple(bounds["upper"]))
        mask[~roi] = 0
        for operation, name in ((cv2.MORPH_OPEN, "open_iterations"), (cv2.MORPH_CLOSE, "close_iterations")):
            if morphology[name]:
                mask = cv2.morphologyEx(mask, operation, kernel, iterations=morphology[name])
                mask[~roi] = 0  # Morphology must never repopulate invalid BEV pixels.
        masks[color] = mask
    return masks


def evaluate_boundary(boundary, rows, height):
    t = (np.asarray(rows, dtype=float)-(height-1)/2)/(height-1)
    return np.polyval(boundary["coefficients"], t)


class LaneDetector:
    def __init__(self, config=None, path=DEFAULT_CONFIG):
        self.error = None
        try:
            self.config = config if config is not None else LaneConfig.load(path)
        except Exception as error:
            self.config = None
            self.error = "Ошибка настроек детектора: {}".format(error)

    def _boundary(self, mask, roi, color, reference_x, reference_y, timing=None):
        height, width = mask.shape
        parameters = self.config.data["candidates"]
        minimum_area = max(4, parameters["minimum_area_at_640x480"]*width*height/(640*480))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        indices = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= minimum_area]
        if len(indices) > parameters["maximum_components"]:
            return empty_boundary(color, "unreliable", "Слишком много цветовых кандидатов")
        candidates = []
        for index in indices:
            left, top, box_width, box_height, area = map(int, stats[index])
            if box_height < parameters["minimum_height_ratio"]*height or not top <= reference_y <= top+box_height-1:
                continue
            component = labels[top:top+box_height, left:left+box_width] == index
            occupied_rows = np.flatnonzero(component.any(axis=1))
            selected_rows = occupied_rows[np.linspace(0, len(occupied_rows)-1, min(128, len(occupied_rows))).astype(int)]
            # Fit at most 128 measured scanlines, plus the reference scanline.
            # Coverage still uses the full component, not the number of samples.
            selected_rows = np.unique(np.append(selected_rows, reference_y-top))
            # Exact medians of the same measured rows, in one bounded array
            # operation. Avoid hundreds of small Python/NumPy calls per frame.
            rows = component[selected_rows]
            thicknesses = rows.sum(axis=1)
            occupied = thicknesses > 0
            selected_rows, rows, thicknesses = selected_rows[occupied], rows[occupied], thicknesses[occupied]
            cumulative = rows.cumsum(axis=1, dtype=np.int32)
            lower = (thicknesses+1)//2
            upper = (thicknesses+2)//2
            medians = (np.argmax(cumulative >= lower[:, None], axis=1)+
                       np.argmax(cumulative >= upper[:, None], axis=1))/2.
            points = np.column_stack((left+medians, top+selected_rows))
            if (len(points) < parameters["minimum_rows"] or
                    np.median(thicknesses) > parameters["maximum_thickness_ratio"]*width):
                continue
            points = np.asarray(points, float)
            t = (points[:, 1]-(height-1)/2)/(height-1)
            keep = np.ones(len(points), bool)
            fit_started = time.monotonic()
            for _ in range(3):
                if keep.sum() < parameters["minimum_rows"]:
                    break
                coefficients = np.polyfit(t[keep], points[keep, 0], 2)
                residual = points[:, 0]-np.polyval(coefficients, t)
                centre = float(np.median(residual[keep]))
                mad = float(np.median(np.abs(residual[keep]-centre)))
                keep = np.abs(residual-centre) <= max(1.5, 3*1.4826*mad)
            if keep.sum() < parameters["minimum_rows"]:
                if timing is not None:
                    timing["fit_s"] += time.monotonic()-fit_started
                continue
            points, t = points[keep], t[keep]
            if not points[:, 1].min() <= reference_y <= points[:, 1].max():
                if timing is not None:
                    timing["fit_s"] += time.monotonic()-fit_started
                continue
            coefficients = np.polyfit(t, points[:, 0], 2)
            residual = points[:, 0]-np.polyval(coefficients, t)
            rms = float(np.sqrt(np.mean(residual**2)))
            if timing is not None:
                timing["fit_s"] += time.monotonic()-fit_started
            inliers = float(keep.mean())
            roi_rows = max(1, np.count_nonzero(roi.any(axis=1)))
            coverage = len(occupied_rows)*inliers/roi_rows
            maximum_rms = parameters["maximum_fit_rms_ratio"]*width
            quality = float(min(1, coverage/.65)*inliers*max(0, 1-rms/maximum_rms))
            row_values = np.linspace(points[:, 1].min(), points[:, 1].max(), min(32, len(points)))
            fit_x = np.polyval(coefficients, (row_values-(height-1)/2)/(height-1))
            tref = (reference_y-(height-1)/2)/(height-1)
            position = float(np.polyval(coefficients, tref))
            direction = math.degrees(math.atan(-(2*coefficients[0]*tref+coefficients[1])/(height-1)))
            reliable = (inliers >= parameters["minimum_inlier_ratio"] and rms <= maximum_rms and
                        quality >= parameters["minimum_quality"] and 0 <= position < width)
            if reliable and not roi[reference_y, min(width-1, max(0, round(position)))]:
                reliable = False
            selection = np.linspace(0, len(points)-1, min(128, len(points))).astype(int)
            candidate = {"color": color, "state": "detected" if reliable else "unreliable",
                "reason": "Линия обнаружена" if reliable else "Недостаточное качество формы / покрытия",
                "points": points[selection].tolist(), "fit_points": np.column_stack((fit_x, row_values)).tolist(),
                "position_x": position, "offset_px": position-reference_x, "direction_deg": direction,
                "quality": quality, "fit_rms_px": rms, "inlier_ratio": inliers, "coverage": coverage,
                "row_range": [float(points[:, 1].min()), float(points[:, 1].max())],
                "coefficients": coefficients.tolist(), "pixel_count": area}
            candidates.append(candidate)
        if not candidates:
            return empty_boundary(color, "unreliable" if indices else "missing",
                                  "Цветовые области не подтверждены как линия" if indices else "Линия не обнаружена")
        candidates.sort(key=lambda item: item["quality"], reverse=True)
        best = candidates[0]
        if (len(candidates) > 1 and candidates[1]["state"] == "detected" and
                candidates[1]["quality"] >= best["quality"]-parameters["ambiguity_margin"] and
                abs(candidates[1]["position_x"]-best["position_x"]) > .06*width):
            best = dict(best, state="unreliable", reason="Несколько сопоставимых кандидатов одного цвета")
        return best

    def detect(self, rgb, camera="line", source="bev", valid_mask=None, reference_x=None, *, timing=None):
        validate_rgb(rgb)
        if self.config is None:
            raise ValueError(self.error)
        height, width = rgb.shape[:2]
        if width < 16 or height < 16:
            raise ValueError("Слишком маленькое изображение для анализа линий")
        profile = self.config.data["profiles"][camera][source]
        polygon = np.rint(np.asarray(profile["roi"])*[width-1, height-1]).astype(np.int32)
        roi = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(roi, polygon, 1)
        roi = roi.astype(bool)
        if source == "bev":
            if valid_mask is None or valid_mask.shape != roi.shape or valid_mask.dtype != np.bool_:
                raise ValueError("Для BEV требуется маска действительных пикселей")
            roi &= valid_mask
        elif valid_mask is not None:
            raise ValueError("Маска BEV не принадлежит исходной геометрии")
        if not roi.any():
            raise ValueError("Нет доступной области дороги ROI")
        reference_x = (width-1)*profile["reference_x_ratio"] if reference_x is None else float(reference_x)
        if not math.isfinite(reference_x) or not 0 <= reference_x < width:
            raise ValueError("Неверная опорная точка")
        reference_y = round((height-1)*profile["reference_y_ratio"])
        if timing is not None:
            timing.update(mask_started=time.monotonic(), fit_s=0.)
        masks = color_masks(rgb, self.config, roi)
        if timing is not None:
            timing["masked"] = time.monotonic()
        left = self._boundary(masks["yellow"], roi, "yellow", reference_x, reference_y, timing)
        right = self._boundary(masks["white"], roi, "white", reference_x, reference_y, timing)
        if timing is not None:
            timing["bounded"] = time.monotonic()
        result = empty_result("missing", "Разметка не обнаружена", camera, source)
        result.update(left=left, right=right, image_size=[width, height],
                      configuration_id=self.config.identifier, roi_polygon=polygon.tolist(),
                      roi_valid_fraction=float(roi.mean()),
                      reference={"x": reference_x, "y": reference_y,
                                 "kind": "BEV: ось Y=0" if source == "bev" else "Центр изображения, не проекция робота"})
        detected = [boundary for boundary in (left, right) if boundary["state"] == "detected"]
        if len(detected) == 1:
            result.update(state="partial", reason="Частичный результат: подтверждена только одна граница",
                          quality=detected[0]["quality"])
        elif len(detected) == 2:
            low = max(left["row_range"][0], right["row_range"][0])
            high = min(left["row_range"][1], right["row_range"][1])
            rows = sorted(set([reference_y]+[round(r*(height-1)) for r in profile["sample_y_ratios"]
                                           if low <= round(r*(height-1)) <= high]))
            lx, rx = evaluate_boundary(left, rows, height), evaluate_boundary(right, rows, height)
            widths = rx-lx
            full_rows = np.linspace(low, high, 32)
            full_widths = evaluate_boundary(right, full_rows, height)-evaluate_boundary(left, full_rows, height)
            valid_width = (np.all(full_widths > 0) and np.all(widths >= profile["width_ratio"][0]*width) and
                           np.all(widths <= profile["width_ratio"][1]*width))
            centre_at_ref = (left["position_x"]+right["position_x"])/2
            centre_valid = 0 <= centre_at_ref <= width-1 and roi[reference_y, int(round(centre_at_ref))]
            similar_direction = abs(left["direction_deg"]-right["direction_deg"]) <= profile["maximum_heading_difference_deg"]
            if valid_width and centre_valid and similar_direction:
                center_rows = np.linspace(low, high, 32)
                center_x = (evaluate_boundary(left, center_rows, height)+evaluate_boundary(right, center_rows, height))/2
                center_coefficients = (np.array(left["coefficients"])+np.array(right["coefficients"]))/2
                t_reference = (reference_y-(height-1)/2)/(height-1)
                center_heading = math.degrees(math.atan(-(2*center_coefficients[0]*t_reference+center_coefficients[1])/(height-1)))
                result.update(state="detected", reason="Обе границы и центр полосы подтверждены",
                    center=[centre_at_ref, reference_y], width_px=right["position_x"]-left["position_x"],
                    offset_px=centre_at_ref-reference_x, direction_deg=center_heading,
                    center_points=np.column_stack((center_x, center_rows)).tolist(), quality=min(left["quality"], right["quality"]))
            else:
                result.update(state="unreliable", reason="Геометрия пары недостоверна: ширина, пересечение, направление или ROI")
            result["sections"] = [{"y": int(y), "left_x": float(a), "right_x": float(b), "width_px": float(b-a)}
                                  for y,a,b in zip(rows, lx, rx)]
        elif any(boundary["state"] == "unreliable" for boundary in (left, right)):
            result.update(state="unreliable", reason="Цветовые кандидаты есть, границы не подтверждены")
        return LaneFrame(result, roi, masks["yellow"], masks["white"])


def draw_lane_overlay(rgb, frame, show_roi=False, center=True):
    validate_rgb(rgb)
    result = np.array(rgb, copy=True, order="C")
    if tuple(frame.result["image_size"]) != (rgb.shape[1], rgb.shape[0]):
        raise ValueError("Оверлей и изображение принадлежат разным системам координат")
    if show_roi:
        contours, _ = cv2.findContours(frame.roi_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, (0, 175, 255), 1)
    thickness = max(2, round(rgb.shape[1]/320))
    for name, color in (("left", (255, 225, 0)), ("right", (255, 255, 255))):
        boundary = frame.result[name]
        if boundary["state"] != "detected":
            continue
        points = np.rint(boundary["fit_points"]).astype(np.int32)
        cv2.polylines(result, [points], False, (15, 20, 30), thickness+3)
        cv2.polylines(result, [points], False, color, thickness)
        for point in boundary["points"][::max(1, len(boundary["points"])//12)]:
            cv2.circle(result, tuple(np.rint(point).astype(int)), thickness, color, -1)
    if center and frame.result["state"] == "detected":
        points = np.rint(frame.result["center_points"]).astype(np.int32)
        cv2.polylines(result, [points], False, (0, 235, 215), thickness)
        point = np.rint(frame.result["center"]).astype(int)
        cv2.circle(result, tuple(point), thickness+3, (0, 235, 215), 2)
        reference = frame.result["reference"]
        cv2.line(result, (round(reference["x"]), reference["y"]), tuple(point), (240, 100, 230), thickness)
        # Direction arrow follows the fitted centre; its endpoints are inside observed support.
        if len(points) > 4:
            cv2.arrowedLine(result, tuple(points[-4]), tuple(points[3]), (0, 235, 215), thickness, tipLength=.12)
    # Even drawing/debug outlines may not turn invalid pixels into observations.
    cv2.copyTo(rgb, (~frame.roi_mask).astype(np.uint8), result)
    return result
