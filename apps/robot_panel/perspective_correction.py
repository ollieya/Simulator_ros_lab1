"""Validated, independent homographies of a flat road; no ROS or GUI operations."""
import json
import pathlib
from functools import lru_cache

import cv2
import numpy as np

from .image_processing import validate_rgb

DEFAULT_CONFIG = pathlib.Path(__file__).resolve().parents[2]/"config/camera_perspective.json"


class CalibrationError(ValueError):
    pass


def _size(value, name):
    if (not isinstance(value, (list, tuple)) or len(value) != 2 or
            any(type(x) is not int or not 2 <= x <= 4096 for x in value) or value[0]*value[1] > 4000000):
        raise CalibrationError("{}: неверное разрешение".format(name))
    return tuple(value)


def _points(value, name):
    points = np.asarray(value, dtype=np.float64)
    if (points.shape != (4, 2) or not np.isfinite(points).all() or np.abs(points).max() > 1e5 or
            not cv2.isContourConvex(points.astype(np.float32)) or
            abs(cv2.contourArea(points.astype(np.float32))) < 1):
        raise CalibrationError("{}: вырожденный четырёхугольник".format(name))
    return points


class CameraCalibration:
    def __init__(self, key, entry, calibration_id):
        self.key, self.identifier = key, str(calibration_id)+"/"+key
        self.source_size = _size(entry["source_size"], "Исходный кадр")
        self.output_size = _size(entry["output_size"], "Результат")
        expected = {"front": "/camera/image", "line": "/camera_line/image"}[key]
        if entry["topic"] != expected:
            raise CalibrationError("Калибровка относится к другому ROS-топику")
        self.source = _points(entry["source_points"], "Исходные точки")
        self.target = _points(entry["target_points"], "Целевые точки")
        self.matrix = np.array(entry["homography"], dtype=np.float64, copy=True)
        if self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all():
            raise CalibrationError("Неверная матрица 3×3")
        norm = np.linalg.norm(self.matrix)
        if norm < 1e-12 or np.linalg.cond(self.matrix/norm) > 1e9:
            raise CalibrationError("Вырожденная / неустойчивая гомография")
        denominators = (self.matrix @ np.column_stack((self.source, np.ones(4))).T)[2]
        if np.any(np.abs(denominators) < 1e-9) or not (np.all(denominators > 0) or np.all(denominators < 0)):
            raise CalibrationError("Горизонт пересекает рабочую область")
        predicted = cv2.perspectiveTransform(self.source[None], self.matrix)[0]
        if np.max(np.abs(predicted-self.target)) > .1:
            raise CalibrationError("Матрица не соответствует контрольным точкам")
        self.ppm = float(entry["pixels_per_metre"])
        bounds = entry["ground_bounds_m"]
        self.far_m = float(bounds["far"])
        self.reference_x = self.ppm*float(bounds["left"])
        scales = ((self.output_size[0]-1)/(bounds["left"]-bounds["right"]),
                  (self.output_size[1]-1)/(bounds["far"]-bounds["near"]))
        if (not np.isfinite(self.ppm) or self.ppm <= 0 or
                not np.allclose(scales, self.ppm, rtol=1e-5, atol=1e-6)):
            raise CalibrationError("Масштаб дороги по X/Y должен быть одинаковым")
        self.method = str(entry["method"])
        self.approximate = bool(entry["approximate"])
        self.limitations = tuple(entry["limitations"])
        self.info = entry["camera_info"]
        self.tf = entry["tf"]
        self.matrix.setflags(write=False)
        self.valid_mask = None

    def check_info(self, info):
        if info is None:
            raise CalibrationError("Нет CameraInfo; показана исходная геометрия")
        if (info.width, info.height) != self.source_size or info.header.frame_id != self.info["frame_id"]:
            raise CalibrationError("CameraInfo: изменены размер / frame; нужна новая калибровка")
        for name in ("K", "D", "P", "R"):
            actual, expected = np.asarray(getattr(info, name)), np.asarray(self.info[name])
            if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.allclose(actual, expected, rtol=1e-6, atol=1e-7):
                raise CalibrationError("CameraInfo: изменён {}; нужна новая калибровка".format(name))
        if info.distortion_model != self.info["distortion_model"]:
            raise CalibrationError("CameraInfo: изменена модель объектива")

    def warp(self, rgb):
        validate_rgb(rgb)
        if (rgb.shape[1], rgb.shape[0]) != self.source_size:
            raise CalibrationError("Разрешение кадра не соответствует калибровке")
        if self.valid_mask is None:
            # Restrict the view to the calibrated road patch, not the whole sky.
            source_mask = np.zeros((self.source_size[1], self.source_size[0]), np.uint8)
            cv2.fillConvexPoly(source_mask, np.rint(self.source).astype(np.int32), 255)
            source_mask[[0, -1], :] = 0
            source_mask[:, [0, -1]] = 0
            mask = cv2.warpPerspective(source_mask, self.matrix, self.output_size,
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            self.valid_mask = mask >= 254
            if self.valid_mask.mean() < .05:
                self.valid_mask = None
                raise CalibrationError("Рабочая область почти полностью вне изображения")
            self.valid_mask.setflags(write=False)
        corrected = cv2.warpPerspective(rgb, self.matrix, self.output_size,
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return corrected, self.valid_mask


@lru_cache(maxsize=8)
def _unavailable_pattern(shape):
    yy, xx = np.indices(shape)
    result = np.empty((*shape, 3), np.uint8)
    result[:] = (43, 28, 48)
    result[((xx+yy)//12) % 2 == 0] = (86, 48, 81)
    result.setflags(write=False)
    return result


def mark_unavailable(rgb, mask):
    """After OpenCV: unavailable pixels stay explicit even in Binary/Canny mode."""
    result = np.array(rgb, copy=True)
    if mask is not None:
        cv2.copyTo(_unavailable_pattern(mask.shape), (~mask).astype(np.uint8), result)
    return result


class PerspectiveCalibrations:
    def __init__(self, path=DEFAULT_CONFIG):
        self.cameras, self.errors = {}, {}
        try:
            with open(str(path), encoding="utf-8") as stream:
                data = json.load(stream)
            if data["version"] != 1 or not isinstance(data["calibration_id"], str):
                raise CalibrationError("Неподдерживаемая версия калибровки")
        except Exception as error:
            self.errors = {key: "Нет калибровки: {}".format(error) for key in ("front", "line")}
            return
        for key in ("front", "line"):
            try:
                self.cameras[key] = CameraCalibration(key, data["cameras"][key], data["calibration_id"])
            except Exception as error:
                self.errors[key] = "Нет калибровки {}: {}".format(key, error)

    def get(self, key):
        if key not in self.cameras:
            raise CalibrationError(self.errors.get(key, "Нет калибровки"))
        return self.cameras[key]
