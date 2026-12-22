"""OpenCV operations on owned RGB copies and a separate diagnostic text buffer."""
from dataclasses import dataclass

import cv2
import numpy as np

MODE_NAMES = ("Оригинальное изображение", "Оттенки серого", "Бинаризация", "Границы Canny", "Размытие Gaussian")
CAMERA_NAMES = {"front": "Фронтальная камера", "line": "Камера разметки"}
CANNY_THRESHOLDS = (50, 150)
BLUR_KERNEL = (5, 5)
MAX_PIXELS = 16000000


@dataclass(frozen=True)
class ImageSettings:
    front_mode: int = 0
    line_mode: int = 0
    binary_threshold: int = 127
    show_text: bool = False
    front_perspective: bool = False
    line_perspective: bool = False
    comparison_camera: str = ""
    lane_enabled: bool = False
    lane_camera: str = "line"
    lane_source: str = "bev"
    lane_overlay: bool = True
    lane_debug: str = ""
    object_enabled: bool = False
    object_boxes: bool = True
    object_positions: bool = True
    object_debug: bool = False
    navigation_debug: bool = False

    def __post_init__(self):
        if any(type(getattr(self, name)) is not bool for name in ('object_enabled', 'object_boxes', 'object_positions', 'object_debug', 'navigation_debug')):
            raise ValueError('Переключатели объектов должны быть bool')
        for name, maximum in (("front_mode", 4), ("line_mode", 4), ("binary_threshold", 255)):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError("{}: требуется целое число 0…{}".format(name, maximum))
        if type(self.show_text) is not bool:
            raise ValueError("show_text должен быть bool")
        if any(type(x) is not bool for x in (self.front_perspective, self.line_perspective)):
            raise ValueError("Переключатели перспективы должны быть bool")
        if self.comparison_camera not in ("", "front", "line"):
            raise ValueError("Неверная камера сравнения")
        if type(self.lane_enabled) is not bool or type(self.lane_overlay) is not bool:
            raise ValueError("Переключатели детектора должны быть bool")
        if self.lane_camera not in ("front", "line") or self.lane_source not in ("original", "bev"):
            raise ValueError("Неверный источник детектора")
        if self.lane_debug not in ("", "original", "yellow", "white", "roi", "result"):
            raise ValueError("Неверный режим диагностики детектора")

    def mode_for(self, camera):
        if camera not in CAMERA_NAMES:
            raise ValueError(camera)
        return self.front_mode if camera == "front" else self.line_mode

    def perspective_for(self, camera):
        if camera not in CAMERA_NAMES:
            raise ValueError(camera)
        return self.front_perspective if camera == "front" else self.line_perspective


def validate_rgb(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("Требуется numpy uint8 RGB")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.shape[0] or not rgb.shape[1]:
        raise ValueError("Требуется непустое изображение H×W×3")
    if rgb.shape[0]*rgb.shape[1] > MAX_PIXELS:
        raise ValueError("Слишком большое изображение")


def process_rgb(rgb, mode=0, threshold=127):
    ImageSettings(front_mode=mode, binary_threshold=threshold)
    validate_rgb(rgb)
    source = np.array(rgb, copy=True, order="C")
    if mode == 0:
        return source
    if mode == 4:
        # Gaussian operates independently on channels, so RGB remains RGB.
        return cv2.GaussianBlur(source, BLUR_KERNEL, 0)
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    if mode == 1:
        return gray
    if mode == 2:
        return cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), *CANNY_THRESHOLDS)


def display_rgb(processed):
    if not isinstance(processed, np.ndarray) or processed.dtype != np.uint8:
        raise ValueError("Неверный результат обработки")
    if processed.ndim == 2 and processed.size:
        return cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    validate_rgb(processed)
    return np.array(processed, copy=True, order="C")


class DiagnosticTextBuffer:
    """One immutable text tuple per camera, prepared before image rendering."""
    def __init__(self):
        self._text = {}

    def prepare(self, camera, mode, width, height, frame_number, stamp_ns, threshold):
        lines = [CAMERA_NAMES[camera], "Режим {} · {}".format(mode, MODE_NAMES[mode]),
                 "{}×{} · кадр #{}".format(width, height, frame_number),
                 "t = {:.3f} с".format(stamp_ns*1e-9)]
        if mode == 2:
            lines.append("Порог бинаризации: {}".format(threshold))
        elif mode == 3:
            lines.append("Canny: {} / {}".format(*CANNY_THRESHOLDS))
        self._text[camera] = tuple(lines)

    def read(self, camera):
        return self._text.get(camera, ())
