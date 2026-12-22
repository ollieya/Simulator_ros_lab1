"""Classical image-only AutoRace observations. No ROS, world positions or motion.

Q is a composite heuristic, never a calibrated probability. Physical localisation
uses inverse Gazebo custom lens rays and visible vertical size, not road BEV.
"""
import copy
from dataclasses import dataclass
import json
import math
import pathlib
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .image_processing import validate_rgb
from .lidar_processing import screen_coordinates

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT/'config/object_detection.json'
OBJECT_STALE_SECONDS = 1.5
NAMES = {'STOP': 'STOP', 'PARKING': 'Парковка', 'TUNNEL': 'Тоннель',
         'TRAFFIC_LIGHT': 'Светофор', 'BARRIER': 'Шлагбаум',
         'LEFT': 'Поворот налево', 'RIGHT': 'Поворот направо'}
DIRECTION_SIGNS = ('LEFT', 'RIGHT')
# Edges of the four red runs in the original 1778 px ROBOTIS beam texture.
BAR_RED_EDGES = np.array([238, 474, 706, 943, 1175, 1411, 1644, 1773])
BAR_RED_SPAN = (BAR_RED_EDGES[-1]-BAR_RED_EDGES[0])/1778
STATES = {'red': 'красный', 'yellow': 'жёлтый', 'green': 'зелёный',
          'unknown': 'не определено', 'closed': 'закрыт', 'open': 'открыт', '': ''}


def empty_objects(state='off', reason='Распознавание выключено', **metadata):
    return dict(state=state, reason=reason, objects=[], source='/camera/image',
                stamp_ns=None, arrived=None, source_version=None, stale_seconds=OBJECT_STALE_SECONDS, **metadata)


def finite(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('Некорректное число в конфигурации объектов')
    return value


class ObjectConfig:
    def __init__(self, data):
        self.data = copy.deepcopy(data)
        d = self.data
        if d['version'] != 1 or not isinstance(d['configuration_id'], str):
            raise ValueError('Версия конфигурации объектов')
        for colour in ('red', 'blue', 'yellow', 'green', 'white', 'dark'):
            bands = d['hsv'][colour]
            if not isinstance(bands, list) or not 1 <= len(bands) <= 3:
                raise ValueError('HSV интервалы')
            for low, high in bands:
                if len(low) != 3 or len(high) != 3:
                    raise ValueError('Размерность HSV')
                for a, b, limit in zip(low, high, (179, 255, 255)):
                    if type(a) is not int or type(b) is not int:
                        raise ValueError('HSV требует целые числа')
                    finite(a, 0, limit); finite(b, a, limit)
        roi = d['roi']
        if len(roi) != 4 or not 0 <= roi[0] < roi[2] <= 1 or not 0 <= roi[1] < roi[3] <= 1:
            raise ValueError('ROI объектов')
        # Validate every operational numeric field, including nested lists.
        def numeric_tree(node):
            if isinstance(node, dict):
                for value in node.values(): numeric_tree(value)
            elif isinstance(node, list):
                for value in node: numeric_tree(value)
            elif isinstance(node, (int, float)):
                finite(node, -10000, 10000)
        numeric_tree(d)
        for key in ('size',):
            value = d['templates'][key]
            if type(value) is not int or not 16 <= value <= 96:
                raise ValueError('Размер шаблона')
        for section, keys in (('candidates', ('min_area', 'min_side', 'max_side', 'max_components')),
                              ('filtering', ('confirm_frames',)), ('lights', ('min_height', 'min_lamp_pixels')),
                              ('barrier', ('minimum_red_sections',))):
            for key in keys:
                if type(d[section][key]) is not int or not 1 <= d[section][key] <= 10000:
                    raise ValueError('Целый положительный параметр '+key)
        for key in ('minimum_score', 'ambiguity_margin', 'ambiguous_score'):
            finite(d['templates'][key], 0, 1)
        if not d['templates']['ambiguous_score'] < d['templates']['minimum_score']:
            raise ValueError('Порядок порогов шаблонов')
        finite(d['filtering']['association_iou'], .05, 1)
        finite(d['filtering']['max_gap_s'], .01, 5)
        finite(d['stale_seconds'], .1, 3)
        for section, key in (('lights', 'aspect_range'), ('candidates', 'aspect_range'), ('calibration', 'distance_range_m')):
            pair = d[section][key]
            if len(pair) != 2 or not 0 < pair[0] < pair[1] <= 100:
                raise ValueError('Неверный диапазон '+key)
        c = d['calibration']
        if c['source_size'] != [320, 240] or len(c['centre_px']) != 2:
            raise ValueError('Размер камеры калибровки')
        finite(c['horizontal_fov_rad'], .1, 2*math.pi)
        finite(c['c2'], 2.01, 10)
        if c['horizontal_fov_rad']/(2*c['c2']) >= math.pi/2:
            raise ValueError('Невозможная модель объектива')
        for key in ('translation_base_link_m', 'optical_rpy_rad'):
            if len(c[key]) != 3:
                raise ValueError('Размерность преобразования камеры')
        finite(c['min_height_px'], 3, 100)
        finite(c['max_bearing_deg'], 1, 85)
        finite(c['pixel_edge_uncertainty'], .1, 5)
        finite(c['maximum_relative_uncertainty'], .01, .5)
        for dim in d['real_dimensions_m'].values():
            if len(dim) != 3 or any(v <= 0 or v > 5 for v in dim):
                raise ValueError('Геометрия объектов')
        # Restrict templates to the original local model tree.
        path = (ROOT/d['model_root']).resolve()
        if ROOT.resolve() not in path.parents:
            raise ValueError('Путь моделей вне проекта')

    @classmethod
    def load(cls, path=DEFAULT_CONFIG):
        return cls(json.loads(pathlib.Path(path).read_text(encoding='utf-8')))


def colour_masks(rgb, config):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    result = {}
    for name, bands in config.data['hsv'].items():
        mask = np.zeros(rgb.shape[:2], np.uint8)
        for low, high in bands:
            mask |= cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
        result[name] = mask
    return result


def contours(mask):
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]


def iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    intersection = max(0, right-x)*max(0, bottom-y)
    return intersection/max(1, a[2]*a[3]+b[2]*b[3]-intersection)


class WideAngleGeometry:
    def __init__(self, config):
        self.c = config.data['calibration']
        roll, pitch, yaw = self.c['optical_rpy_rad']
        cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
        self.rotation = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
            [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])
        self.translation = np.array(self.c['translation_base_link_m'])

    def ray(self, u, v):
        xy = np.array([u, v])-self.c['centre_px']
        radius = float(np.linalg.norm(xy))
        theta = self.c['c2']*math.atan(radius/(self.c['source_size'][0]/2)*math.tan(self.c['horizontal_fov_rad']/(2*self.c['c2'])))
        optical = np.array([0., 0., 1.]) if radius < 1e-12 else np.r_[xy/radius*math.sin(theta), math.cos(theta)]
        return self.rotation @ optical

    def bearing(self, u, v):
        ray = self.ray(u, v)
        return math.degrees(math.atan2(ray[1], ray[0]))

    def locate(self, box, height_m, *, vertical_extent_px=None):
        x, y, w, h = box
        u, v = x+(w-1)/2, y+(h-1)/2
        angle = self.bearing(u, v)
        result = dict(bearing_deg=angle, distance_m=None, position_base_link_m=None,
                      distance_uncertainty_m=None, position_reason='Нет достоверной оценки',
                      distance_method=None)
        height_px = h if vertical_extent_px is None else vertical_extent_px
        if height_m is None or height_px < self.c['min_height_px'] or abs(angle) > self.c['max_bearing_deg']:
            return result
        if x <= 1 or y <= 1 or x+w >= 319 or y+h >= 239:
            result['position_reason'] = 'Объект обрезан границей кадра'
            return result
        top, bottom = self.ray(u, v-height_px/2), self.ray(u, v+height_px/2)
        slopes = [r[2]/math.hypot(r[0], r[1]) for r in (top, bottom)]
        delta = slopes[0]-slopes[1]
        if delta <= 1e-6:
            return result
        horizontal = height_m/delta
        direction = self.ray(u, v)[:2]
        direction /= np.linalg.norm(direction)
        xy = self.translation[:2]+horizontal*direction
        distance = float(np.linalg.norm(xy))
        uncertainty = distance*(2*self.c['pixel_edge_uncertainty']/height_px+.04)
        low, high = self.c['distance_range_m']
        if not low <= distance <= high or uncertainty/distance > self.c['maximum_relative_uncertainty']:
            result['position_reason'] = 'Вне диапазона достоверной геометрии'
            return result
        result.update(bearing_deg=math.degrees(math.atan2(xy[1], xy[0])), distance_m=distance,
            position_base_link_m=xy.tolist(), distance_uncertainty_m=uncertainty,
            distance_method='inverse_lens_vertical_extent', position_reason='Оценка по высоте; плоский вертикальный объект')
        return result


@dataclass
class ObjectFrame:
    result: dict
    masks: dict
    candidates: list


class ObjectDetector:
    def __init__(self, config=None, path=DEFAULT_CONFIG):
        self.error = None
        self.config = None
        self.previous = []
        self.previous_stamp = None
        self.previous_arrived = None
        self.next_id = 1
        try:
            self.config = config if config is not None else ObjectConfig.load(path)
            self.geometry = WideAngleGeometry(self.config)
            self.templates = self._templates()
        except Exception as error:
            self.error = 'Конфигурация объектов: {}'.format(error)

    @property
    def stale_seconds(self):
        return self.config.data['stale_seconds'] if self.config else OBJECT_STALE_SECONDS

    def reset(self):
        self.previous = []
        self.previous_stamp = self.previous_arrived = None

    def check_description(self, description):
        try:
            camera = ET.fromstring(description).find(".//sensor[@type='wideanglecamera']/camera")
            lens = camera.find('lens')
            c = self.config.data['calibration']
            if (lens.findtext('type') != 'custom' or lens.findtext('custom_function/fun') != 'tan' or
                lens.findtext('scale_to_hfov') != 'true' or
                abs(float(lens.findtext('custom_function/c2'))-c['c2']) > 1e-8 or
                abs(float(lens.findtext('custom_function/c3', '0'))) > 1e-8 or
                abs(float(camera.findtext('horizontal_fov'))-c['horizontal_fov_rad']) > 1e-8 or
                [int(camera.findtext('image/width')), int(camera.findtext('image/height'))] != c['source_size']):
                return 'Оптика URDF отличается от калибровки объектов'
        except Exception:
            return 'Нет подтверждения оптики в robot_description'
        return None

    def _templates(self):
        items = [('traffic_stop', 'traffic_stop', 'STOP', 'red'),
                 ('traffic_parking', 'traffic_parking', 'PARKING', 'blue'),
                 ('traffic_tunnel', 'tunnel', 'TUNNEL', 'red'),
                 ('traffic_noentry', 'traffic_noentry', 'reject', 'red'),
                 ('traffic_construction', 'traffic_construction', 'reject', 'red'),
                 ('traffic_left', 'traffic_left', 'LEFT', 'blue'),
                 ('traffic_right', 'traffic_right', 'RIGHT', 'blue'),
                 ('traffic_intersection', 'traffic_intersection', 'reject', 'red')]
        templates = []
        for directory, name, category, colour in items:
            path = ROOT/self.config.data['model_root']/directory/'materials/textures'/(name+'.png')
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError('Нет оригинального шаблона '+str(path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mask = colour_masks(rgb, self.config)[colour]
            contour = max(contours(mask), key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(contour)
            crop = rgb[y:y+h, x:x+w]
            templates.append(dict(category=category, colour=colour, name=name,
                height_m=self.config.data['real_dimensions_m']['sign_box'][2]*h/rgb.shape[0],
                texture_box=[x, y, w, h], texture_size=[rgb.shape[1], rgb.shape[0]],
                crop=crop,
                gray=self._normalise(crop), mask=cv2.resize(mask[y:y+h, x:x+w], (40, 40), interpolation=cv2.INTER_NEAREST)>0))
        return templates

    def _normalise(self, rgb):
        size = self.config.data['templates']['size']
        return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (size, size), interpolation=cv2.INTER_AREA)

    def _template_scores(self, crop, colour):
        h, w = crop.shape[:2]
        gray = self._normalise(crop)
        scores = []
        for template in self.templates:
            if template['colour'] == colour:
                sampled = self._normalise(cv2.resize(template['crop'], (w,h), interpolation=cv2.INTER_AREA))
                score = float(cv2.matchTemplate(gray, sampled, cv2.TM_CCOEFF_NORMED)[0,0])
                scores.append((score,template))
        return sorted(scores, key=lambda entry: entry[0], reverse=True)

    def _oblique_stop(self, rgb, contour, box):
        x, y, w, h = box
        if w < 14 or h < 28 or w/h < .30:
            return None
        moment = cv2.moments(contour)
        shear = moment['mu11']/max(moment['mu20'], 1.)
        if not .16 <= abs(shear) <= .95:
            return None
        # The apparent vertical skew compresses the octagonal face in the image.
        transform = np.float32([[1,0,0],[-shear,1,shear*(x+w/2)]])
        left, top, width, height = cv2.boundingRect(cv2.transform(contour, transform))
        transform[:,2] -= [left,top]
        crop = cv2.warpAffine(rgb, transform, (width,height))
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        inner = np.zeros((height,width), np.uint8)
        cv2.drawContours(inner, [cv2.transform(contour,transform)], -1, 1, cv2.FILLED)
        white_letters = (hsv[:,:,1] <= 95) & (hsv[:,:,2] >= 65) & (inner > 0)
        if white_letters.sum() < .05*inner.sum():
            return None
        scores = self._template_scores(crop, 'red')
        score, template = scores[0]
        margin = score-scores[1][0]
        if template['category'] != 'STOP' or score < .62 or margin < .14:
            return None
        quality = score+min(.12, .65*margin)
        return self._observation('STOP', '', box, quality, False, None,
                                 'texture traffic_stop deskew margin={:.3f}'.format(margin))

    def _rectified_parking(self, rgb, contour, box):
        """Match the lettering of a rectangular sign after plane rectification."""
        x,y,w,h = box
        if w < 14 or h < 18:
            return None
        quad = cv2.approxPolyDP(cv2.convexHull(contour), .03*cv2.arcLength(contour, True), True)
        if len(quad) != 4:
            return None
        quad = quad.reshape(4,2).astype(np.float32)
        total, delta = quad.sum(axis=1), quad[:,0]-quad[:,1]
        order = [total.argmin(),delta.argmax(),total.argmax(),delta.argmin()]
        if len(set(order)) != 4:
            return None
        transform = cv2.getPerspectiveTransform(quad[order], np.float32([[0,0],[39,0],[39,39],[0,39]]))
        gray = self._normalise(cv2.warpPerspective(rgb, transform, (40,40)))
        scores = []
        for template in self.templates:
            if template['colour'] == 'blue':
                letters = cv2.resize(template['gray'][4:-4,4:-4], (36,36))
                score = cv2.minMaxLoc(cv2.matchTemplate(gray,letters,cv2.TM_CCOEFF_NORMED))[1]
                scores.append((score,template['category']))
        scores.sort(reverse=True)
        score, category = scores[0]
        if category != 'PARKING' or score < .80 or score-scores[1][0] < .15:
            return None
        return self._observation('PARKING','',box,score,False,None,'Rectified parking lettering')

    def _signs(self, rgb, masks, debug):
        d = self.config.data
        observations = []
        for colour in ('red', 'blue'):
            for contour in sorted(contours(masks[colour]), key=cv2.contourArea, reverse=True)[:d['candidates']['max_components']]:
                x, y, w, h = cv2.boundingRect(contour)
                box = [x, y, w, h]
                if min(w, h) < d['candidates']['min_side'] or max(w, h) > d['candidates']['max_side'] or cv2.contourArea(contour) < d['candidates']['min_area']:
                    continue
                a, b = d['candidates']['aspect_range']
                if not a <= w/h <= b:
                    if colour == 'red' and w/h < a:
                        stop = self._oblique_stop(rgb, contour, box)
                        if stop is not None:
                            observations.append(stop)
                            debug.append(dict(box=box, reason='oblique STOP accepted', score=stop['quality']))
                            continue
                    debug.append(dict(box=box, reason='sign aspect')); continue
                crop = rgb[y:y+h, x:x+w]
                scores = self._template_scores(crop, colour)
                score, template = scores[0]
                margin = score-scores[1][0]
                if colour == 'blue' and (score < d['templates']['minimum_score'] or margin < d['templates']['ambiguity_margin']):
                    parking = self._rectified_parking(rgb, contour, box)
                    if parking is not None:
                        observations.append(parking)
                        debug.append(dict(box=box,reason='rectified parking',score=parking['quality']))
                        continue
                support = True
                if template['category'] in ('STOP', 'PARKING'):
                    support = float((masks['white'][y:y+h, x:x+w]>0).mean()) >= .025
                    support = support and w/h <= (1.25 if template['category'] == 'STOP' else 1.4)
                elif template['category'] == 'TUNNEL':
                    support = float((masks['yellow'][y:y+h, x:x+w]>0).mean()) >= .10
                if not support:
                    debug.append(dict(box=box, reason='missing internal sign features')); continue
                if template['category'] == 'reject' or score < d['templates']['ambiguous_score']:
                    debug.append(dict(box=box, reason='template rejected '+template['name'], score=score)); continue
                ambiguous = score < d['templates']['minimum_score'] or margin < d['templates']['ambiguity_margin']
                height_m = template['height_m']
                if template['category'] in DIRECTION_SIGNS:
                    # A distant or clipped blue disc cannot establish arrow handedness.
                    white_fraction = float((masks['white'][y:y+h, x:x+w] > 0).mean())
                    clipped = (x <= int(d['roi'][0]*320) or x+w >= int(d['roi'][2]*320) or
                               y <= int(d['roi'][1]*240) or y+h >= int(d['roi'][3]*240))
                    ambiguous |= (min(w, h) < 10 or not .65 <= w/h <= 1.55 or clipped or
                                  not .09 <= white_fraction <= .40 or score < .72 or margin < .08)
                    height_m = None  # Direction cue only.
                observations.append(self._observation(template['category'], '', box, score, ambiguous,
                    height_m, 'texture '+template['name']+' margin={:.3f}'.format(margin)))
                debug.append(dict(box=box, reason='ambiguous' if ambiguous else 'accepted', score=score))
        return observations

    def _lights(self, rgb, masks, debug):
        settings = self.config.data['lights']
        objects = []
        housing_boxes = [list(cv2.boundingRect(contour)) for contour in
            sorted(contours(masks['dark']), key=cv2.contourArea, reverse=True)[:80]]
        # A black housing can merge with the black roadway. Recover a local
        # housing hypothesis from a solid coloured ellipse and verify its sides
        # above the road, instead of requiring a disconnected black component.
        for colour, slot in (('red', .14), ('yellow', .50), ('green', .86)):
            for contour in contours(masks[colour]):
                lx, ly, lw, lh = cv2.boundingRect(contour)
                if min(lw, lh) < 4 or not .45 <= lw/lh <= 2.1 or cv2.contourArea(contour) < settings['min_lamp_pixels']: continue
                if cv2.countNonZero(masks[colour][ly:ly+lh, lx:lx+lw])/(lw*lh) < .65: continue
                h = int(round(lh/.25)); w = int(round(lw/.8))
                cx = int(round(lx+(lw-1)/2)); top = int(round(ly+lh/2-slot*h))
                if h < settings['min_height'] or top < 2 or top+h >= 239: continue
                row = max(0, min(239, int(top+.35*h)))
                if not masks['dark'][row, cx]: continue
                left = right = cx
                while left > 0 and masks['dark'][row, left-1] and cx-left < w: left -= 1
                while right < 319 and masks['dark'][row, right+1] and right-cx < w: right += 1
                actual_width = right-left+1
                if not .6*w <= actual_width <= 1.5*w or left < 2 or right > 317: continue
                # Find top of the housing on its centre column, allowing a few
                # pixels of anti-aliasing / small non-pinhole shape distortion.
                combined = masks['dark'] | masks[colour]
                search = max(1, top-int(.2*h))
                while search < min(239, top+int(.2*h)) and not combined[search, cx]: search += 1
                top = search
                side_top, side_bottom = top+2, max(top+3, int(top+.4*h))
                if side_bottom >= 239: continue
                exterior = np.r_[masks['dark'][side_top:side_bottom, left-2], masks['dark'][side_top:side_bottom, right+2]]
                if float((exterior>0).mean()) > .4: continue
                box = [left, top, actual_width, h]
                if not any(iou(box, old) > .6 for old in housing_boxes): housing_boxes.append(box)
        used = []
        for x, y, w, h in housing_boxes:
            if x < 0 or y < 0 or x+w > 320 or y+h > 240: continue
            if any(iou([x,y,w,h], old) > .6 for old in used): continue
            if h < settings['min_height'] or h > 180 or w < 5 or not settings['aspect_range'][0] <= w/h <= settings['aspect_range'][1]: continue
            # Sign plates share the same black rectangular backing. Suppress a
            # housing containing a strong positive OR negative sign-template hit.
            if any(item.get('score', 0) >= self.config.data['templates']['minimum_score'] and
                   x <= item['box'][0]+2 and y <= item['box'][1]+2 and
                   x+w >= item['box'][0]+item['box'][2]-2 and y+h >= item['box'][1]+item['box'][3]-2
                   for item in debug):
                continue
            dark_fraction = float((masks['dark'][y:y+h, x:x+w]>0).mean())
            if dark_fraction < settings['minimum_dark_fraction']: continue
            signals = []
            plausible_lamps = 0
            for colour, slot in (('red', .14), ('yellow', .50), ('green', .86)):
                patch = masks[colour][y:y+h, x:x+w]
                for c in contours(patch):
                    bx, by, bw, bh = cv2.boundingRect(c)
                    area = cv2.contourArea(c)
                    if area < settings['min_lamp_pixels'] or not .4 <= bw/bh <= 2.1: continue
                    if cv2.countNonZero(patch[by:by+bh, bx:bx+bw])/(bw*bh) < .65: continue
                    if bw < .35*w or bw > .98*w or bh > .38*h: continue
                    plausible_lamps += 1
                    if abs((by+bh/2)/h-slot) <= settings['slot_tolerance']:
                        signals.append(colour)
            state = signals[0] if len(signals) == 1 else 'unknown'
            # A dark rectangle alone cannot prove a light: expose it as ambiguous.
            ambiguous = len(signals) != 1
            if not signals and not plausible_lamps and (not .40 <= w/h <= .55 or dark_fraction < .96):
                debug.append(dict(box=[x, y, w, h], reason='unknown housing insufficient structure'))
                continue
            score = .88 if not ambiguous else .45
            box = [x, y, w, h]
            objects.append(self._observation('TRAFFIC_LIGHT', state, box, score, ambiguous,
                self.config.data['real_dimensions_m']['light_box'][2], 'dark housing + spatial lamp slots'))
            used.append(box)
            debug.append(dict(box=box, reason='light '+state))
        return objects

    def _barriers(self, rgb, masks, debug):
        settings = self.config.data['barrier']
        # Close small gaps between red sections along either axis; verify white
        # transitions in the ORIGINAL mask so separate red signs cannot form a bar.
        result = []
        seen = []
        for kernel in ((13, 3), (3, 13), (11, 11)):
            joined = cv2.morphologyEx(masks['red'], cv2.MORPH_CLOSE, np.ones((kernel[1], kernel[0]), np.uint8))
            for contour in contours(joined):
                rect = cv2.minAreaRect(contour)
                (_, _), (rw, rh), _ = rect
                length, thickness = max(rw, rh), min(rw, rh)
                if length < settings['minimum_length_px'] or thickness < 2 or length/max(1, thickness) < settings['minimum_aspect']: continue
                x, y, w, h = cv2.boundingRect(contour)
                box = [x, y, w, h]
                if any(iou(box, old) > .5 for old in seen): continue
                horizontal = w >= h
                vertices = cv2.boxPoints(rect)
                edges = np.roll(vertices, -1, axis=0)-vertices
                edge = edges[np.argmax(np.linalg.norm(edges, axis=1))]
                signed_tilt = math.degrees(math.atan2(edge[1], edge[0]))
                # Verify stripe sequence along the beam's own axis, including
                # partially raised barriers. Axis-aligned bbox averages lose it.
                affine = cv2.getRotationMatrix2D(rect[0], signed_tilt, 1)
                patch_size = (max(1, int(round(length))+1), max(1, int(round(thickness))+1))
                patches = {}
                for name in ('red', 'white'):
                    rotated = cv2.warpAffine(masks[name], affine, (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_NEAREST)
                    patches[name] = cv2.getRectSubPix(rotated, patch_size, rect[0]) > 127
                red, white = patches['red'], patches['white']
                if float(white.mean()) < settings['minimum_white_fraction']: continue
                profile = red.mean(axis=0) > .45
                transitions = np.flatnonzero(np.diff(np.r_[False, profile, False]))
                runs = len(transitions)//2
                if runs < settings['minimum_red_sections']: continue
                tilt = abs(math.degrees(math.atan2(edge[1], edge[0]))) % 180
                tilt = min(tilt, 180-tilt)
                tol = settings['orientation_tolerance_deg']
                state = 'closed' if tilt <= tol else ('open' if tilt >= 90-tol else 'unknown')
                if state == 'unknown' and runs >= 4 and tilt >= 55:
                    # On the wide-angle image an upright beam near an edge can slope.
                    ends = np.asarray(rect[0])+np.asarray([-1.,1.])[:,None]*edge/2
                    rays = np.asarray([self.geometry.ray(*end) for end in ends])
                    azimuth = np.arctan2(rays[:,1], rays[:,0])
                    elevation = np.arctan2(rays[:,2], np.linalg.norm(rays[:,:2], axis=1))
                    azimuth_delta = math.remainder(azimuth[1]-azimuth[0], 2*math.pi)
                    optical_tilt = math.degrees(math.atan2(abs(elevation[1]-elevation[0]), abs(azimuth_delta)))
                    if optical_tilt >= 90-tol:
                        state = 'open'
                height = self._barrier_height(box, transitions, tilt, state)
                vertical_extent = float(np.median(red[:, profile].sum(axis=0))) if height and state == 'closed' else None
                obj = self._observation('BARRIER', state, box, .86, state == 'unknown', height,
                    'red-white transitions={}, tilt={:.1f}'.format(runs, tilt), vertical_extent_px=vertical_extent)
                obj['red_sections'] = runs
                if obj['distance_m'] is not None:
                    obj['position_reason'] = 'Оценка по красным секциям перекладины ROBOTIS'
                result.append(obj); seen.append(box)
                debug.append(dict(box=box, reason='bar '+state))
        return result

    def _barrier_height(self, box, transitions, tilt, state):
        """Return the calibrated red extent only for a complete stock pattern."""
        if len(transitions) != len(BAR_RED_EDGES) or min(tilt, 90-tilt) > 6:
            return None
        x, y, w, h = box
        left, top, right, bottom = (int(fraction*size) for fraction, size in
                                   zip(self.config.data['roi'], (320, 240, 320, 240)))
        if x <= left or y <= top or x+w >= right or y+h >= bottom:
            return None
        reference = (BAR_RED_EDGES-BAR_RED_EDGES[0])/np.ptp(BAR_RED_EDGES)
        span = np.ptp(transitions)
        observed = (transitions-transitions[0])/span
        orientations = ((reference, -1), (1-reference[::-1], 0))
        widths = np.diff(transitions)[::2]
        for pattern, short in orientations:
            # The shorter end stripe rejects other equally striped barriers.
            if (widths[short] <= .8*np.median(widths) and
                    np.max(np.abs(observed-pattern)) <= max(.04, 2/span)):
                length, _, thickness = self.config.data['real_dimensions_m']['bar_box']
                return length*BAR_RED_SPAN if state == 'open' else thickness
        return None

    def _observation(self, category, state, box, quality, ambiguous, physical_height, features, *, vertical_extent_px=None):
        x, y, w, h = box
        position = self.geometry.locate(box, physical_height if not ambiguous else None,
                                        vertical_extent_px=vertical_extent_px)
        return dict(type=category, state=state, bbox=box, centre_px=[x+(w-1)/2, y+(h-1)/2],
            size_px=[w, h], quality=max(0., min(1., quality)), quality_kind='heuristic',
            validity='ambiguous' if ambiguous else 'detected_position_unknown',
            navigation_usable=False, features=features, **position)

    def detect(self, rgb, stamp_ns, arrived, source_version, geometry_error=None):
        started = time.monotonic()
        validate_rgb(rgb)
        if self.error:
            return ObjectFrame(empty_objects('error', self.error), {}, [])
        if type(stamp_ns) is not int or stamp_ns <= 0:
            raise ValueError('Неверная ROS метка изображения')
        if rgb.shape[:2] != (240, 320):
            raise ValueError('Для объектов нужна калиброванная камера 320×240')
        if (self.previous_stamp is not None and stamp_ns <= self.previous_stamp) or (
                self.previous_arrived is not None and arrived-self.previous_arrived > self.config.data['filtering']['max_gap_s']):
            self.reset()
        masks = colour_masks(rgb, self.config)
        x1, y1, x2, y2 = self.config.data['roi']
        roi = np.zeros(rgb.shape[:2], np.uint8)
        roi[int(y1*240):int(y2*240), int(x1*320):int(x2*320)] = 255
        for mask in masks.values(): mask &= roi
        candidates = []
        observations = self._signs(rgb, masks, candidates)+self._lights(rgb, masks, candidates)+self._barriers(rgb, masks, candidates)
        # Different class hypotheses on the same pixels are explicitly ambiguous.
        for index, obj in enumerate(observations):
            for other in observations[index+1:]:
                if iou(obj['bbox'], other['bbox']) > .45 and obj['type'] != other['type']:
                    obj['validity'] = other['validity'] = 'ambiguous'
        directions = [obj for obj in observations if obj['type'] in DIRECTION_SIGNS]
        if len(directions) > 1:
            for obj in directions:
                obj['validity'] = 'ambiguous'
        used = set()
        for obj in observations:
            matches = [(iou(obj['bbox'], old['bbox']), i, old) for i, old in enumerate(self.previous)
                       if i not in used and old['type'] == obj['type']]
            best = max(matches, default=(0, -1, None), key=lambda item: item[0])
            if best[0] >= self.config.data['filtering']['association_iou']:
                _, index, old = best
                used.add(index)
                obj['track_id'], obj['consecutive_frames'] = old['track_id'], old['consecutive_frames']+1
            else:
                old = None
                obj['track_id'], obj['consecutive_frames'] = self.next_id, 1
                self.next_id += 1
            if obj['type'] in DIRECTION_SIGNS:
                # Keep the geometry track through weak frames, but restart the
                # visual confirmation streak on any weak/conflicting observation.
                strong = obj['validity'] != 'ambiguous'
                previous = old['direction_frames'] if old else 0
                obj['direction_frames'] = previous+1 if strong else 0
                if obj['direction_frames'] < 3:
                    obj['validity'] = 'ambiguous'
            if obj['consecutive_frames'] < self.config.data['filtering']['confirm_frames']:
                obj['validity'] = 'ambiguous'
            if geometry_error:
                obj.update(bearing_deg=None, distance_m=None, position_base_link_m=None,
                    distance_uncertainty_m=None, position_reason=geometry_error)
            if obj['validity'] == 'ambiguous':
                obj.update(distance_m=None, position_base_link_m=None, distance_uncertainty_m=None,
                    position_reason='Неоднозначное обнаружение; '+obj['position_reason'])
            elif obj['distance_m'] is not None:
                obj['validity'] = 'detected'
                obj['navigation_usable'] = True
            obj.update(source='/camera/image', stamp_ns=stamp_ns, source_version=source_version)
        self.previous = copy.deepcopy(observations)
        self.previous_stamp, self.previous_arrived = stamp_ns, arrived
        state = ('missing' if not observations else ('ambiguous' if all(o['validity'] == 'ambiguous' for o in observations)
                 else 'detected'))
        result = empty_objects(state, 'Объекты не обнаружены' if not observations else 'Текущих объектов: {}'.format(len(observations)))
        result.update(objects=observations, stamp_ns=stamp_ns, arrived=arrived, source_version=source_version,
            stale_seconds=self.stale_seconds, processing_ms=(time.monotonic()-started)*1000,
            calibration_id=self.config.data['calibration']['id'], geometry_error=geometry_error)
        return ObjectFrame(result, masks, candidates)


def current_objects(result, now):
    if result.get('arrived') is not None and now-result['arrived'] > result.get('stale_seconds', OBJECT_STALE_SECONDS):
        return empty_objects('stale', 'Данные устарели; объекты очищены')
    return result


def map_objects(result, now):
    markers = []
    for obj in current_objects(result, now)['objects']:
        angle = obj['bearing_deg']
        if angle is None: continue
        metric = obj['navigation_usable'] and obj['position_base_link_m'] is not None
        if metric:
            x, y = obj['position_base_link_m']
            sx, sy = screen_coordinates(x, y)
            outside = not (15 <= sx <= 385 and 20 <= sy <= 355)
        else:
            outside = False
        if not metric or outside:
            # Explicitly nonmetric direction on a border ring, never a fake range.
            a = math.radians(angle)
            sx, sy = 200-145*math.sin(a), 200-145*math.cos(a)
        label = {'PARKING': 'P', 'BARRIER': 'BAR', 'TRAFFIC_LIGHT': obj['state'].upper()}.get(obj['type'], obj['type'])
        markers.append(dict(screen_x=sx, screen_y=sy, label=label, metric=metric, outside=outside,
                            ambiguous=obj['validity'] == 'ambiguous', track_id=obj['track_id']))
    return markers
