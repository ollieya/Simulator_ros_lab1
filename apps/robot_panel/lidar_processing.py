"""Local scan validation, conservative grouping and projection. No ROS/Qt/world pose."""
import math
from dataclasses import dataclass

SIZE = 400
CENTER = 200
PIXELS_PER_METER = 50
STALE_SECONDS = 1.0
GROUP_SIZES = (1, 5, 10)
SURFACE_ABSOLUTE_M = 0.08
SURFACE_RELATIVE = 0.05


@dataclass(frozen=True)
class ScanData:
    stamp_ns: int
    frame_id: str
    arrived: float
    angle_min: float
    angle_max: float
    angle_increment: float
    range_min: float
    range_max: float
    slots: tuple

    @property
    def valid_rays(self):
        return tuple(ray for ray in self.slots if ray is not None)


@dataclass(frozen=True)
class RigidTransform:
    translation: tuple = (0.0, 0.0, 0.0)
    rotation: tuple = (0.0, 0.0, 0.0, 1.0)

    def __post_init__(self):
        if len(self.translation) != 3 or len(self.rotation) != 4:
            raise ValueError("Неверная размерность TF")
        if not all(math.isfinite(v) for v in self.translation+self.rotation):
            raise ValueError("Нечисловые значения TF")
        norm = math.sqrt(sum(v*v for v in self.rotation))
        if not math.isfinite(norm) or norm < 1e-12:
            raise ValueError("Неверный quaternion TF")
        object.__setattr__(self, "rotation", tuple(v/norm for v in self.rotation))

    def xy(self, x, y):
        qx, qy, qz, qw = self.rotation
        # Full quaternion rotation of a ray (x,y,0), then top-down XY projection.
        return ((1-2*(qy*qy+qz*qz))*x + 2*(qx*qy-qz*qw)*y + self.translation[0],
                2*(qx*qy+qz*qw)*x + (1-2*(qx*qx+qz*qz))*y + self.translation[1])


def decode_scan(message, arrived):
    stamp = message.header.stamp.to_nsec()
    frame = message.header.frame_id.lstrip("/").strip()
    if not isinstance(stamp, int) or isinstance(stamp, bool) or stamp <= 0:
        raise ValueError("Неверная временная метка /scan")
    if not frame:
        raise ValueError("Отсутствует frame_id /scan")
    fields = tuple(float(getattr(message, key)) for key in
                   ("angle_min", "angle_max", "angle_increment", "range_min", "range_max"))
    if not all(math.isfinite(v) for v in fields):
        raise ValueError("NaN/Infinity в параметрах LaserScan")
    amin, amax, inc, rmin, rmax = fields
    count = len(message.ranges)
    if count == 0:
        raise ValueError("Пустой массив ranges")
    if count > 50000:
        raise ValueError("Слишком большой массив ranges")
    if inc == 0 or rmin < 0 or rmax <= rmin:
        raise ValueError("Неверный шаг угла или диапазон дальностей")
    if abs(amin+(count-1)*inc-amax) > max(abs(inc)*0.51, 0.00001):
        raise ValueError("angle_max не согласован с шагом и числом лучей")
    slots = []
    for i, value in enumerate(message.ranges):
        try:
            distance = float(value)
            valid = math.isfinite(distance) and rmin <= distance <= rmax
        except (ValueError, TypeError):
            valid = False
        slots.append((i, distance, amin+i*inc) if valid else None)
    return ScanData(stamp, frame, arrived, amin, amax, inc, rmin, rmax, tuple(slots))


def same_surface(rays):
    distances = [ray[1] for ray in rays]
    return max(distances)-min(distances) <= max(SURFACE_ABSOLUTE_M, SURFACE_RELATIVE*min(distances))


def group_rays(data, size):
    if size not in GROUP_SIZES:
        raise ValueError("Размер группы должен быть 1, 5 или 10")
    if size == 1:
        return data.valid_rays
    selected = []
    for start in range(0, len(data.slots), size):
        runs, run = [], []
        for ray in data.slots[start:start+size]:
            # Invalid gaps and sharp range discontinuities never connect objects.
            if ray is None:
                if run:
                    runs.append(run)
                    run = []
                continue
            if run and not same_surface([run[-1], ray]):
                runs.append(run)
                run = []
            run.append(ray)
        if run:
            runs.append(run)
        for run in runs:
            # A gradual but large spread is also ambiguous: retain every actual ray.
            selected.extend([min(run, key=lambda ray: ray[1])] if same_surface(run) else run)
    return tuple(selected)


def screen_coordinates(x, y):
    return CENTER-y*PIXELS_PER_METER, CENTER-x*PIXELS_PER_METER


def project_rays(rays, transform):
    points = []
    for index, distance, angle in rays:
        x, y = transform.xy(distance*math.cos(angle), distance*math.sin(angle))
        sx, sy = screen_coordinates(x, y)
        if math.isfinite(sx) and math.isfinite(sy) and 0 <= sx < SIZE and 0 <= sy < SIZE:
            points.append({"index": index, "range": distance, "angle": angle,
                           "x": x, "y": y, "screen_x": sx, "screen_y": sy})
    return points


def time_problem(data, now, clock_ns):
    if now-data.arrived > STALE_SECONDS:
        return "Нет свежих сообщений /scan (>1 с)"
    if clock_ns is not None:
        delta = clock_ns-data.stamp_ns
        if delta > int(STALE_SECONDS*1e9):
            return "Метка /scan устарела относительно /clock"
        if delta < -200000000:
            return "Метка /scan опережает /clock"
    return None


class LidarProcessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.data = None
        self.error = None
        self.last_stamp = None
        self.ignored = 0

    def ingest(self, message, arrived, clock_ns=None):
        try:
            stamp = message.header.stamp.to_nsec()
            if self.last_stamp is not None and stamp > 0 and stamp <= self.last_stamp:
                self.ignored += 1
                return
            data = decode_scan(message, arrived)
            problem = time_problem(data, arrived, clock_ns)
            if problem:
                raise ValueError(problem)
            self.data, self.error, self.last_stamp = data, None, data.stamp_ns
        except (ValueError, TypeError, AttributeError, OverflowError) as error:
            self.data, self.error = None, str(error)

    def snapshot(self, now, clock_ns, group_size, transform=None, tf_error=None, online=True, rate_hz=0):
        result = {"state": "waiting", "reason": "Ожидание /scan", "points": [],
                  "valid_count": 0, "displayed_count": 0, "selected_count": 0,
                  "minimum_m": None, "rate_hz": rate_hz, "group_size": group_size,
                  "frame_id": None, "target_frame": "base_link", "stamp_ns": None,
                  "ignored": self.ignored, "transform": None}
        if self.data is None:
            if self.error:
                result.update(state="invalid", reason=self.error)
            return result
        data = self.data
        valid = data.valid_rays
        result.update(valid_count=len(valid), total_count=len(data.slots),
                      invalid_count=len(data.slots)-len(valid), frame_id=data.frame_id,
                      minimum_m=min((r[1] for r in valid), default=None), stamp_ns=data.stamp_ns,
                      age_s=max(0, now-data.arrived),
                      arrived=data.arrived,
                      metadata={key: getattr(data, key) for key in
                          ("angle_min", "angle_max", "angle_increment", "range_min", "range_max")})
        problem = time_problem(data, now, clock_ns)
        if not online or problem:
            result.update(state="stale", reason=problem or "Нет связи с ROS Master")
        elif transform is None:
            result.update(state="no_tf", reason=tf_error or "Нет TF в base_link; карта не строится")
        elif not valid:
            result.update(state="no_returns", reason="Нет достоверных отражений; препятствия не добавляются")
        else:
            selected = group_rays(data, group_size)
            points = project_rays(selected, transform)
            result.update(state="live", reason="Свежий скан в base_link", points=points,
                          selected_count=len(selected), displayed_count=len(points),
                          transform={"translation": transform.translation, "rotation": transform.rotation})
        return result
