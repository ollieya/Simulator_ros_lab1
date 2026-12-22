"""Independent differential-drive integration. No ROS, Qt or ground-truth dependency."""
import math

LEFT = "wheel_left_joint"
RIGHT = "wheel_right_joint"


def normalize(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def relative_pose(pose, origin):
    """Express displacement in the axes of each source's own initial robot pose."""
    dx, dy = pose[0]-origin[0], pose[1]-origin[1]
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return (c*dx+s*dy, -s*dx+c*dy, normalize(pose[2]-origin[2]))


class EncoderOdometry:
    RADIUS = 0.033
    SEPARATION = 0.160
    FRESH_SECONDS = 0.6
    MAX_SIM_GAP = 0.5
    STILL_SECONDS = 0.5

    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)
        self.origin = self.pose
        self.path = 0.0
        self.previous = None
        self.last_stamp = None
        self.last_arrival = None
        self.still_since = None
        self.needs_reset = False
        self.reason = "Ожидание значений двух колёс"
        self.reference = "Автоматический отсчёт: первый достоверный кадр энкодеров"
        self.revision = 0
        self.accepted = 0
        self.ignored = 0
        self.errors = 0

    def fault(self, reason):
        self.needs_reset = True
        self.reason = reason + "; остановитесь и установите отсчёт заново"
        self.still_since = None
        self.errors += 1

    def clock_reset(self):
        # Freeze the estimate; never integrate a discontinuity between simulation epochs.
        self.fault("Сброс времени /clock")
        self.previous = None
        self.last_stamp = None
        self.last_arrival = None
        self.revision += 1

    def update(self, names, positions, stamp_ns, now, clock_ns=None):
        if not isinstance(stamp_ns, int) or isinstance(stamp_ns, bool) or stamp_ns <= 0:
            self.fault("Неверная временная метка энкодеров")
            self.previous = None
            return None
        if self.last_stamp is not None and stamp_ns <= self.last_stamp:
            self.ignored += 1
            return None
        if clock_ns is not None and stamp_ns > clock_ns+200000000:
            self.fault("Метка энкодеров опережает /clock")
            self.previous = None
            return None
        if (clock_ns is not None and clock_ns-stamp_ns > int(self.FRESH_SECONDS*1e9)):
            self.fault("Метка энкодеров устарела относительно /clock")
            self.previous = None
            return None
        try:
            if names.count(LEFT) != 1 or names.count(RIGHT) != 1:
                raise ValueError("Отсутствует колесо или повторяется его имя")
            angles = tuple(float(positions[names.index(name)]) for name in (LEFT, RIGHT))
            if not all(math.isfinite(v) for v in angles):
                raise ValueError("NaN/Infinity в углах колёс")
        except (ValueError, IndexError, TypeError) as error:
            self.fault(str(error))
            self.previous = None
            return None
        previous = self.previous
        if self.last_arrival is not None and now-self.last_arrival > self.FRESH_SECONDS:
            self.fault("Прерван поток энкодеров")
            previous = None
        self.previous = (stamp_ns, angles, now)
        self.last_stamp, self.last_arrival = stamp_ns, now
        self.accepted += 1
        if previous is None:
            self.still_since = now
            return self.pose if not self.needs_reset else None
        dt = (stamp_ns-previous[0])*1e-9
        dl, dr = (self.RADIUS*(angles[i]-previous[1][i]) for i in (0, 1))
        if dt > self.MAX_SIM_GAP:
            self.fault("Слишком большой интервал между метками энкодеров")
            return None
        # Cumulative joint positions are not wrapped modulo 2*pi. Reject resets/spikes.
        if max(abs(dl), abs(dr)) > 0.24*dt+0.0005:
            self.fault("Недостоверный скачок угла колеса")
            return None
        ds = (dr+dl)/2.0
        dtheta = (dr-dl)/self.SEPARATION
        if max(abs(dl), abs(dr))/dt < 0.001 and abs(dtheta/dt) < 0.01:
            if self.still_since is None:
                self.still_since = now
        else:
            self.still_since = None
        if self.needs_reset:
            return None
        x, y, theta = self.pose
        mid = theta+dtheta/2.0
        self.pose = (x+ds*math.cos(mid), y+ds*math.sin(mid), normalize(theta+dtheta))
        self.path += abs(ds)
        self.reason = "Расчёт по приращениям углов колёс активен"
        return self.pose

    def snapshot(self, now):
        fresh = self.last_arrival is not None and now-self.last_arrival <= self.FRESH_SECONDS
        if self.last_arrival is not None and not fresh and not self.needs_reset:
            self.fault("Нет свежих данных энкодеров")
        state = "error" if self.needs_reset else ("active" if fresh else "waiting")
        stopped = bool(fresh and self.still_since is not None and
                       now-self.still_since >= self.STILL_SECONDS)
        dx, dy, dh = relative_pose(self.pose, self.origin)
        return {"x": self.pose[0], "y": self.pose[1], "heading_deg": math.degrees(self.pose[2]),
                "path_m": self.path, "displacement_m": math.hypot(dx, dy),
                "relative": [dx, dy, math.degrees(dh)], "origin": list(self.origin[:2]) + [math.degrees(self.origin[2])],
                "state": state, "reason": self.reason, "stationary": stopped,
                "reference": self.reference, "revision": self.revision,
                "stamp_ns": self.last_stamp, "accepted": self.accepted,
                "arrived": self.last_arrival, "age_s": max(0., now-self.last_arrival) if self.last_arrival is not None else None,
                "ignored": self.ignored, "errors": self.errors}

    def set_origin(self, x, y, heading_deg, now, zero=False):
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                   for v in (x, y, heading_deg)):
            return False, "Начальная поза должна содержать конечные числа"
        if not self.snapshot(now)["stationary"] or self.previous is None:
            return False, "Нужны свежие энкодеры и неподвижность не менее 0.5 с"
        self.pose = (float(x), float(y), normalize(math.radians(heading_deg)))
        self.origin, self.path = self.pose, 0.0
        self.needs_reset = False
        self.reason = "Новый отсчёт установлен; углы колёс зафиксированы"
        self.reference = ("Сброс: (0, 0, 0°); ось X направлена вдоль текущего робота" if zero else
                          "Заданная начальная поза: ({:.3f}, {:.3f}, {:.1f}°)".format(x, y, heading_deg))
        self.revision += 1
        return True, self.reference


class RelativeComparison:
    """Timestamp-paired comparison only; never writes into EncoderOdometry."""
    TOLERANCE_NS = 50000000

    def __init__(self):
        self.reset()

    def reset(self):
        self.buffers = {"encoder": {}, "ros": {}}
        self.origins = None
        self.latest = None
        self.last_pair = -1

    def add(self, source, stamp_ns, pose, now):
        if stamp_ns <= 0 or not all(v is not None and math.isfinite(v) for v in pose):
            return
        own = self.buffers[source]
        own[stamp_ns] = tuple(pose)
        while len(own) > 100:
            del own[min(own)]
        other_source = "ros" if source == "encoder" else "encoder"
        other = self.buffers[other_source]
        if not other:
            return
        match = min(other, key=lambda t: abs(t-stamp_ns))
        pair_stamp = min(match, stamp_ns)
        if abs(match-stamp_ns) > self.TOLERANCE_NS or pair_stamp <= self.last_pair:
            return
        poses = {source: tuple(pose), other_source: other[match]}
        if self.origins is None:
            self.origins = poses
        relative = {key: relative_pose(value, self.origins[key]) for key, value in poses.items()}
        encoder, ros = relative["encoder"], relative["ros"]
        delta = (encoder[0]-ros[0], encoder[1]-ros[1], normalize(encoder[2]-ros[2]))
        self.latest = {key: [v[0], v[1], math.degrees(v[2])] for key,v in relative.items()}
        self.latest.update({"difference": [delta[0], delta[1], math.degrees(delta[2])],
                            "stamp_skew_ms": abs(match-stamp_ns)/1e6, "arrived": now})
        self.last_pair = pair_stamp

    def snapshot(self, now):
        if self.latest is None:
            return {"state": "waiting"}
        return dict(self.latest, state="active" if now-self.latest["arrived"] <= 0.6 else "stale")
