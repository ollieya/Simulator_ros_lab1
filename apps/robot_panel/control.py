"""Thread-safe manual command states. No kinematic odometry calculation."""
import json
import math
import pathlib
import threading
import time
from dataclasses import dataclass

BURGER_MAX_LINEAR = 0.22
BURGER_MAX_ANGULAR = 2.84
WHEEL_HALF_SEPARATION = 0.08


@dataclass(frozen=True)
class ControlConfig:
    linear_speed_m_s: float = 0.04
    angular_speed_rad_s: float = 0.20
    publish_hz: float = 10.0
    clock_timeout_s: float = 0.35
    odometry_timeout_s: float = 0.60
    gui_timeout_s: float = 0.75

    def __post_init__(self):
        bounds = {"linear_speed_m_s": (0, BURGER_MAX_LINEAR),
                  "angular_speed_rad_s": (0, BURGER_MAX_ANGULAR), "publish_hz": (5, 20),
                  "clock_timeout_s": (0.15, 0.5), "odometry_timeout_s": (0.2, 1.0),
                  "gui_timeout_s": (0.3, 1.0)}
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError("{} must be a finite number".format(name))
            if not low <= value <= high:
                raise ValueError("{} must be within [{}, {}]".format(name, low, high))

    @classmethod
    def load(cls, path=None):
        path = pathlib.Path(path) if path else pathlib.Path(__file__).resolve().parents[2] / "config/panel_control.json"
        return cls(**json.loads(path.read_text()))


class ManualControl:
    def __init__(self, config):
        self.config = config
        self.lock = threading.RLock()
        self.mode = "manual"
        self.motion = "stop"
        self.turn = "straight"
        self.estop = False
        self.ready = False
        self.reason = "Ожидание ROS и времени симуляции"
        self.automatic = (0.0, 0.0)
        self.automatic_until = 0.0
        self.automatic_authorized = False

    def reset(self):
        self.motion, self.turn = "stop", "straight"
        self.automatic = (0.0, 0.0)
        self.automatic_until = 0.0
        self.automatic_authorized = False

    def set_automatic(self, linear, angular, expires):
        with self.lock:
            if (self.mode != 'autonomous' or self.estop or not self.ready or
                    not all(math.isfinite(v) for v in (linear, angular, expires)) or
                    not 0 <= linear <= .04 or abs(angular) > .3 or expires <= time.monotonic()):
                self.automatic = (0.0, 0.0)
                self.automatic_authorized = False
                return False
            self.automatic = (linear, angular)
            self.automatic_until = expires
            self.automatic_authorized = True
            return True

    def set_ready(self, ready, reason="Готово"):
        with self.lock:
            self.ready, self.reason = bool(ready), reason
            if not ready:
                self.reset()

    def select_motion(self, state):
        if state not in ("forward", "stop", "backward"):
            raise ValueError(state)
        with self.lock:
            if state != "stop" and not self.enabled:
                return False
            self.motion = state
            return True

    def select_turn(self, state):
        if state not in ("left", "straight", "right"):
            raise ValueError(state)
        with self.lock:
            if state != "straight" and not self.enabled:
                return False
            self.turn = state
            return True

    def set_mode(self, mode):
        if mode not in ("manual", "autonomous"):
            raise ValueError(mode)
        with self.lock:
            self.mode = mode
            self.reset()

    def emergency_stop(self):
        with self.lock:
            self.estop = True
            self.reset()

    def release_estop(self):
        with self.lock:
            self.reset()
            self.estop = False

    @property
    def enabled(self):
        return self.ready and self.mode == "manual" and not self.estop

    def command(self):
        with self.lock:
            if self.mode == 'autonomous':
                if not self.ready or self.estop or not self.automatic_authorized or time.monotonic() >= self.automatic_until:
                    return 0.0, 0.0
                return self.automatic
            if not self.enabled:
                return 0.0, 0.0
            linear = {"forward": 1, "stop": 0, "backward": -1}[self.motion] * self.config.linear_speed_m_s
            angular = {"left": 1, "straight": 0, "right": -1}[self.turn] * self.config.angular_speed_rad_s
            # Bound wheel rim speeds as well as each individual component when combined.
            rim_speed = abs(linear) + WHEEL_HALF_SEPARATION * abs(angular)
            scale = min(1.0, BURGER_MAX_LINEAR/rim_speed) if rim_speed else 1.0
            return linear*scale, angular*scale

    def snapshot(self):
        with self.lock:
            linear, angular = self.command()
            return {"mode": self.mode, "motion": self.motion, "turn": self.turn,
                    "estop": self.estop, "ready": self.ready, "enabled": self.enabled,
                    "reason": self.reason, "linear": linear, "angular": angular}
