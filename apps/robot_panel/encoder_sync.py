"""Bounded arrival-time synchronization before independent wheel integration.

Call under the bridge estimator mutex. No ROS, Qt, odom or world-pose dependency.
"""
import collections
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EncoderSyncConfig:
    wait_seconds: float = .45
    max_messages: int = 32

    def __post_init__(self):
        if (isinstance(self.wait_seconds, bool) or not isinstance(self.wait_seconds, (int, float))
                or not math.isfinite(self.wait_seconds) or not .01 <= self.wait_seconds <= .5):
            raise ValueError("wait_seconds must be within 0.01…0.5 wall seconds")
        if type(self.max_messages) is not int or not 1 <= self.max_messages <= 256:
            raise ValueError("max_messages must be within 1…256")


@dataclass(frozen=True)
class WheelSample:
    stamp_ns: int
    names: tuple
    positions: tuple
    arrived: float


class EncoderSynchronizer:
    def __init__(self, estimator, config=None):
        self.estimator = estimator
        self.config = config or EncoderSyncConfig()
        self.clock_ns = None
        self.clock_arrived = None
        self.last_dispatched = None
        self.pending = {}
        self.received = self.dispatched = self.ignored = self.buffered = 0
        self.dropped = self.timeouts = self.overflows = self.epochs = 0
        self.max_depth = 0
        self.max_wait = 0.0
        self.recent_waits = collections.deque(maxlen=80)

    def _break(self, reason, extra_dropped=0):
        self.dropped += len(self.pending)+extra_dropped
        self.pending.clear()
        self.estimator.fault(reason)
        # Break the wheel baseline too; later data cannot integrate across a lost interval.
        self.estimator.previous = None

    def expire(self, now):
        if self.pending and now-min(s.arrived for s in self.pending.values()) >= self.config.wait_seconds:
            self.timeouts += 1
            self._break("Истекло время ожидания подтверждения /clock")
            return True
        return False

    def on_clock(self, stamp_ns, arrived):
        if type(stamp_ns) is not int or stamp_ns < 0:
            self._break("Неверная метка /clock")
            return [], False
        rewind = self.clock_ns is not None and stamp_ns < self.clock_ns
        if rewind:
            self.dropped += len(self.pending)
            self.pending.clear()
            self.last_dispatched = None
            self.epochs += 1
            self.estimator.clock_reset()
        self.clock_ns, self.clock_arrived = stamp_ns, arrived
        return self._drain(arrived), rewind

    def submit(self, names, positions, stamp_ns, arrived):
        self.received += 1
        self.expire(arrived)
        if type(stamp_ns) is not int or stamp_ns <= 0:
            self._break("Неверная временная метка энкодеров", 1)
            return []
        if ((self.last_dispatched is not None and stamp_ns <= self.last_dispatched)
                or stamp_ns in self.pending):
            self.ignored += 1
            return []
        # Test actual lateness at arrival, not against a clock that advanced while waiting.
        if self.clock_ns is not None and self.clock_ns-stamp_ns > int(self.estimator.FRESH_SECONDS*1e9):
            self._break("Метка энкодеров устарела относительно /clock при получении", 1)
            return []
        if len(self.pending) >= self.config.max_messages:
            self.overflows += 1
            self._break("Переполнен буфер ожидания энкодеров", 1)
            return []
        try:
            sample = WheelSample(stamp_ns, tuple(names), tuple(positions), arrived)
        except TypeError:
            self._break("Неверные массивы энкодеров", 1)
            return []
        self.pending[stamp_ns] = sample
        self.max_depth = max(self.max_depth, len(self.pending))
        if self.clock_ns is None or stamp_ns > self.clock_ns:
            self.buffered += 1
        return self._drain(arrived)

    def _drain(self, now):
        self.expire(now)
        if self.clock_ns is None:
            return []
        poses = []
        for stamp in sorted(self.pending):
            if stamp > self.clock_ns:
                break
            sample = self.pending.pop(stamp)
            if self.last_dispatched is not None and stamp <= self.last_dispatched:
                self.ignored += 1
                continue
            waited = max(0, now-sample.arrived)
            self.max_wait = max(self.max_wait, waited)
            if waited > .001:
                self.recent_waits.append({"stamp_ns": stamp, "arrival_wall": sample.arrived,
                    "processed_wall": now, "confirmed_clock_ns": self.clock_ns, "wait_s": waited})
            # Clock confirmation and lateness-at-arrival were validated above. Keep the
            # original arrivals for gap detection, monotonized only for stamp-reordered
            # samples; processing time must not disguise a genuine delivery interruption.
            arrival = max(sample.arrived, self.estimator.last_arrival or sample.arrived)
            pose = self.estimator.update(sample.names, sample.positions, stamp, arrival)
            self.last_dispatched = stamp
            self.dispatched += 1
            if pose is not None:
                poses.append((stamp, pose, now))
        return poses

    def snapshot(self, now):
        return {"state": "waiting_clock" if self.pending else "ready",
                "pending": len(self.pending), "oldest_wait_s": max(
                    (now-s.arrived for s in self.pending.values()), default=0),
                "wait_limit_s": self.config.wait_seconds, "capacity": self.config.max_messages,
                "received": self.received, "dispatched": self.dispatched, "ignored": self.ignored,
                "buffered": self.buffered, "dropped": self.dropped, "max_depth": self.max_depth,
                "max_wait_s": self.max_wait, "timeouts": self.timeouts, "overflows": self.overflows,
                "epochs": self.epochs, "clock_ns": self.clock_ns}
