"""Test-only delayed delivery to this panel; never publishes or changes global /clock."""
import collections
import threading
import time

import rospy
from rosgraph_msgs.msg import Clock


class ClockDelayRelay:
    def __init__(self, bridge):
        self.bridge = bridge
        self.lock = threading.RLock()
        self.delivery_lock = threading.RLock()
        self.delay = 0.0
        self.queue = collections.deque(maxlen=2000)
        self.latest = None
        self.last_delivered = None
        old = next(s for s in bridge._subscribers if s.resolved_name == "/clock")
        old.unregister()
        self.subscriber = rospy.Subscriber("/clock", Clock, self.receive,
            queue_size=1, buff_size=1024, tcp_nodelay=True)
        bridge._subscribers[bridge._subscribers.index(old)] = self.subscriber

    def deliver(self, message):
        with self.delivery_lock:
            stamp = message.clock.to_nsec()
            if self.last_delivered is not None and stamp <= self.last_delivered:
                return
            self.last_delivered = stamp
            self.bridge._clock(message)

    def receive(self, message):
        with self.lock:
            self.latest = message
            delay = self.delay
            if delay:
                self.queue.append((time.monotonic()+delay, message))
                return
        self.deliver(message)

    def set_delay(self, seconds):
        with self.lock:
            self.delay = seconds
            if seconds == 0:
                self.queue.clear()
                latest = self.latest
            else:
                latest = None
        if latest is not None:
            self.deliver(latest)

    def flush(self):
        latest = None
        now = time.monotonic()
        with self.lock:
            while self.queue and self.queue[0][0] <= now:
                latest = self.queue.popleft()[1]
        if latest is not None:
            self.deliver(latest)
