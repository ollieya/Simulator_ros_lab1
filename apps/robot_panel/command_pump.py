"""Wall-clock command publishing, independent of camera conversion and Qt event loop."""
import threading
import time

import rospy
from geometry_msgs.msg import Twist


class CommandPump(threading.Thread):
    def __init__(self, control, gate):
        super().__init__(name="panel-command-pump", daemon=True)
        self.control = control
        self.gate = gate
        self.publisher = rospy.Publisher("/cmd_vel", Twist, queue_size=1, latch=False)
        self.stop_event = threading.Event()
        self.last_publish = None
        self.publish_count = 0
        self._publisher_closed = False

    def zero_now(self):
        # Serialize with regular publishing: an old nonzero snapshot cannot follow this stop.
        with self.control.lock:
            if self._publisher_closed:
                return False
            try:
                self.publisher.publish(Twist())
            except rospy.ROSException:
                self._publisher_closed = True
                return False
            self.last_publish = (time.monotonic(), 0.0, 0.0)
            self.publish_count += 1
            return True

    def stop(self):
        with self.control.lock:
            self.control.set_ready(False, "Панель закрывается")
            if self.stop_event.is_set():
                return
            try:
                self.zero_now()
            except rospy.ROSException:
                pass
            finally:
                self.stop_event.set()

    def run(self):
        period = 1.0/self.control.config.publish_hz
        deadline = time.monotonic()
        try:
            while not self.stop_event.is_set() and not rospy.is_shutdown():
                ready, reason = self.gate(self.publisher.get_num_connections())
                with self.control.lock:
                    self.control.set_ready(ready, reason)
                    linear, angular = self.control.command()
                    message = Twist()
                    message.linear.x, message.angular.z = linear, angular
                    self.publisher.publish(message)
                    self.last_publish = (time.monotonic(), linear, angular)
                    self.publish_count += 1
                deadline += period
                self.stop_event.wait(max(0, deadline-time.monotonic()))
                if time.monotonic()-deadline > period:
                    deadline = time.monotonic()
        except Exception:
            self.control.set_ready(False, "Ошибка публикации /cmd_vel")
        finally:
            self.control.set_ready(False, "Издатель остановлен")
            # A short wall-time zero burst lets the last zero reach the subscriber before unregister.
            for _ in range(3):
                try:
                    self.zero_now()
                except Exception:
                    break
                time.sleep(0.03)
            with self.control.lock:
                self.publisher.unregister()
                self._publisher_closed = True
