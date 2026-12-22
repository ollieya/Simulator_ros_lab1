"""Run an existing Qt test with lightweight wall-time tracing enabled."""
import atexit
from collections import deque
from functools import wraps
import json
from pathlib import Path
import runpy
import sys
import time

from robot_panel.camera_pipeline import CameraPipeline
from robot_panel.ros_bridge import RosBridge
from robot_panel.window import PanelWindow


def main():
    output = Path(sys.argv[1])
    script = Path(sys.argv[2]).resolve()
    sys.argv = sys.argv[2:]
    sys.path.insert(0, str(script.parent))
    events = deque(maxlen=12000)

    def instrument(owner, method, name):
        original = getattr(owner, method)

        @wraps(original)
        def timed(self, *args, **kwargs):
            before = time.monotonic()
            try:
                return original(self, *args, **kwargs)
            finally:
                events.append([name, before, time.monotonic(), args[0] if name=='camera' else None])

        setattr(owner, method, timed)

    instrument(CameraPipeline, 'process', 'camera')
    instrument(RosBridge, '_update_navigation_command', 'decision')
    instrument(PanelWindow, 'refresh', 'qt_refresh')

    @atexit.register
    def save():
        with output.open('w') as stream:
            for event in events:
                print(json.dumps(event), file=stream)

    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
