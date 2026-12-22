import signal
import sys
import argparse

from PyQt5.QtWidgets import QApplication

from .window import PanelWindow
from .control import ControlConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-config", help="Path to the JSON speed and watchdog configuration")
    args = parser.parse_args()
    application = QApplication(sys.argv)
    application.setApplicationName("TurtleBot3 Panel")
    window = PanelWindow(control_config=ControlConfig.load(args.control_config))
    signal.signal(signal.SIGINT, lambda *_: window.close())
    signal.signal(signal.SIGTERM, lambda *_: window.close())
    window.show()
    return application.exec_()


if __name__ == "__main__":
    sys.exit(main())
