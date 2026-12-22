"""Offline layout check; no ROS publishers or simulator required."""
from pathlib import Path
from PyQt5.QtWidgets import QApplication, QLabel
from robot_panel.window import PanelWindow

app = QApplication([])
window = PanelWindow(start_ros=False)
out = Path('evidence/panel_redesign')
out.mkdir(parents=True, exist_ok=True)
for width, height in ((1360, 900), (1000, 760), (900, 680)):
    window.resize(width, height)
    window.show()
    app.processEvents()
    assert window.windowTitle() == 'Панель приборов'
    assert window.estop_button.isVisible()
    assert not window.sections['images'].content.isVisible()
    section = window.sections['encoder']
    section.toggle.click()
    app.processEvents()
    assert section.content.isVisible()
    section.toggle.click()
    app.processEvents()
    assert window.scroll.horizontalScrollBar().maximum() == 0
    assert window.motion_body.width() <= window.motion_scroll.viewport().width()
    controls_position = window.sections['controls'].mapTo(window, window.sections['controls'].rect().topLeft())
    window.scroll.verticalScrollBar().setValue(window.scroll.verticalScrollBar().maximum())
    app.processEvents()
    assert window.sections['controls'].mapTo(window, window.sections['controls'].rect().topLeft()) == controls_position
    assert window.estop_button.isVisible()
    window.scroll.verticalScrollBar().setValue(0)
    app.processEvents()
    window.grab().save(str(out / f'panel_{width}.png'))
window.close()
print('Layout checks passed at 1360, 1000 and 900 pixels; controls stay in place during task scrolling')
