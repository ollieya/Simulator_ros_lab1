from pathlib import Path

CHECK_ICON = (Path(__file__).parent / 'assets' / 'check.svg').as_posix()

STYLE = """
QMainWindow, QDialog, QWidget#Root { background: #181a1d; color: #e7e8ea; }
QWidget { color: #e7e8ea; font-family: 'DejaVu Sans'; font-size: 12px; }
QScrollArea, QScrollArea > QWidget > QWidget { background: #181a1d; border: 0; }
QFrame#Card { background: #222529; border: 1px solid #35393e; border-radius: 4px; }
QLabel#Eyebrow { color: #64dec5; font-size: 10px; font-weight: 700; }
QLabel#Title { font-size: 21px; font-weight: 600; }
QLabel#Subtitle, QLabel#Muted { color: #a4aab3; }
QLabel#Section { font-size: 14px; font-weight: 700; }
QLabel#Value { font-family: 'DejaVu Sans Mono'; font-size: 23px; font-weight: 700; color: #edf6ff; }
QLabel#Unit { color: #a4aab3; font-size: 11px; }
QLabel#Video { background: #080e17; border-radius: 4px; }
QLabel#Badge { background: #222529; border-radius: 4px; padding: 4px 6px; color: #a7b9d0; }
QPushButton { background: #30343a; border: 1px solid #4a5058; border-radius: 4px; padding: 7px; }
QPushButton:disabled { background: #25282d; color: #8b929c; border-color: #383d44; }
QPushButton:pressed { background: #202a35; border-color: #79baff; }
QPushButton:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border: 2px solid #79baff; }
QPushButton:hover { background: #41474f; border-color: #6b91b8; }
QPushButton:checked { background: #17483f; color: #a2ffe8; border: 1px solid #58cdb0; }
QPushButton:checked:disabled { background: #1b3034; color: #708a91; border-color: #3c515a; }
QPushButton#Emergency { background: #ad2d44; color: white; font-weight: 700; border: 1px solid #ff7a8f; }
QPushButton#Emergency:hover { background: #d13b55; }
QComboBox { background: #30343a; color: #f1f6ff; border: 1px solid #555d67; border-radius: 4px; padding: 6px; }
QComboBox QAbstractItemView { background: #1a2a3e; color: #eef6ff; selection-background-color: #285d57; }
QDoubleSpinBox, QSpinBox { background: #0e1827; color: #edf6ff; border: 1px solid #555d67; border-radius: 5px; padding: 6px; }
QCheckBox { spacing: 9px; padding: 4px 0; }
QCheckBox::indicator { width: 20px; height: 20px; border: 2px solid #aeb8c4; border-radius: 3px; background: #181a1d; }
QCheckBox::indicator:hover { border-color: #a7d3ff; background: #303943; }
QCheckBox::indicator:checked { background: #80c4ff; border-color: #b7dfff; image: url(CHECK_ICON_PATH); }
QCheckBox::indicator:checked:hover { background: #a7d6ff; }
QCheckBox:focus { background: #303943; border-radius: 3px; }
QCheckBox:disabled { color: #8b929c; }
QCheckBox::indicator:disabled { border-color: #646d78; background: #292d33; }
QCheckBox::indicator:checked:disabled { image: url(CHECK_ICON_PATH); background: #8c9dad; border-color: #aab4be; }
QPlainTextEdit { background: #0e1725; color: #afc0d5; border: 0; border-radius: 4px;
 font-family: 'DejaVu Sans Mono'; font-size: 10px; padding: 8px; }
QScrollBar:vertical { background: #1d2024; width: 9px; margin: 2px; }
QScrollBar::handle:vertical { background: #515862; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QToolButton#SectionToggle { background: #24272b; color: #d8dbe0; border: 1px solid #3b4047; border-radius: 3px; padding: 9px; text-align: left; font-weight: 600; }
QToolButton#SectionToggle:hover { background: #32373d; }
QToolButton#SectionToggle:checked { background: #30363e; border-left: 3px solid #80c4ff; }
QToolButton#SectionToggle:focus { border: 2px solid #79baff; }
QToolTip { background: #203147; color: #eff5ff; border: 1px solid #4b6381; }
""".replace('CHECK_ICON_PATH', CHECK_ICON)
