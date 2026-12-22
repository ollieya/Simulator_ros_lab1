"""Offline visual QA of current Qt widgets with unchanged REAL saved run data.

No RosBridge, subscriptions, publisher, synthetic completion or live-state claim.
"""
import json,pathlib,sys
from PyQt5.QtWidgets import QApplication
from robot_panel.mission_controls import MissionCard,MissionMap
from robot_panel.theme import STYLE
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'evidence/autorace_mission'
r=json.loads((OUT/'C_prefix_04_planned_stop/report.json').read_text());d=r['mission_at_stop']
app=QApplication(sys.argv)
app.setStyleSheet(STYLE)
card=MissionCard();card.resize(850,600)
control=dict(ready=True,estop=False,linear=0,angular=0)
card.update_result(d,control,r['final_encoder']);card.show()
view=MissionMap();view.resize(940,720);view.data=d;view.show();app.processEvents()
card.grab().save(str(OUT/'saved_run_mission_card.png'));view.grab().save(str(OUT/'saved_run_mission_map.png'))
(OUT/'saved_ui_provenance.json').write_text(json.dumps(dict(source='C_prefix_04_planned_stop/report.json',field='mission_at_stop',
    purpose='Current Qt visual QA using unmodified recorded real run data; not a new live run',synthetic_finish=False),indent=2)+'\n')
card.close();view.close()
