import unittest
from pathlib import Path
import cv2
from robot_panel.object_detection import ObjectDetector

class ParkingViewTests(unittest.TestCase):
    def test_real_oblique_sign_is_confirmed_without_accepting_plain_blue(self):
        path=Path(__file__).resolve().parents[1]/'evidence/parking_fix/view_0.png'
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        for image, expected in ((rgb,True),(rgb*0+[0,100,200],False)):
            detector=ObjectDetector()
            for i in range(4):
                frame=detector.detect(image.astype('uint8'),1000000000+i*100000000,i*.1,i)
            found=[o for o in frame.result['objects'] if o['type']=='PARKING' and o['validity']!='ambiguous']
            self.assertEqual(bool(found),expected)
