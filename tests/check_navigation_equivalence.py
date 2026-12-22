"""Compare optimized math/rendering against the archived pre-optimization source."""
import json,pathlib,types,zipfile
import numpy as np
from robot_panel import lane_detection as current, perspective_correction as perspective
from test_panel_lane_detection import road
root=pathlib.Path(__file__).resolve().parents[1]
archive=zipfile.ZipFile(root/'evidence/navigation_stability/baseline_sources.zip')
def old_module(filename):
    name=next(n for n in archive.namelist() if n.endswith('/'+filename))
    module=types.ModuleType('robot_panel.baseline_'+filename[:-3]);module.__package__='robot_panel'
    module.__file__=str(root/'apps/robot_panel'/filename)
    exec(compile(archive.read(name),name,'exec'),module.__dict__)
    return module
old=old_module('lane_detection.py'); old_p=old_module('perspective_correction.py')
checks=0;rng=np.random.RandomState(42)
for width,height in [(320,240),(640,480)]:
 for curved in [False,True]:
  for left,right in [(True,True),(False,True),(True,False),(False,False)]:
   rgb=road(width,height,left,right,curved)
   # Include broken, noisy and even-width supports to check exact row medians.
   for noise in [False,True]:
    image=rgb.copy()
    if noise:
     image[90:100]=0; yy=rng.randint(0,height,100);xx=rng.randint(0,width,100);image[yy,xx]=(255,255,0)
    mask=np.ones((height,width),bool);mask[:20,:20]=False
    a=old.LaneDetector().detect(image,'line','bev',mask);b=current.LaneDetector().detect(image,'line','bev',mask)
    assert a.result==b.result
    assert np.array_equal(old.draw_lane_overlay(image,a,True),current.draw_lane_overlay(image,b,True))
    assert np.array_equal(old_p.mark_unavailable(image,mask),perspective.mark_unavailable(image,mask))
    checks+=3
data=dict(success=True,exact_comparisons=checks,scope='Same measured rows, coefficients, Q, geometry and pixel-exact overlays; straight/curved/noisy/missing boundaries')
(root/'evidence/navigation_stability/equivalence.json').write_text(json.dumps(data,indent=2));print(data)
