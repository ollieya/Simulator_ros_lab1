import json,csv,sys,numpy as np
from pathlib import Path
for scene in sys.argv[1:]:
 p=Path('evidence/navigation_stability')/scene; d=json.loads((p/'raw.json').read_text()); start=d['start']+5
 print(scene)
 for key in ['front','line']:
  r=[x for x in json.loads((p/'ros.json').read_text()) if x[1]==key and start<x[0]<d['start']+d['duration']]
  a=[x for x in d['arrivals'] if x[1]==key and x[0]>start]
  n=[x for x in csv.DictReader((p/'native.csv').open()) if x['camera']==str(['front','line'].index(key)) and start<float(x['wall'])<d['start']+d['duration']]
  hz=lambda xs:(len(xs)-1)/(xs[-1]-xs[0]) if len(xs)>1 else 0
  print(key,'native Hz',hz([float(x['wall']) for x in n]),'ROS Hz',hz([x[0] for x in r]),'panel Hz',hz([x[0] for x in a]),'ROS callback age s',np.percentile([(x[4]-x[2])*1e-9 for x in r],[50,95]))
  lookup={x[2]:x[0] for x in r}; delays=[(x[0]-lookup[x[2]])*1000 for x in a if x[2] in lookup]
  print('panel-minus-observer ms',np.percentile(delays,[50,95]),'max',max(delays))
  native={int(x['stamp_ns']):float(x['wall']) for x in n}
  print('ROS-minus-native ms',np.percentile([(x[0]-native[x[2]])*1000 for x in r if x[2] in native],[50,95]))
 print('CPU',[(x['name'],x['cpu'],round(x['rss']/1e6)) for x in d['resources'][-5]['processes']])
 print('stages p95',{k:round(v.get('p95',0),1) for k,v in json.loads((p/'summary.json').read_text()).items() if isinstance(v,dict)})
