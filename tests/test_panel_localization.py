"""Reference SE(2) math, timestamp alignment, observability and rejection cases."""
import ast,copy,json,math,pathlib,tempfile,unittest
import cv2
import numpy as np
from robot_panel.landmark_localization import LandmarkMap,LandmarkLocalizer,compose,inverse,angle,rotate,polar,rigid_fit,DEFAULT_MAP
from robot_panel.marking_localization import teaching_marking_pose
from robot_panel.perspective_correction import PerspectiveCalibrations

def config(two=False):
 d=json.loads(DEFAULT_MAP.read_text());d['map_id']='unit-reference';d['initial_pose_m_rad']=[.10,-.06,0.]
 d['landmarks']=[];d['zones']=[]
 for i,kind in enumerate(('STOP','PARKING','TUNNEL')):
  x=2*i;lm=dict(id=kind.lower(),type=kind,zone='z'+str(i+1),static_confirmed=True,position_xy_m=[x+.75,0],size_m=[.12,.025,.25],orientation_rad=math.pi/2,
   faces=[dict(id='front',point_xyz_m=[x+.75,0,.13],normal_xy=[-1,0])],distance_range_m=[.49,1.04],max_bearing_deg=35,max_view_angle_deg=45,minimum_quality=.72,frame='map')
  d['landmarks'].append(lm);d['zones'].append(dict(id=lm['zone'],bounds_xy_m=[x-.4,-.4,x+.4,.4],landmarks=[lm['id']]))
 if two:
  d['landmarks'][0]['position_xy_m'][1]=-.25;d['landmarks'][0]['faces'][0]['point_xyz_m'][1]=-.25
  lm=copy.deepcopy(d['landmarks'][1]);lm.update(id='pair',zone='z1',position_xy_m=[.75,.25]);lm['faces'][0]['point_xyz_m']=[.75,.25,.13]
  d['landmarks'].append(lm);d['zones'][0]['landmarks'].append('pair')
 return d
def object_for(lm,true_pose=(0,0,0),stamp=1_000_000_000):
 p=rotate(-true_pose[2],np.array(lm['faces'][0]['point_xyz_m'][:2])-np.array(true_pose[:2]));r,b=polar(p)
 return dict(type=lm['type'],validity='detected',navigation_usable=True,consecutive_frames=3,quality=.9,distance_m=r,bearing_deg=math.degrees(b),
  distance_uncertainty_m=.03,position_base_link_m=p.tolist(),stamp_ns=stamp,source_version=stamp,distance_method='inverse_lens_vertical_extent')
def feed(c,t,objects=None,raw=(0,0,0),revision=0,stamp=None):
 ns=round(t*1e9);c.add_odometry(ns,raw,revision);obs=dict(stamp_ns=ns if stamp is None else stamp,arrived=t,source_version=ns,objects=objects or [],source='/camera/image',calibration_id='gazebo-custom-tan-urdf-v1')
 return c.update(obs,dict(state='active',age_s=0.,revision=revision),t,ns)
def observation(c,t,true=(0,0,0),both=False):
 ns=round(t*1e9);lms=[c.map.data['landmarks'][0]]+([c.map.data['landmarks'][-1]] if both else [])
 return [object_for(l,true,ns) for l in lms]
def correct(c,true=(0,0,0),both=False):
 result=None
 for t in (1.,1.2,1.4):result=feed(c,t,observation(c,t,true,both))
 return result

class LocalizationTests(unittest.TestCase):
 def test_teaching_markings_correct_the_observable_coordinates_on_gazebo_frames(self):
  calibration=PerspectiveCalibrations().get('line')
  images=DEFAULT_MAP.parents[1]/'evidence/teaching_track/survey-parking'
  for file,truth,crossing in (('parking_view_2_line.png',(.86,.82,math.pi/2),None),
                             ('bay_1_line.png',(.86,1.45,math.pi/2),2.16),
                             ('bay_2_line.png',(.86,2.22,math.pi/2),2.92)):
   with self.subTest(file=file):
    rgb=cv2.cvtColor(cv2.imread(str(images/file)),cv2.COLOR_BGR2RGB)
    bev,valid=calibration.warp(rgb)
    predicted=(truth[0]+.04,truth[1]-.045,truth[2]+.07)
    estimate=teaching_marking_pose(bev,valid,calibration,predicted,.68,crossing)
    self.assertIsNotNone(estimate)
    np.testing.assert_allclose(estimate[0],truth[0],atol=.018)
    np.testing.assert_allclose(estimate[1],predicted[1] if crossing is None else truth[1],atol=.018)
    np.testing.assert_allclose(estimate[2],truth[2],atol=.04)
    self.assertIsNone(teaching_marking_pose(bev,np.zeros_like(valid),calibration,predicted,.68,crossing))

    localizer=LandmarkLocalizer(teaching=True)
    localizer.configure(True,predicted)
    encoder=dict(state='active',age_s=0.,revision=0)
    ground=(bev,valid,calibration)
    for ns in (1_000_000_000,1_200_000_000,1_400_000_000):
     localizer.add_odometry(ns,(0,0,0),0)
     frame=dict(source='/camera_line/image',calibration_id=calibration.identifier,
                stamp_ns=ns,source_version=ns,arrived=ns/1e9,ground=ground)
     result=localizer.update({},encoder,ns/1e9,ns,frame)
     localizer.update({},encoder,ns/1e9+.01,ns,frame)
    self.assertEqual(result['state'],'CORRECTED')
    self.assertEqual(result['success_count'],1)
    self.assertNotEqual(result['corrected_pose'][0],predicted[0])
    if crossing is None:
     self.assertAlmostEqual(result['corrected_pose'][1],predicted[1])
     self.assertEqual(result['last_correction']['observed_axes'],['X','θ'])
    else:
     self.assertNotEqual(result['corrected_pose'][1],predicted[1])
     self.assertEqual(result['last_correction']['observed_axes'],['X','Y','θ'])

 def localizer(self,data=None):
  c=LandmarkLocalizer(LandmarkMap(data or config()));c.configure(True);return c
 def test_transform_inverse_roundtrip_and_angle_wrap(self):
  a=(1.,-2.,3.1);b=(.7,.2,.3);np.testing.assert_allclose(compose(inverse(a),compose(a,b)),b,atol=1e-12)
  self.assertAlmostEqual(angle(2*math.pi+.2),.2)
 def test_polar_and_base_world_coordinates(self):
  r,b=polar((3,4));self.assertEqual(r,5);self.assertAlmostEqual(b,math.atan2(4,3))
  np.testing.assert_allclose(compose((1,2,math.pi/2),(1,0,0))[:2],[1,3])
 def test_single_landmark_improves_position_preserves_heading(self):
  d=config();d['initial_pose_m_rad'][2]=.05;c=self.localizer(d);r=correct(c)
  self.assertEqual(r['state'],'CORRECTED');self.assertLess(math.hypot(*r['corrected_pose'][:2]),math.hypot(.10,.06))
  self.assertAlmostEqual(r['corrected_pose'][2],.05);self.assertFalse(r['heading_observed']);self.assertLessEqual(np.linalg.norm(r['applied_delta'][:2]),.04000001)
 def test_two_independent_landmarks_improve_heading(self):
  d=config(True);d['initial_pose_m_rad'][2]=math.radians(6);c=self.localizer(d);r=correct(c,both=True)
  self.assertEqual(r['state'],'CORRECTED');self.assertTrue(r['heading_observed']);self.assertLess(abs(r['corrected_pose'][2]),math.radians(6))
  self.assertLessEqual(abs(r['applied_delta'][2]),math.radians(1.50001))
 def test_reference_rigid_fit(self):
  local=[[.6,-.25],[.8,.3],[1.,0]];truth=(1,-2,.4);world=[compose(truth,(*p,0))[:2] for p in local]
  np.testing.assert_allclose(rigid_fit(local,world),truth,atol=1e-12)
 def test_coincident_points_cannot_determine_heading(self):
  with self.assertRaises(ValueError):rigid_fit([[1,0],[1,0]],[[2,0],[2,0]])
 def test_three_distinct_zones(self):
  for i in range(3):
   d=config();d['initial_pose_m_rad']=[2*i+.1,-.06,0];c=self.localizer(d)
   for t in (1.,1.2,1.4):r=feed(c,t,[object_for(d['landmarks'][i],(2*i,0,0),round(t*1e9))])
   self.assertEqual(r['state'],'CORRECTED');self.assertEqual(r['zone'],'z'+str(i+1))
 def test_ambiguous_duplicate_landmarks_rejected(self):
  d=config();lm=copy.deepcopy(d['landmarks'][0]);lm['id']='duplicate';d['landmarks'].append(lm);d['zones'][0]['landmarks'].append('duplicate')
  c=self.localizer(d);r=correct(c);self.assertEqual(r['state'],'AMBIGUOUS');self.assertEqual(c.success_count,0)
 def test_same_frame_cannot_accumulate_confirmation(self):
  c=self.localizer();obs=observation(c,1.)
  for _ in range(20):r=feed(c,1.,obs)
  self.assertEqual(c.success_count,0);self.assertEqual(r['confirmation_count'],1)
 def test_repeated_success_does_not_update_again(self):
  c=self.localizer();correct(c);count=c.success_count
  for _ in range(10):feed(c,1.4,observation(c,1.4))
  self.assertEqual(c.success_count,count)
 def test_three_spaced_frames_required(self):
  c=self.localizer()
  for t in (1,1.01,1.02):r=feed(c,t,observation(c,t))
  self.assertEqual(c.success_count,0)
 def test_invalid_and_stale_ros_stamps(self):
  for stamp in (None,-1,0,False,100_000_000,5_000_000_000):
   c=self.localizer();r=feed(c,1.,observation(c,1.),stamp=stamp if stamp is not None else -1)
   self.assertEqual(r['state'],'STALE');self.assertEqual(c.success_count,0)
 def test_stale_arrival(self):
  c=self.localizer();feed(c,1.);obs=dict(stamp_ns=1_000_000_000,arrived=0.,source_version=1,objects=observation(c,1.))
  self.assertEqual(c.update(obs,dict(state='active',age_s=0,revision=0),1.,1_000_000_000)['state'],'STALE')
 def test_invalid_geometry_negative_range_and_bad_polar(self):
  for field,value in [('distance_m',-.75),('distance_m',float('nan')),('bearing_deg',80.),('position_base_link_m',[float('inf'),0]),('distance_uncertainty_m',0.)]:
   c=self.localizer();objects=observation(c,1.);objects[0][field]=value;r=feed(c,1.,objects)
   self.assertEqual(r['state'],'REJECTED');self.assertEqual(c.success_count,0)
 def test_out_of_validated_distance(self):
  c=self.localizer();objects=observation(c,1.);objects[0].update(distance_m=1.2,position_base_link_m=[1.2,0]);r=feed(c,1.,objects)
  self.assertEqual(r['state'],'REJECTED')
 def test_large_jump_outlier(self):
  c=self.localizer();objects=observation(c,1.);objects[0].update(distance_m=.49,position_base_link_m=[0,.49],bearing_deg=90)
  self.assertEqual(feed(c,1.,objects)['state'],'REJECTED');self.assertEqual(c.success_count,0)
 def test_wrong_class_and_unconfirmed_class(self):
  for change in [dict(type='BARRIER'),dict(validity='ambiguous'),dict(navigation_usable=False),dict(consecutive_frames=1),dict(quality=.2)]:
   c=self.localizer();obs=observation(c,1.);obs[0].update(change);self.assertEqual(feed(c,1.,obs)['state'],'REJECTED')
 def test_object_frame_stamp_mismatch(self):
  c=self.localizer();obj=observation(c,1.);obj[0]['stamp_ns']=100
  self.assertEqual(feed(c,1.,obj)['state'],'REJECTED')
 def test_loss_degrades_uncertainty_and_recovery(self):
  c=self.localizer();r=correct(c);sigma=r['position_sigma_m'];count=c.success_count
  r=feed(c,1.6);self.assertEqual(r['state'],'WAITING_FOR_LANDMARK');self.assertGreater(r['position_sigma_m'],sigma)
  for t in (2.,2.2,2.4):r=feed(c,t,observation(c,t))
  self.assertGreater(c.success_count,count)
 def test_reset_revision_requires_explicit_reinitialization(self):
  c=self.localizer();correct(c);r=feed(c,1.6,revision=1)
  self.assertEqual(r['state'],'FAULT');self.assertIsNone(r['corrected_pose'])
  c.configure(True);r=feed(c,1.8,revision=1);self.assertNotEqual(r['state'],'FAULT')
 def test_new_clock_epoch_fault_and_reinitialize(self):
  c=self.localizer();correct(c);r=feed(c,.2)
  self.assertEqual(r['state'],'FAULT');self.assertIsNone(r['corrected_pose']);c.configure(True);r=feed(c,.4);self.assertNotEqual(r['state'],'FAULT')
 def test_no_map_and_corrupt_configuration_nonfatal(self):
  c=LandmarkLocalizer(path='/missing/localization.json');c.configure(True)
  self.assertEqual(c.snapshot()['state'],'FAULT')
  for field,value in [('maximum_update_m',1.),('max_age_s',10.),('gain_max',float('nan')),('confirmation_frames',2)]:
   d=config();d['settings'][field]=value
   with self.assertRaises(ValueError):LandmarkMap(d)
 def test_duplicate_map_id_and_corrupt_face(self):
  d=config();d['landmarks'].append(copy.deepcopy(d['landmarks'][0]))
  with self.assertRaises(ValueError):LandmarkMap(d)
  d=config();d['landmarks'][0]['faces'][0]['normal_xy']=[0,0]
  with self.assertRaises(ValueError):LandmarkMap(d)
 def test_pose_at_image_time_and_propagation(self):
  c=self.localizer()
  for i in range(9):c.add_odometry(1_000_000_000+i*100_000_000,(i*.025,0,0),0)
  for t in (1.,1.2,1.4):
   true=((t-1)*.25,0,0);obs=dict(stamp_ns=round(t*1e9),arrived=1.5,source_version=round(t*1e9),objects=observation(c,t,true),source='/camera/image',calibration_id='gazebo-custom-tan-urdf-v1')
   r=c.update(obs,dict(state='active',age_s=0,revision=0),1.5,1_500_000_000)
  record=r['last_correction'];self.assertAlmostEqual(record['raw_pose'][0],.1)
  self.assertAlmostEqual(r['corrected_pose'][0]-record['after'][0],.1)
 def test_no_extrapolation_and_large_history_gap(self):
  c=self.localizer();c.add_odometry(1_000_000_000,(0,0,0),0);c.add_odometry(2_000_000_000,(0,0,0),0)
  self.assertIsNone(c._pose_at(1_500_000_000));self.assertIsNone(c._pose_at(3_000_000_000))
 def test_raw_history_unchanged_by_correction(self):
  c=self.localizer();r=correct(c);self.assertEqual(r['raw_pose'],[0,0,0]);self.assertTrue(all(p==(0,0,0) for _,p in c.history))
 def test_disabled_does_not_correct(self):
  c=self.localizer();c.configure(False);r=correct(c);self.assertEqual(r['state'],'DISABLED');self.assertEqual(c.success_count,0)
 def test_no_robot_truth_or_command_imports(self):
  path=pathlib.Path(__file__).resolve().parents[1]/'apps/robot_panel/landmark_localization.py';tree=ast.parse(path.read_text())
  names=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]+[a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
  self.assertFalse(any(any(s in (name or '') for s in ('rospy','gazebo','command_pump','tf')) for name in names))
 def test_invalid_calibration_and_nonfinite_quality(self):
  c=self.localizer();objects=observation(c,1.);objects[0]['quality']=float('nan');self.assertEqual(feed(c,1.,objects)['state'],'REJECTED')
  c=self.localizer();c.add_odometry(1_000_000_000,(0,0,0),0)
  obs=dict(stamp_ns=1_000_000_000,arrived=1.,source='/camera/image',calibration_id='unverified',objects=observation(c,1.))
  self.assertEqual(c.update(obs,dict(state='active',age_s=0,revision=0),1.,1_000_000_000)['state'],'REJECTED')
 def test_fixed_light_housing_identity_ignores_colour(self):
  d=config();d['landmarks'][0]['type']='TRAFFIC_LIGHT';c=self.localizer(d)
  for t,colour in [(1.,'red'),(1.2,'yellow'),(1.4,'green')]:
   obj=observation(c,t);obj[0]['state']=colour;r=feed(c,t,obj)
  self.assertEqual(r['state'],'CORRECTED');self.assertEqual(r['landmark_ids'],['stop'])
 def test_poor_pair_geometry_is_rejected(self):
  d=config(True)
  for lm,y in [(d['landmarks'][0],-.02),(d['landmarks'][-1],.02)]:lm['position_xy_m'][1]=y;lm['faces'][0]['point_xyz_m'][1]=y
  c=self.localizer(d);r=correct(c,both=True);self.assertEqual(r['state'],'REJECTED');self.assertEqual(c.success_count,0)
 def test_lost_landmarks_propagate_once_and_history_is_bounded(self):
  c=self.localizer();r=correct(c);before=r['corrected_pose'];r=feed(c,1.6,raw=(.05,0,0))
  self.assertAlmostEqual(r['corrected_pose'][0]-before[0],.05)
  for i in range(700):c.add_odometry(2_000_000_000+i*20_000_000,(0,0,0),0)
  self.assertLessEqual(len(c.history),c.map.data['settings']['max_history']);self.assertLessEqual((c.history[-1][0]-c.history[0][0])*1e-9,3.)
 def test_sdf_include_overrides_root_pose_and_only_static_candidates_are_used(self):
  from scripts.build_landmark_map import build
  d=build();self.assertEqual({x['type'] for x in d['landmarks']},{'PARKING','STOP','TRAFFIC_LIGHT'})
  tunnel=next(x for x in d['survey_excluded'] if x['type']=='TUNNEL')
  self.assertAlmostEqual(tunnel['faces'][0]['point_xyz_m'][2],.125+tunnel['visible_geometry']['local_centre_z_m'])
  self.assertFalse(tunnel['static_confirmed'])
  self.assertTrue(all(x['static_confirmed'] for x in d['landmarks']))
 def test_one_geometric_outlier_cannot_complete_three_frame_confirmation(self):
  c=self.localizer()
  for t in (1.,1.2):feed(c,t,observation(c,t))
  obj=observation(c,1.4);obj[0].update(distance_m=.85,position_base_link_m=[.85,0],bearing_deg=0)
  r=feed(c,1.4,obj);self.assertEqual(c.success_count,0);self.assertEqual(r['state'],'MATCHING')
  self.assertIn('не согласованы',r['reason'])
 def test_string_coordinates_and_wrong_frames_fail_closed(self):
  for field in ('initial','landmark','orientation','zone','frame'):
   d=config()
   if field=='initial':d['initial_pose_m_rad'][0]='bad'
   elif field=='landmark':d['landmarks'][0]['position_xy_m'][0]='bad'
   elif field=='orientation':d['landmarks'][0]['orientation_rad']='bad'
   elif field=='zone':d['zones'][0]['bounds_xy_m'][0]='bad'
   else:d['landmarks'][0]['frame']='base_link'
   with self.assertRaises(ValueError):LandmarkMap(d)
 def test_inconsistent_pair_scale_cannot_claim_heading(self):
  d=config(True);c=self.localizer(d)
  for t in (1.,1.2,1.4):
   obs=observation(c,t,both=True)
   for obj in obs:
    y=-.4 if obj['type']=='STOP' else .4;p=[.75,y];r,b=polar(p);obj.update(position_base_link_m=p,distance_m=r,bearing_deg=math.degrees(b))
   result=feed(c,t,obs)
  self.assertEqual(c.success_count,0);self.assertEqual(result['state'],'REJECTED');self.assertFalse(result['heading_observed'])
