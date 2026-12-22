"""Read-only startup gate for sequential fixture experiments."""
import rospy
rospy.init_node('localization_fixture_startup_gate',anonymous=True)
rospy.wait_for_service('/gazebo/get_model_state',timeout=45)
assert rospy.get_param('/localization_fixture',False) is True
assert rospy.get_param('/use_sim_time',False) is True
