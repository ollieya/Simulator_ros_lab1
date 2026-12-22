"""Optional evidence destination for repeat runs; old evidence is retained."""
import os,pathlib
def evidence_dir(root,name):
    path=pathlib.Path(os.environ.get('ROS_LAB_EVIDENCE_ROOT',str(root/'evidence')))/name
    path.mkdir(parents=True,exist_ok=True)
    return path
