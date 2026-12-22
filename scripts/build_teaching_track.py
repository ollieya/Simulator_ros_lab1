"""Generate the project-owned Gazebo teaching track and its survey."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
WIDTH, PAINT, RADIUS, FIRST = .36, .012, .60, .26
EAST, WEST, NORTH = FIRST+RADIUS, -4.4, 4.2
START_Y = -.020
CONTROL_Y = .795


def tag(node, key, value=None, **attrs):
    child = ET.SubElement(node, key, attrs)
    if value is not None:
        child.text = value if isinstance(value, str) else ' '.join(map(str, value))
    return child


def model(world, name, pose=(0,0,0,0,0,0)):
    node = tag(world, 'model', name=name)
    tag(node, 'static', 'true')
    tag(node, 'pose', pose)
    return tag(node, 'link', name='body')


def shape(link, name, xyz, dimensions, color, collision=False, yaw=0., cylinder=False):
    for kind in ('visual', 'collision') if collision else ('visual',):
        node = tag(link, kind, name=name)
        tag(node, 'pose', (*xyz,0,0,yaw))
        geometry = tag(node, 'geometry')
        if cylinder:
            tube = tag(geometry, 'cylinder')
            tag(tube, 'radius', str(dimensions[0])); tag(tube, 'length', str(dimensions[1]))
        else:
            tag(tag(geometry, 'box'), 'size', dimensions)
        if kind == 'visual':
            material = tag(node, 'material')
            tag(node, 'cast_shadows', 'false')
            for field in ('ambient','diffuse','emissive'):
                tag(material, field, color)


def strip_mesh(path, strips):
    vertices, indices = [], []
    for strip in strips:
        start = len(vertices)//3
        for x,y,h in strip:
            for side in (-1,1):
                vertices.extend((x-side*PAINT/2*math.sin(h), y+side*PAINT/2*math.cos(h), .001))
        for j in range(start, start+2*(len(strip)-1), 2):
            indices.extend((j,j+2,j+1,j+1,j+2,j+3))
    v, p = (' '.join(f'{n:.7g}' for n in data) for data in (vertices,indices))
    path.write_text(f'''<?xml version="1.0"?><COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset><library_geometries><geometry id="mesh"><mesh>
<source id="p"><float_array id="pa" count="{len(vertices)}">{v}</float_array><technique_common><accessor source="#pa" count="{len(vertices)//3}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
<vertices id="verts"><input semantic="POSITION" source="#p"/></vertices><triangles count="{len(indices)//3}"><input semantic="VERTEX" source="#verts" offset="0"/><p>{p}</p></triangles>
</mesh></geometry></library_geometries><library_visual_scenes><visual_scene id="scene"><node id="strip"><instance_geometry url="#mesh"/></node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#scene"/></scene></COLLADA>''',encoding='utf-8')


def straight(a,b,h):
    count = math.ceil(math.dist(a,b)/.018)
    return [(a[0]+(b[0]-a[0])*i/count,a[1]+(b[1]-a[1])*i/count,h) for i in range(count+1)]


def arc(cx,cy,start):
    return [(cx+RADIUS*math.cos(a),cy+RADIUS*math.sin(a),a+math.pi/2)
            for a in [start+i*math.pi/2/54 for i in range(55)]]


def road():
    return [straight((WEST+RADIUS,0),(FIRST,0),0), arc(FIRST,RADIUS,-math.pi/2),
            straight((EAST,RADIUS),(EAST,NORTH-RADIUS),math.pi/2), arc(FIRST,NORTH-RADIUS,0),
            straight((FIRST,NORTH),(WEST+RADIUS,NORTH),math.pi), arc(WEST+RADIUS,NORTH-RADIUS,math.pi/2),
            straight((WEST,NORTH-RADIUS),(WEST,RADIUS),3*math.pi/2), arc(WEST+RADIUS,RADIUS,math.pi)]


def paint_runs(route, side):
    runs, current = [], []
    for x,y,h in route:
        park = side == -1 and abs(x-EAST)<1e-6 and 1.40<y<2.92 and int((y-1.40)/.085)%2 == 0
        junction = side == 1 and ((abs(y-NORTH)<1e-6 and -.99<x<-.61) or
                                   (abs(x-WEST)<1e-6 and 1.66<y<2.04))
        if park or junction:
            if len(current)>1:
                runs.append(current)
            current = []
        else:
            current.append((x-side*WIDTH/2*math.sin(h),y+side*WIDTH/2*math.cos(h),h))
    if len(current)>1:
        runs.append(current)
    return runs


def branch_strips(side):
    return [straight((-.8+side*.18,4.03),(-.8+side*.18,3.06),-math.pi/2),
            straight((-4.23,1.85+side*.18),(-3.1,1.85+side*.18),0)]


def include(world, name, uri, pose=None):
    node = tag(world,'include')
    tag(node,'uri',uri)
    tag(node,'name',name)
    if pose is not None:
        tag(node,'pose',pose)


def main():
    out = ROOT/'evidence/teaching_track'; out.mkdir(parents=True,exist_ok=True)
    worlds = ROOT/'worlds'; worlds.mkdir(exist_ok=True)
    assets = ROOT/'models/lab1_teaching'; assets.mkdir(exist_ok=True)
    course = road()
    route = [p for part in course for p in part[:-1]]+[course[0][0]]
    sdf = ET.Element('sdf',version='1.6')
    world = tag(sdf,'world',name='lab1_teaching_track')
    include(world,'sun','model://sun'); include(world,'ground_plane','model://ground_plane')
    scene = tag(world,'scene'); tag(scene,'shadows','false'); tag(scene,'ambient','.60 .60 .60 1')
    light = tag(world,'gui'); cam = tag(light,'camera',name='overview')
    tag(cam,'pose',(-2,2.1,9,0,1.5707963,0)); tag(cam,'view_controller','orbit')
    floor = model(world,'teaching_surface')
    shape(floor,'black_floor',(-1.8,2,.0002),(8.2,7,.0004),'0 0 0 1')
    for side,name,color in ((1,'left','1 1 0 1'),(-1,'right','1 1 1 1')):
        strips = paint_runs(route,side)+branch_strips(side)
        strip_mesh(assets/(name+'.dae'),strips)
        node = tag(floor,'visual',name=name)
        tag(tag(tag(node,'geometry'),'mesh'),'uri',f'model://lab1_teaching/{name}.dae')
        mat=tag(node,'material'); tag(node,'cast_shadows','false')
        for field in ('ambient','diffuse','emissive'):
            tag(mat,field,color)
    white='1 1 1 1'
    for y in (1.40,2.16,2.92):
        shape(floor,f'bay_line_{y}',(1.30,y,.001),(0.52,.012,.0003),white)
    shape(floor,'bay_edge',(1.56,2.16,.001),(.012,1.52,.0003),white)
    for name,x,y,yaw in (('stop_line',-1.29,4.2,0),('start_area',-.065,-.235,0),('finish_area',-.065,.235,0),
                         ('checkpoint',EAST+.225,CONTROL_Y,0)):
        shape(floor,name,(x,y,.001),(.018,.36 if name=='stop_line' else .065,.0003),
              white if name=='stop_line' else '0 .42 .25 1',yaw=yaw)
    bays = [(1.30,1.78),(1.30,2.54)]
    occupied = model(world,'parked_vehicle',(*bays[0],0,0,0,0))
    shape(occupied,'chassis',(0,0,.078),(.27,.36,.15),'.16 .26 .55 1',True)
    shape(occupied,'roof',(0,0,.177),(.20,.24,.08),'.08 .10 .18 1',True)
    for name,uri,pose in (('parking_sign','traffic_parking',(1.14,1.24,.13,0,0,math.pi-.60)),
                          ('stop_sign','traffic_stop',(-1.35,4.58,.125,0,0,-math.pi/2)),
                          ('maze_sign','traffic_tunnel',(-4.78,.62,.125,0,0,0))):
        include(world,name,'model://turtlebot3_autorace_2020/'+uri,pose)
    # ROBOTIS lamp meshes carry their own local translation. Normalize it here.
    light_pose = (.36,-.44,.13)
    light_origin = (light_pose[0]-1.3,light_pose[1]+1.95,0.)
    for i,color in enumerate(('red','yellow','green')):
        include(world,'teaching_light_'+color,'model://turtlebot3_autorace_2020/traffic_light_'+color,
                (light_origin[0],light_origin[1],0 if i==0 else -3,0,0,0))
    gate = model(world,'teaching_barrier',(-1.94,4.2,0,0,0,0))
    for i in range(6):
        shape(gate,f'bar_{i}',(0,-.238+.095*i,.175),(.035,.095,.085),white if i%2 else '1 0 0 1',True)
    shape(model(world,'barrier_post'),'post',(-1.94,4.56,.24),(.075,.075,.48),'.22 .22 .22 1',True)
    solids = []
    walls = model(world,'maze_walls')
    for i,(x,y,a,b) in enumerate([(-2,.52,3.45,.07),(-2,-.52,3.45,.07),(-3.12,.404,.075,.29),
                                  (-2.48,-.404,.075,.29),(-1.81,.404,.075,.29),(-1.12,-.404,.075,.29)]):
        shape(walls,f'wall_{i}',(x,y,.18),(a,b,.36),'.8 .8 .8 1',True); solids.append((x,y,a,b))
    obstacles = model(world,'maze_cylinders')
    cylinders=[(-3.48,-.37,.065),(-2.69,.37,.065),(-1.53,-.37,.065),(-.77,.38,.06)]
    for i,(x,y,r) in enumerate(cylinders):
        shape(obstacles,f'cylinder_{i}',(x,y,.17),(r,.34),'.85 .85 .85 1',True,cylinder=True)
    fence = model(world,'distant_scan_boundaries')
    for i,(x,y,a,b) in enumerate(((-1.8,-1.3,7.9,.06),(-1.8,5.35,7.9,.06),(-5.65,2.05,.06,6.65),(2.10,2.05,.06,6.65))):
        shape(fence,f'fence_{i}',(x,y,.26),(a,b,.52),'.25 .27 .29 1',True)
    ET.ElementTree(sdf).write(worlds/'lab1_teaching_track.world',encoding='utf-8',xml_declaration=True)
    geometry = json.dumps(dict(curve_start_x_m=FIRST,radius_m=RADIUS,lane_width_m=WIDTH,
        paint_width_m=PAINT,initial_robot=[0,START_Y,0],quarter_turn=True,control_y_m=CONTROL_Y,
        evaluation_area_y_m=[.730,.900],
        max_path_m=1.51,max_sim_s=113, light_origin=light_origin,light_xyz=light_pose,barrier_xy=[-1.94,4.2],
        occupied_bay_positions=bays,maze_walls=solids,maze_cylinders=cylinders,
        route_waypoints=[p for part in course for p in (part[0],part[len(part)//2])]+[course[0][0]],
        junctions=[[-.8,NORTH],[WEST,1.85]], local=True),indent=2)+'\n'
    (ROOT/'config/lab1_teaching_track.json').write_text(geometry,encoding='utf-8')
    (out/'geometry.json').write_text(geometry,encoding='utf-8')


if __name__ == '__main__':
    main()
