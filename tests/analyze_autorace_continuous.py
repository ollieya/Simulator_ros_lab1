"""Plot the digitized stock map and score the independent continuous-route run."""
import math

from PIL import Image

from analyze_original_drive import ROOT, assess, load
from robot_panel.original_route import OriginalRoute

import matplotlib.pyplot as plt


OUT = ROOT/'evidence/autorace_continuous'


def world_to_pixel(x, y, width, height, yaw):
    local_x = math.cos(yaw)*x+math.sin(yaw)*y
    local_y = -math.sin(yaw)*x+math.cos(yaw)*y
    return (width*(.5+local_x/4), height*(.5-local_y/4))


def main():
    course = load(ROOT/'config/autorace_course_waypoints.json')
    survey = load(ROOT/course['survey'])
    image = Image.open(ROOT/survey['texture'])
    route = OriginalRoute.load('continuous')
    config = load(ROOT/'config/autorace_original_route.json')
    ox, oy = config['origin_world_m']
    width, height = image.size
    yaw = survey['world_yaw_rad']
    convert = lambda x,y: world_to_pixel(x,y,width,height,yaw)
    fig, ax = plt.subplots(figsize=(9,7.2),constrained_layout=True)
    ax.imshow(image)
    for i, zone in enumerate(course['zones']):
        x, y = zip(*zone['points_px'])
        ax.plot(x,y,color='deepskyblue',linewidth=1.8,label='Digitized centerline' if i==0 else None)
        if zone.get('alternate_px'):
            ax.plot(*zip(*zone['alternate_px']),color='orange',ls='--',linewidth=1.3)
        ax.annotate(str(i+1), (x[len(x)//2],y[len(y)//2]), color='white', xytext=(5,6),
                    textcoords='offset points')
    prefix=[route.point(i*route.approach_end/50) for i in range(51)]
    ax.plot(*zip(*(convert(ox+x,oy+y) for x,y in prefix)),color='lime',linewidth=2.7,label='Admitted prefix')
    for zone in course['zones']:
        if 'event_world_m' in zone:
            ax.scatter(*convert(*zone['event_world_m']),color='magenta',marker='x',s=30)
        if 'barrier_trigger_world_m' in zone:
            ax.scatter(*convert(*zone['barrier_trigger_world_m']),color='orange',marker='+',s=42)
    ax.legend(loc='upper right')
    ax.set(title='ROBOTIS AutoRace 2020 stock texture',xlabel='Texture column',ylabel='Texture row')
    fig.savefig(OUT/'route-map.png',dpi=140)
    plt.close(fig)
    footprint = load(ROOT/'evidence/autorace_curve_visibility/clearance.json')
    for folder in OUT.glob('live-route*'):
        if (folder/'approach/report.json').is_file() and (folder/'truth.jsonl').is_file():
            assess(folder, route, footprint['rectangles'], footprint['paint_half_allowance_m'])


if __name__=='__main__':
    main()
