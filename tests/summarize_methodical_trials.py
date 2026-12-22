"""Evaluate physical route attempts against separately recorded Gazebo poses."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from robot_panel.route_trial import RouteTrial
from robot_panel.curve_safety import footprint_clearance


OUT = Path(__file__).resolve().parents[1]/'evidence/autorace_methodical_alignment'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def path_length(rows):
    return sum(math.hypot(b['x']-a['x'], b['y']-a['y']) for a,b in zip(rows,rows[1:]))


def main():
    report = {}
    rectangles = load(OUT.parent/'autorace_curve_visibility/clearance.json')['rectangles']
    for folder in sorted(OUT.iterdir()):
        vendor = folder.name == 'robotis'
        path = folder/'report.json' if vendor else folder/'mapped/report.json'
        if not path.is_file() or not (folder/'truth.jsonl').is_file():
            continue
        run = load(path)
        geo = load(folder/'fixture_description.json')
        route = RouteTrial(geo['curve_start_x_m'], geo['radius_m'], geo['lane_width_m'])
        commands = run['commands']
        pose_samples = [json.loads(line) for line in (folder/'truth.jsonl').read_text().splitlines()]
        nonzero = [i for i,c in enumerate(commands) if c['v'] or c['omega']]
        if not nonzero:
            report[folder.name] = dict(motion=False, reason=run.get('error') or run.get('reason'))
            continue
        start = commands[nonzero[0]]['wall']
        after = commands[nonzero[-1]+1:]
        zero = after[0]['wall'] if after else commands[-1]['wall']
        truth = [p for p in pose_samples if p['wall'] >= start-.12]
        post_stop = [p for p in truth if p['wall'] >= zero]
        errors = [route.target(p['x'],p['y'],p['yaw']) for p in truth]
        on_arc = [e for e in errors if e[0] >= route.curve_start]
        body = footprint_clearance(rectangles, [(p['x']-route.curve_start, p['y'], p['yaw']) for p in truth],
                                   route.radius, route.width, .005, 0., .004)
        own = run.get('wheel_path_m') if vendor else run.get('travelled_m')
        if own is None and run.get('drive_baseline') and run.get('final_encoder'):
            own = run['final_encoder']['path_m']-run['drive_baseline']['encoder']['path_m']
        report[folder.name] = dict(
            motion=True, wheel_m=own, gazebo_m=path_length(truth),
            yaw_change_deg=math.degrees(truth[-1]['yaw']-truth[0]['yaw']),
            maximum_lateral_m=max(abs(e[1]) for e in errors),
            maximum_heading_deg=max(abs(math.degrees(e[2])) for e in errors),
            maximum_arc_lateral_m=max((abs(e[1]) for e in on_arc), default=None),
            sampled_fixture_body_margin_m=body['usable_margin_m'],
            end_course_progress_m=errors[-1][0], radius_m=route.radius,
            past_tangent_m=max(0., errors[-1][0]-route.curve_start),
            post_zero_sampled_path_m=path_length(post_stop) if len(post_stop) >= 2 else None,
            post_zero_samples=len(post_stop), sampled_elapsed_wall_s=zero-start,
            maximum_v_m_s=max(c['v'] for c in commands), maximum_omega_rad_s=max(abs(c['omega']) for c in commands),
            reason=run.get('reason') or run.get('error') or run.get('drive_stop_reason'),
            success=run.get('success', run.get('reason') == 'bounded end'))
        fig, axes = plt.subplots(1, 2, figsize=(10.5,4.2), constrained_layout=True)
        horizon = max(.14, max(e[0] for e in errors)+.05)
        target = [route.point(i*horizon/200) for i in range(201)]
        axes[0].plot(*zip(*target), label='Mapped route')
        axes[0].plot([p['x'] for p in truth], [p['y'] for p in truth], label='Gazebo evaluator')
        axes[0].set(xlabel='x, m', ylabel='y, m', aspect='equal', title='Physical path')
        axes[0].legend()
        times = [c['wall']-start for c in commands if c['wall'] >= start-.2]
        selection = [c for c in commands if c['wall'] >= start-.2]
        axes[1].plot(times,[c['v'] for c in selection],label='v, m/s')
        axes[1].plot(times,[c['omega'] for c in selection],label='ω, rad/s')
        axes[1].axvline(zero-start,linestyle='--',color='gray',label='Final zero')
        axes[1].set(xlabel='Wall time since motion, s', title='Observed /cmd_vel')
        axes[1].legend()
        for ax in axes:
            ax.grid(alpha=.2)
        fig.savefig(folder/'motion.png',dpi=140)
        plt.close(fig)
    (OUT/'trial-summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
