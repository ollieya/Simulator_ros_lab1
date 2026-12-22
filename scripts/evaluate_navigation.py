#!/usr/bin/env python3
"""Summarise actual trial logs and draw exportable figures; no ROS/control input."""
import csv
import json
import pathlib
import statistics
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'evidence/navigation'


def commands(report):
    rows=[]
    for item in report.get('commands',[]):
        if isinstance(item,dict): rows.append((item['wall'],item['v'],item['omega']))
        elif len(item)==4:rows.append((item[0],item[2],item[3]))
        else:rows.append(tuple(item))
    return rows


def main():
    summaries=[];reports={}
    for path in sorted(OUT.glob('*/report.json')):
        report=json.loads(path.read_text());name=path.parent.name;reports[name]=report
        if 'checks' not in report:continue
        cmd=commands(report);samples=report.get('samples',[])
        following=[s for s in samples if s.get('navigation',{}).get('following')]
        errors=[s['navigation']['lateral_error_m'] for s in following if s['navigation'].get('lateral_error_m') is not None]
        intervals=[b[0]-a[0] for a,b in zip(cmd,cmd[1:]) if b[0]>a[0]]
        final=report.get('final_encoder',{});sync=final.get('sync',{})
        initial=report.get('drive_baseline',{}).get('encoder',report.get('baseline',{}).get('encoder',{}))
        frames={s.get('lane',{}).get('stamp_ns') for s in samples if s.get('lane') and s['lane'].get('stamp_ns')}
        wall_span=samples[-1]['wall']-samples[0]['wall'] if len(samples)>1 else 0
        active_pairs=[(a,b) for a,b in zip(samples,samples[1:]) if a.get('navigation',{}).get('following') and b.get('navigation',{}).get('following')]
        following_span=sum(b['wall']-a['wall'] for a,b in active_pairs)
        frame_transitions=sum(a['navigation'].get('stamp_ns')!=b['navigation'].get('stamp_ns') for a,b in active_pairs)
        row=dict(name=name,success=report.get('success'),checks=len(report.get('checks',{})),
            duration_wall_s=wall_span, drive_sim_s=report.get('drive_sim_seconds'),
            path_encoder_m=report.get('travelled_m',final.get('path_m',0)-initial.get('path_m',0)),
            maximum_abs_reference_error_m=max(map(abs,errors)) if errors else None,
            mean_abs_reference_error_m=statistics.mean(map(abs,errors)) if errors else None,
            maximum_abs_omega_rad_s=max((abs(c[2]) for c in cmd),default=0),
            command_count=len(cmd),command_hz_median=1/statistics.median(intervals) if intervals else None,
            command_max_gap_s=max(intervals,default=0),
            processed_frame_hz=frame_transitions/following_span if following_span and frame_transitions else None,
            whole_trial_frame_hz=(len(frames)-1)/wall_span if wall_span and len(frames)>1 else None,
            encoder_received=sync.get('received'),encoder_dispatched=sync.get('dispatched'),
            encoder_accepted=final.get('accepted'),encoder_errors=final.get('errors'),encoder_dropped=sync.get('dropped'),
            reason=report.get('error') or report.get('drive_stop_reason') or report.get('stop_reason') or 'Preview complete')
        summaries.append(row)
        with (path.parent/'commands.csv').open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['wall_monotonic_s','relative_wall_s','v_m_s','omega_rad_s'])
            for wall,v,omega in cmd:writer.writerow([wall,wall-cmd[0][0],v,omega])
    with (OUT/'trial_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    (OUT/'trial_summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    chosen=[name for name in reports if name.startswith('straight_main_ui') or name=='correction_main' or name=='safety_main_verified']
    labels={'straight_main_ui_synced':'Прямая — опыт пройден', 'correction_main':'Коррекция — опыт пройден',
            'safety_main_verified':'Нагрузка — частичный результат'}
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=False)
    for name in chosen:
        report=reports[name];samples=report.get('samples',[])
        points=[s for s in samples if s.get('clock_ns') is not None]
        if points:
            active=[s for s in points if s.get('navigation',{}).get('following')]
            zero=(active or points)[0]['clock_ns']
            # Break the trace during manual/paused/unavailable states: never
            # interpolate an invented error through a missing measurement gap.
            axes[0].step([(s['clock_ns']-zero)*1e-9 for s in points],
                [1000*s['navigation']['lateral_error_m'] if s.get('navigation',{}).get('following') and s['navigation'].get('lateral_error_m') is not None else float('nan') for s in points],
                where='post',label=labels.get(name,name))
        cmd=commands(report)
        if cmd:axes[1].plot([row[0]-cmd[0][0] for row in cmd],[row[2] for row in cmd],label=labels.get(name,name))
    axes[0].set(xlabel='Время симуляции от первого FOLLOWING, с',ylabel='Ошибка опорного сечения, мм',title='Только FOLLOWING; паузы разорваны. Не координата центра робота',xlim=(-.1,None))
    axes[1].set(xlabel='Реальное время от первой команды, с',ylabel='Опубликованная ω, рад/с',title='Журнал единственного /cmd_vel')
    for axis in axes:axis.grid(True,alpha=.3);axis.legend(loc='best')
    fig.tight_layout();fig.savefig(OUT/'error_and_commands.png',dpi=160);plt.close(fig)
    for name in chosen:
        report=reports[name];cmd=commands(report)
        if not cmd:continue
        fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
        x=[c[0]-cmd[0][0] for c in cmd]
        axes[0].step(x,[c[1] for c in cmd],where='post');axes[0].set_ylabel('v, м/с')
        axes[1].step(x,[c[2] for c in cmd],where='post');axes[1].set(ylabel='ω, рад/с',xlabel='Реальное время, с')
        for axis in axes:axis.grid(True,alpha=.3)
        fig.suptitle(name+' · реальные опубликованные команды');fig.tight_layout()
        fig.savefig(OUT/name/'commands.png',dpi=150);plt.close(fig)
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
