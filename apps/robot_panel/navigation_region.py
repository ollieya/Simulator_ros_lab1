"""Conservative LOCAL road-shape inference, without world coordinates or a route."""
import math


def classify_region(lane, encoder, parameters):
    result = dict(type='UNKNOWN', reason='Недостаточно признаков участка', heuristic=True)
    if encoder.get('state') != 'active':
        return dict(result, reason='Нет достоверной собственной одометрии')
    reasons = ' '.join(lane.get(key, {}).get('reason', '') for key in ('left', 'right'))
    if 'Несколько' in reasons or 'пересеч' in lane.get('reason', '').lower():
        return dict(result, type='INTERSECTION', reason='Возможная развилка / неоднозначная пара; остановка')
    if lane.get('state') != 'detected':
        return dict(result, type='NO_RELIABLE_LANE', reason='Нет двух достоверных границ')
    points = sorted(lane.get('center_points', []), key=lambda point: point[1])
    if len(points) < 5:
        return result
    headings = []
    for a, b in zip(points, points[1:]):
        if abs(b[1]-a[1]) > 1e-6:
            headings.append(math.degrees(math.atan2(a[0]-b[0], b[1]-a[1])))
    if not headings or not all(math.isfinite(h) for h in headings): return result
    change = max(headings)-min(headings)
    widths = [s['width_px'] for s in lane.get('sections', [])]
    width_change = (max(widths)-min(widths))/max(1., min(widths)) if widths else float('inf')
    if change > parameters['maximum_heading_change_deg'] or width_change > parameters['maximum_width_change_ratio']:
        return dict(result, reason='Сложная геометрия / расширение полосы; участок не проверен', heading_change_deg=change)
    kind = 'STRAIGHT' if abs(lane['direction_deg']) <= parameters['straight_heading_deg'] and change <= parameters['straight_heading_change_deg'] else 'GENTLE_CURVE'
    return dict(result, type=kind, reason='Локальная оценка формы по линиям; не мировая зона',
                heading_change_deg=change, odometry_path_m=encoder.get('path_m'), width_change_ratio=width_change)
