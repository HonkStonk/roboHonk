"""Approximate projection of the 4×4 VL53L5CX grid into the AI Camera view."""

from math import hypot, radians, tan
from statistics import median


def project_zones(distances, crop):
    """Project parallel optical axes using nominal lens angles and the ISP crop."""
    crop_x, crop_y, crop_w, crop_h = crop
    if crop_w <= 0 or crop_h <= 0 or len(distances) != 16:
        return []

    sensor_w, sensor_h = 4056, 3040
    focal_px = hypot(sensor_w, sensor_h) / (2 * tan(radians(78.3 / 2)))
    tof_half_extent = tan(radians(45 / 2)) * focal_px
    left = sensor_w / 2 - tof_half_extent - crop_x
    top = sensor_h / 2 - tof_half_extent - crop_y
    step = tof_half_extent / 2
    zones = []
    for index, distance in enumerate(distances):
        if distance is None or distance <= 0:
            continue
        row, column = divmod(index, 4)
        # Upright breakout, viewed from behind like the AI Camera:
        # zone 0 is upper-left and zone 15 is lower-right in the outgoing view.
        x = (left + column * step) / crop_w
        y = (top + row * step) / crop_h
        right = x + step / crop_w
        bottom = y + step / crop_h
        if x < 1 and y < 1 and right > 0 and bottom > 0:
            zones.append((x, y, right, bottom, distance))
    return zones


def distance_for_box(box, zones):
    """Use a coherent set of overlapping zones and reject split-depth returns."""
    if not zones:
        return None
    x, y, right, bottom = box
    zx, zy, zr, zb, _ = zones[0]
    # Large detection boxes often include a band of desk or wall at the edges.
    inset_x = (right - x) * 0.16 if right - x >= 2 * (zr - zx) else 0
    inset_y = (bottom - y) * 0.19 if bottom - y >= 2 * (zb - zy) else 0
    x, right = x + inset_x, right - inset_x
    y, bottom = y + inset_y, bottom - inset_y
    matches = []
    for zx, zy, zr, zb, mm in zones:
        overlap = max(0, min(right, zr) - max(x, zx)) * max(0, min(bottom, zb) - max(y, zy))
        fraction = overlap / ((zr - zx) * (zb - zy))
        if fraction >= 0.35:
            matches.append((mm, fraction))
    if not matches:
        return None
    if len(matches) == 1:
        distance, fraction = matches[0]
        return distance if fraction >= 0.55 else None

    total = sum(weight for _, weight in matches)
    clusters = [
        [(mm, weight) for mm, weight in matches if center <= mm <= center + max(75, center * 0.15)]
        for center, _ in matches
    ]
    best = max(clusters, key=lambda cluster: sum(weight for _, weight in cluster))
    if len(best) < 2 or sum(weight for _, weight in best) < total * 0.60:
        return None
    return round(median(mm for mm, _ in best))
