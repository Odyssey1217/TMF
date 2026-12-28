'''
* Copyright (c) AVELab, KAIST. All rights reserved.
* author: Donghee Paek & Kevin Tirta Wijaya, AVELab, KAIST
* e-mail: donghee.paek@kaist.ac.kr, kevin.tirta@kaist.ac.kr
'''

import argparse
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parent

# Single-frame defaults, used with --single-frame.
DEFAULT_HEADLESS_CONFIG = {
    'label': REPO_ROOT / 'tools/revise_label/kradar_revised_label_v2_1/KRadar_revised_visibility/17/00613_00578.txt',
    'pred': REPO_ROOT / 'logs/cfg_PP_L4DR_v1.1_gwk/test_two12/test_kitti/epoch_32_total/0.2/normal/preds/17_000577.txt',
    'dataset_root': Path('/home/data/data/K-Radar-dataset'),
    'calib_yaml': REPO_ROOT / 'resources/cam_calib/common/cam_front0.yml',
    'output_dir': REPO_ROOT / 'saved_frames/single_epoch32_17_000577',
    'camera_view': 'front0',
    'gt_coord': 'lidar',
    'pred_coord': 'radar',
    'pred_format': 'auto',
    'z_offset': 0.7,
    'max_project_points': 60000,
    'max_project_radar_points': 8000,
    'radar_alpha': 0.35,
    'max_bev_points': 100000,
    'point_radius': 1,
    'line_thickness': 3,
    'alpha': 0.85,
    'bev_size': [1000, 1000],
    'x_range': [0.0, 80.0],
    'y_range': [-40.0, 40.0],
    'no_undistort': False,
}

COMPARISON_BATCH_CONFIG = {
    'epoch': 32,
    'conf': '0.2',
    'output_root': REPO_ROOT / 'saved_frames/weather_error_cases_epoch32_distinct',
    'label_root': REPO_ROOT / 'tools/revise_label/kradar_revised_label_v2_1/KRadar_revised_visibility',
    'log_root': REPO_ROOT / 'logs/cfg_PP_L4DR_v1.1_gwk',
    'conditions': ['normal', 'overcast', 'fog', 'rain', 'sleet', 'lightsnow', 'heavysnow'],
    'selection_run': 'two12',
    'avoid_pedestrian_frames': True,
    'frame_id_kind': 'sequence_index',
    # Used only for selecting real cases; no IoU text is drawn in the images.
    'match_iou': 0.5,
    'miss_min_preferred_gt': 4,
    'fp_max_preferred_gt': 3,
    'runs': {
        'one': 'test_one',
        'nine': 'test_nine',
        'two12': 'test_two12',
    },
}

# Default batch: the original three epoch-32 prediction logs, with two12
# selecting the common missed-detection and false-positive frames.
PAPER_BATCH_CONFIG = dict(COMPARISON_BATCH_CONFIG)

# Default output: one new distant scene per weather, all five views, GT only.
GT_WEATHER_CONFIG = {
    'output_root': REPO_ROOT / 'saved_frames/weather_gt_distant',
    'label_root': COMPARISON_BATCH_CONFIG['label_root'],
    'conditions': COMPARISON_BATCH_CONFIG['conditions'],
    'test_split': REPO_ROOT / 'resources/split/test.txt',
    'minimum_distance': 25.0,
}


def _header_indices(label_path):
    line = Path(label_path).read_text().splitlines()[0]
    match = re.search(r'=\s*([^,\s]+)', line)
    if match is None:
        raise ValueError('Cannot read frame indices from {}'.format(label_path))
    values = match.group(1).split('_')
    if len(values) < 3:
        raise ValueError('Unexpected label header: {}'.format(line))
    return values[0], values[1], values[2]


def _parse_gt_boxes(label_path):
    '''Read every annotated object, without class, ROI, or visibility filtering.'''
    boxes = []
    # Some labels put the first object on the same line as the header.
    text = Path(label_path).read_text()
    records = re.finditer(r'\*\s*,\s*([^\r\n*]+)', text)
    for record in records:
        values = [value.strip() for value in record.group(1).split(',')]
        has_availability = bool(re.fullmatch(r'[RL]+\d*', values[0], flags=re.IGNORECASE))
        availability = values[0] if has_availability else 'R'
        # v1.0/v1.1 have two IDs; v2.0/v2.1 have one. The class is
        # immediately before the seven numeric box fields in every format.
        cls_idx = len(values) - 8
        expected_prefix = (2, 3) if has_availability else (1, 2)
        if cls_idx not in expected_prefix:
            raise ValueError('Invalid annotation layout in {}: {}'.format(label_path, record.group(0)))
        try:
            id_fields = values[1:cls_idx] if has_availability else values[:cls_idx]
            for object_id in id_fields:
                int(object_id)
            cls_name = values[cls_idx]
            x, y, z, yaw_deg, half_l, half_w, half_h = map(float, values[cls_idx + 1:])
            if not np.isfinite([x, y, z, yaw_deg, half_l, half_w, half_h]).all() or min(half_l, half_w, half_h) <= 0:
                raise ValueError('Non-finite coordinates or non-positive dimensions')
            length, width, height = 2 * half_l, 2 * half_w, 2 * half_h
        except ValueError as exc:
            raise ValueError('Invalid annotation in {}: {}'.format(label_path, record.group(0))) from exc
        boxes.append({
            'class': cls_name,
            'x': x,
            'y': y,
            'z': z,
            'yaw': yaw_deg * 3.141592653589793 / 180.0,
            'length': length,
            'width': width,
            'height': height,
            'availability': availability,
        })
    return boxes


def _is_vehicle_class(name):
    name = ''.join(c for c in str(name).casefold() if c.isalnum())
    return name in {'car', 'sedan', 'sed', 'busortruck', 'bus', 'truck', 'van',
                    'motorcycle', 'bicycle', 'bicyclegroup'}


def _is_pedestrian_class(name):
    name = ''.join(c for c in str(name).casefold() if c.isalnum())
    return name in {'ped', 'peg', 'pedgroup', 'pedestrian', 'pedestriangroup',
                    'person', 'persongroup'}


def _filter_nonpedestrian_boxes(boxes):
    """Exclude pedestrians only; preserve vehicles and their actual classes."""
    if any(box.get('class') in {None, '', 'Prediction'} for box in boxes):
        raise ValueError('Prediction classes are missing: use JSON/KITTI predictions, or append the class after the eight PP box fields.')
    return [box for box in boxes if not _is_pedestrian_class(box['class'])]


def _load_full_label_boxes(args):
    """Load every annotation; fall back only if revised labels are empty."""
    source = Path(args.label)
    boxes = _parse_gt_boxes(source)
    note = ''
    if not boxes:
        sequence = args.sequence or source.parent.name
        original = Path(args.dataset_root) / sequence / 'info_label' / source.name
        if original != source and original.is_file():
            original_boxes = _parse_gt_boxes(original)
            if original_boxes:
                if _header_indices(original) != _header_indices(source):
                    raise ValueError('Frame indices differ between {} and {}'.format(source, original))
                note = 'Revised label is empty; used all objects from the original dataset annotation.'
                boxes, source = original_boxes, original
    return boxes, source, note


def _frame_has_pedestrians(args, annotation_source=None):
    """Check unfiltered revised and original labels before selecting a frame."""
    label = Path(args.label)
    sequence = str(args.sequence or label.parent.name)
    labels = {label, Path(args.dataset_root) / sequence / 'info_label' / label.name}
    if annotation_source is not None:
        labels.add(Path(annotation_source))
    if sequence == '17':
        labels.add(Path('/home/gwk/17/info_label') / label.name)
    return any(_is_pedestrian_class(box['class'])
               for path in labels if path.is_file() for box in _parse_gt_boxes(path))


def _gt_bev_ranges(gt_boxes, x_range, y_range, bev_size=(1000, 1000)):
    """Contain all GT and use the same meters per pixel along both axes."""
    x_range, y_range = list(x_range), list(y_range)
    if gt_boxes:
        corners = np.concatenate([_box_corners(box)[:, :2] for box in gt_boxes])
        for axis, extent in enumerate((x_range, y_range)):
            minimum, maximum = corners[:, axis].min(), corners[:, axis].max()
            if minimum < extent[0]:
                extent[0] = float(np.floor(minimum) - 2.0)
            if maximum > extent[1]:
                extent[1] = float(np.ceil(maximum) + 2.0)
    width, height = bev_size
    if width <= 1 or height <= 1:
        raise ValueError('BEV dimensions must both exceed one pixel')
    scale = max((x_range[1] - x_range[0]) / (height - 1),
                (y_range[1] - y_range[0]) / (width - 1))
    for extent, pixels in ((x_range, height), (y_range, width)):
        center = (extent[0] + extent[1]) / 2.0
        half_span = scale * (pixels - 1) / 2.0
        extent[:] = [center - half_span, center + half_span]
    return x_range, y_range


def _parse_prediction(pred_path, pred_format='auto'):
    if pred_path is None:
        return []
    if pred_format == 'json' or Path(pred_path).suffix.lower() == '.json':
        record = json.loads(Path(pred_path).read_text())
        boxes = record['predictions'] if isinstance(record, dict) else record
        return boxes
    boxes = []
    for line in Path(pred_path).read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].lower() in {'dummy', 'none'}:
            continue
        try:
            is_kitti = pred_format == 'kitti' or (pred_format == 'auto' and len(fields) >= 16)
            if is_kitti:
                if len(fields) < 16:
                    continue
                cls_name = fields[0]
                height, width, length = [float(fields[idx]) for idx in (8, 9, 10)]
                y, z, x = [float(fields[idx]) for idx in (11, 12, 13)]
                yaw, score = float(fields[14]), float(fields[15])
            else:
                if len(fields) < 8:
                    continue
                score, x, y, z, length, width, height, yaw = [float(value) for value in fields[:8]]
                cls_name = ' '.join(fields[8:]) if len(fields) > 8 else 'Prediction'
        except ValueError:
            continue
        boxes.append({
            'class': cls_name,
            'x': x,
            'y': y,
            'z': z,
            'yaw': yaw,
            'length': length,
            'width': width,
            'height': height,
            'score': score,
            'availability': 'R',
        })
    return boxes


def _parse_eval_gt_boxes(gt_path):
    """Read the GT recorded in the prediction logs."""
    boxes = []
    for line in Path(gt_path).read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].lower() in {'dummy', 'none', 'dontcare'}:
            continue
        if len(fields) != 15:
            raise ValueError('Expected 15 KITTI GT fields in {}'.format(gt_path))
        boxes.append({
            'class': fields[0],
            'height': float(fields[8]), 'width': float(fields[9]),
            'length': float(fields[10]), 'y': float(fields[11]),
            'z': float(fields[12]), 'x': float(fields[13]),
            'yaw': float(fields[14]), 'availability': 'R',
        })
    return boxes


def _load_pcd_xyz(path_pcd):
    rows = []
    data_started = False
    fields = []
    with open(path_pcd, 'r') as file_obj:
        for line in file_obj:
            line = line.strip()
            if not line:
                continue
            if not data_started:
                parts = line.split()
                if parts[0].upper() == 'FIELDS':
                    fields = parts[1:]
                elif parts[0].upper() == 'DATA':
                    if len(parts) < 2 or parts[1].lower() != 'ascii':
                        raise ValueError('Only ASCII PCD is supported: {}'.format(path_pcd))
                    data_started = True
                continue
            rows.append(line.split())

    if not rows:
        return np.empty((0, 3), dtype=float)
    values = np.asarray(rows, dtype=float)
    if fields and all(name in fields for name in ('x', 'y', 'z')):
        xyz_idx = [fields.index(name) for name in ('x', 'y', 'z')]
        return values[:, xyz_idx]
    return values[:, :3]


def _load_sparse_radar_xyz(path_radar):
    values = np.asarray(np.load(path_radar, allow_pickle=False))
    if values.ndim != 2 or values.shape[1] < 3:
        raise ValueError('Expected an Nx3/Nx4 sparse radar array: {}'.format(path_radar))
    return values[:, :3]


def _box_corners(box):
    half_l, half_w, half_h = box['length'] / 2.0, box['width'] / 2.0, box['height'] / 2.0
    corners = np.array([
        [half_l, half_w, half_h], [half_l, half_w, -half_h],
        [half_l, -half_w, half_h], [half_l, -half_w, -half_h],
        [-half_l, half_w, half_h], [-half_l, half_w, -half_h],
        [-half_l, -half_w, half_h], [-half_l, -half_w, -half_h],
    ], dtype=float)
    cos_yaw, sin_yaw = np.cos(box['yaw']), np.sin(box['yaw'])
    rotation = np.array([[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]])
    return corners @ rotation.T + np.array([box['x'], box['y'], box['z']])


def _convert_box_coord(box, radar_offset, source_coord):
    result = box.copy()
    if source_coord == 'radar':
        result['x'] -= radar_offset[0]
        result['y'] -= radar_offset[1]
        result['z'] -= radar_offset[2]
    return result


def _convert_points_coord(points, radar_offset, source_coord):
    points = np.asarray(points, dtype=float).copy()
    if source_coord == 'radar' and len(points):
        points[:, :3] -= radar_offset.reshape(1, 3)
    return points


def _box_bev_corners(box):
    half_l = box['length'] / 2.0
    half_w = box['width'] / 2.0
    cos_yaw, sin_yaw = np.cos(box['yaw']), np.sin(box['yaw'])
    local = np.array([
        [half_l, half_w], [half_l, -half_w],
        [-half_l, -half_w], [-half_l, half_w],
    ], dtype=float)
    rotation = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
    return local @ rotation.T + np.array([box['x'], box['y']])


def _polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    polygon = np.asarray(polygon, dtype=float)
    return abs(float(np.sum(
        polygon[:, 0] * np.roll(polygon[:, 1], -1)
        - np.roll(polygon[:, 0], -1) * polygon[:, 1]
    )) * 0.5)


def _inside_polygon_edge(point, edge_start, edge_end):
    return (
        (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1])
        - (edge_end[1] - edge_start[1]) * (point[0] - edge_start[0])
    ) <= 1e-9


def _line_intersection(point_a, point_b, edge_start, edge_end):
    x1, y1 = point_a
    x2, y2 = point_b
    x3, y3 = edge_start
    x4, y4 = edge_end
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denominator) < 1e-9:
        return point_b
    return np.array([
        ((x1 * y2 - y1 * x2) * (x3 - x4)
         - (x1 - x2) * (x3 * y4 - y3 * x4)) / denominator,
        ((x1 * y2 - y1 * x2) * (y3 - y4)
         - (y1 - y2) * (x3 * y4 - y3 * x4)) / denominator,
    ])


def _clip_polygon(subject, clipper):
    output = [np.asarray(point, dtype=float) for point in subject]
    for index, edge_start in enumerate(clipper):
        edge_end = clipper[(index + 1) % len(clipper)]
        input_polygon = output
        output = []
        if not input_polygon:
            break
        previous = input_polygon[-1]
        previous_inside = _inside_polygon_edge(previous, edge_start, edge_end)
        for current in input_polygon:
            current_inside = _inside_polygon_edge(current, edge_start, edge_end)
            if current_inside:
                if not previous_inside:
                    output.append(_line_intersection(previous, current, edge_start, edge_end))
                output.append(current)
            elif previous_inside:
                output.append(_line_intersection(previous, current, edge_start, edge_end))
            previous = current
            previous_inside = current_inside
    return output


def _box_iou_3d(box_a, box_b):
    intersection_bev = _polygon_area(
        _clip_polygon(_box_bev_corners(box_a), _box_bev_corners(box_b))
    )
    top_a = box_a['z'] + box_a['height'] / 2.0
    bottom_a = box_a['z'] - box_a['height'] / 2.0
    top_b = box_b['z'] + box_b['height'] / 2.0
    bottom_b = box_b['z'] - box_b['height'] / 2.0
    intersection_height = max(0.0, min(top_a, top_b) - max(bottom_a, bottom_b))
    intersection = intersection_bev * intersection_height
    volume_a = box_a['length'] * box_a['width'] * box_a['height']
    volume_b = box_b['length'] * box_b['width'] * box_b['height']
    union = volume_a + volume_b - intersection
    return intersection / union if union > 0.0 else 0.0


def _match_prediction_ious(gt_boxes, pred_boxes):
    """Greedy one-to-one 3D IoU matching for optional visual annotations."""
    if not gt_boxes or not pred_boxes:
        return [0.0] * len(pred_boxes)
    pairs = []
    for pred_index, pred_box in enumerate(pred_boxes):
        for gt_index, gt_box in enumerate(gt_boxes):
            pairs.append((_box_iou_3d(pred_box, gt_box), pred_index, gt_index))
    prediction_ious = [0.0] * len(pred_boxes)
    used_predictions = set()
    used_ground_truth = set()
    for iou, pred_index, gt_index in sorted(pairs, reverse=True):
        if pred_index in used_predictions or gt_index in used_ground_truth:
            continue
        prediction_ious[pred_index] = iou
        used_predictions.add(pred_index)
        used_ground_truth.add(gt_index)
    return prediction_ious


def _reserve_box_rectangle(image, pixels, occupied):
    pixels = np.asarray(pixels)
    pixels = pixels[np.isfinite(pixels).all(axis=1)]
    if not len(pixels):
        return
    height, width = image.shape[:2]
    left, top = pixels.min(axis=0)
    right, bottom = pixels.max(axis=0)
    if right < 0 or bottom < 0 or left >= width or top >= height:
        return
    occupied.append((max(0, left), max(0, top), min(width - 1, right), min(height - 1, bottom)))


def _draw_text_label(image, text, origin, text_color=(20, 20, 20), occupied=None):
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.8
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = min(max(0, int(origin[0])), max(0, width - text_width - 6))
    y = min(max(text_height + baseline + 2, int(origin[1])), max(text_height + baseline + 2, height - 2))
    anchor = (x, y)
    if occupied is not None:
        step = text_height + baseline + 10
        candidates = [(x, y)]
        for distance in range(1, 40):
            for offset_x in (0, text_width + 10, -text_width - 10):
                for direction in (-1, 1):
                    candidates.append((x + offset_x, y + direction * distance * step))
        for trial_x, trial_y in candidates:
            trial_x = min(max(2, trial_x), max(2, width - text_width - 6))
            trial_y = min(max(text_height + baseline + 2, trial_y), height - 3)
            rectangle = (trial_x - 2, trial_y - text_height - baseline - 2,
                         trial_x + text_width + 3, trial_y + 2)
            if all(rectangle[2] + 3 < other[0] or other[2] + 3 < rectangle[0]
                   or rectangle[3] + 3 < other[1] or other[3] + 3 < rectangle[1]
                   for other in occupied):
                x, y = trial_x, trial_y
                occupied.append(rectangle)
                break
        if (x, y) != anchor:
            cv2.line(image, anchor, (x, y), (110, 110, 110), 1, cv2.LINE_AA)
    cv2.rectangle(
        image,
        (x - 2, y - text_height - baseline - 2),
        (min(width - 1, x + text_width + 3), min(height - 1, y + 2)),
        (255, 255, 255),
        -1,
    )
    cv2.putText(image, text, (x, y - baseline), font, scale, text_color, thickness, cv2.LINE_AA)


def _draw_camera_iou(image, box, intrinsics, T_ldr2cam, iou, occupied=None):
    from utils.util_calib import project_points_to_image

    pixels, depth = project_points_to_image(_box_corners(box), intrinsics, T_ldr2cam)
    valid = np.isfinite(pixels).all(axis=1) & (depth > 0.1)
    if not np.any(valid):
        return
    visible_pixels = pixels[valid]
    height, width = image.shape[:2]
    if (visible_pixels[:, 0].max() < 0 or visible_pixels[:, 0].min() >= width
            or visible_pixels[:, 1].max() < 0 or visible_pixels[:, 1].min() >= height):
        return
    origin = (float(np.min(visible_pixels[:, 0])), float(np.min(visible_pixels[:, 1])) - 4.0)
    _draw_text_label(image, 'IoU3D={:.2f}'.format(iou), origin, (20, 20, 20), occupied)


def _draw_clipped_line(image, point_a, point_b, color, thickness=2, dashed=False):
    height, width = image.shape[:2]
    if not np.isfinite(point_a).all() or not np.isfinite(point_b).all():
        return
    a = (int(np.rint(point_a[0])), int(np.rint(point_a[1])))
    b = (int(np.rint(point_b[0])), int(np.rint(point_b[1])))
    ok, a, b = cv2.clipLine((0, 0, width, height), a, b)
    if not ok:
        return
    if dashed:
        length = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1])))
        pieces = max(1, int(np.ceil(length / 14.0)))
        for idx in range(0, pieces, 2):
            start = np.array(a) + (np.array(b) - np.array(a)) * idx / pieces
            end = np.array(a) + (np.array(b) - np.array(a)) * min(idx + 1, pieces) / pieces
            cv2.line(image, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)), color, thickness, cv2.LINE_AA)
    else:
        cv2.line(image, a, b, color, thickness, cv2.LINE_AA)


def _draw_camera_box(image, box, intrinsics, T_ldr2cam, color, thickness, dashed=False):
    from utils.util_calib import project_points_to_image

    pixels, depth = project_points_to_image(_box_corners(box), intrinsics, T_ldr2cam)
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    for idx_a, idx_b in edges:
        if depth[idx_a] > 0.1 and depth[idx_b] > 0.1:
            _draw_clipped_line(image, pixels[idx_a], pixels[idx_b], color, thickness, dashed)


def _draw_projected_points(image, points, intrinsics, T_ldr2cam, max_points, radius=1, color=None):
    from utils.util_calib import project_points_to_image

    if points is None or len(points) == 0:
        return
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
        points = points[indices]
    pixels, depth = project_points_to_image(points, intrinsics, T_ldr2cam)
    height, width = image.shape[:2]
    valid = np.isfinite(pixels).all(axis=1) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    if not np.any(valid):
        return
    values = np.clip((depth[valid] - 2.0) / 80.0 * 255.0, 0, 255).astype(np.uint8)
    colors = cv2.applyColorMap(values.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3) if color is None else np.tile(color, (int(valid.sum()), 1))
    for pixel, color in zip(pixels[valid], colors):
        point = (min(width - 1, max(0, int(np.rint(pixel[0])))), min(height - 1, max(0, int(np.rint(pixel[1])))))
        cv2.circle(image, point, radius, tuple(int(value) for value in color), -1, cv2.LINE_AA)


def _draw_dashed_corridor(image, intrinsics, T_ldr2cam, radar_offset, args):
    if not args.draw_corridor:
        return
    near_x, far_x, y_min, y_max, z = args.corridor
    corridor = []
    for x, y in ((near_x, y_min), (far_x, y_min), (near_x, y_max), (far_x, y_max)):
        point = np.array([x, y, z], dtype=float) - radar_offset
        from utils.util_calib import project_points_to_image
        pixels, depth = project_points_to_image(point.reshape(1, 3), intrinsics, T_ldr2cam)
        corridor.append(pixels[0] if depth[0] > 0.1 else np.array([np.nan, np.nan]))
    _draw_clipped_line(image, corridor[0], corridor[1], (0, 180, 0), 2, dashed=True)
    _draw_clipped_line(image, corridor[2], corridor[3], (0, 180, 0), 2, dashed=True)
    _draw_clipped_line(image, corridor[0], corridor[2], (0, 180, 0), 2, dashed=True)
    _draw_clipped_line(image, corridor[1], corridor[3], (0, 180, 0), 2, dashed=True)


def _bev_pixels(points, x_range, y_range, width, height):
    """Ego-forward view: +x points up and +y (vehicle left) points left."""
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return np.empty((0, 2), dtype=int), np.empty((0,), dtype=bool)
    u = (y_range[1] - points[:, 1]) / (y_range[1] - y_range[0]) * (width - 1)
    v = (x_range[1] - points[:, 0]) / (x_range[1] - x_range[0]) * (height - 1)
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return np.column_stack([u, v]).astype(int), valid


def _draw_bev_box(image, box, x_range, y_range, color, thickness=2):
    height, width = image.shape[:2]
    corners = _box_corners(box)[[0, 2, 6, 4], :]
    pixels, valid = _bev_pixels(corners, x_range, y_range, width, height)
    if valid.any():
        pixels = pixels.tolist()
        for idx in range(4):
            cv2.line(image, tuple(pixels[idx]), tuple(pixels[(idx + 1) % 4]), color, thickness, cv2.LINE_AA)
        center, _ = _bev_pixels(np.array([[box['x'], box['y'], box['z']]]), x_range, y_range, width, height)
        heading = np.array([box['x'] + np.cos(box['yaw']) * box['length'] / 2.0, box['y'] + np.sin(box['yaw']) * box['length'] / 2.0, box['z']]).reshape(1, 3)
        front, _ = _bev_pixels(heading, x_range, y_range, width, height)
        cv2.line(image, tuple(center[0]), tuple(front[0]), color, 1, cv2.LINE_AA)
        return center[0]
    return None


def _draw_bev_iou(image, box, x_range, y_range, iou, occupied=None):
    height, width = image.shape[:2]
    center, valid = _bev_pixels(
        np.array([[box['x'], box['y'], box['z']]]),
        x_range,
        y_range,
        width,
        height,
    )
    if valid[0]:
        _draw_text_label(image, 'IoU3D={:.2f}'.format(iou), center[0] + np.array([4, -4]), occupied=occupied)


def _render_bev(lidar_points, radar_points, gt_boxes, pred_boxes, args):
    width, height = args.bev_size
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    for points, source in ((lidar_points, 'lidar'), (radar_points, 'radar')):
        if points is None or args.bev_source not in {source, 'both'}:
            continue
        if len(points) > args.max_bev_points:
            indices = np.linspace(0, len(points) - 1, args.max_bev_points, dtype=int)
            points = points[indices]
        pixels, valid = _bev_pixels(points, args.x_range, args.y_range, width, height)
        if np.any(valid):
            if source == 'radar':
                colors = np.full((int(valid.sum()), 3), 30, dtype=np.uint8)
            else:
                selected_z = points[valid, 2]
                z_min = float(np.percentile(selected_z, 2)) if len(selected_z) else -2.0
                z_max = float(np.percentile(selected_z, 98)) if len(selected_z) else 6.0
                if z_max <= z_min:
                    z_max = z_min + 1.0
                values = np.clip((selected_z - z_min) / (z_max - z_min) * 255.0, 0, 255).astype(np.uint8)
                colors = cv2.applyColorMap(values.reshape(-1, 1), cv2.COLORMAP_WINTER).reshape(-1, 3)
                colors = (0.65 * colors + 89.25).astype(np.uint8)
            for point, color in zip(pixels[valid], colors):
                radius = 1 if source == 'lidar' else 1
                if radius <= 1:
                    image[int(point[1]), int(point[0])] = tuple(int(value) for value in color)
                else:
                    cv2.circle(image, tuple(point), radius, tuple(int(value) for value in color), -1)
    gt_color = getattr(args, 'gt_color', (0, 0, 255))
    pred_color = getattr(args, 'pred_color', (0, 255, 0))
    if getattr(args, 'show_gt', True):
        for box in gt_boxes:
            _draw_bev_box(image, box, args.x_range, args.y_range, gt_color)
    pred_ious = getattr(args, 'pred_ious', None)
    if getattr(args, 'show_pred', True):
        for box in pred_boxes:
            _draw_bev_box(image, box, args.x_range, args.y_range, pred_color)
    if getattr(args, 'show_iou', False) and pred_ious is not None:
        occupied = []
        for box in gt_boxes + pred_boxes:
            pixels, _ = _bev_pixels(_box_bev_corners(box), args.x_range, args.y_range, width, height)
            _reserve_box_rectangle(image, pixels, occupied)
        for index, box in enumerate(pred_boxes):
            _draw_bev_iou(image, box, args.x_range, args.y_range, pred_ious[index], occupied)
    return image
def _render_points_bev(points, args, source='lidar'):
    """
    Render raw LiDAR / sparse 4D radar input into BEV.
    Used for overview temporal input visualization.
    """

    width, height = args.bev_size

    image = np.ones(
        (height, width, 3),
        dtype=np.uint8
    ) * 255


    if points is None or len(points) == 0:
        return image


    if len(points) > args.max_bev_points:
        ids = np.linspace(
            0,
            len(points)-1,
            args.max_bev_points,
            dtype=int
        )
        points = points[ids]


    pixels, valid = _bev_pixels(
        points,
        args.x_range,
        args.y_range,
        width,
        height
    )


    if not np.any(valid):
        return image


    if source == 'radar':

        # radar points: black
        color = (30,30,30)

    else:

        # lidar points: blue-ish
        color = (255,100,0)


    for p in pixels[valid]:

        cv2.circle(
            image,
            tuple(p),
            1,
            color,
            -1
        )


    return image

def visualize_temporal_input2(
        frame_ids,
        dataset_root,
        output_dir,
        bev_args,
        radar_folder='sparse_radar_tensor_wide_range/rtnh_wider_1p_1'
):

    """
    Visualize consecutive LiDAR and 4D radar inputs.

    frame_ids:
        example:
        ['15_000469',
         '15_000470',
         '15_000471']
    """


    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    lidar_imgs = []
    radar_imgs = []


    for idx, frame_id in enumerate(frame_ids):

        seq, lidar_idx = frame_id.split('_')


        # ---------- LiDAR ----------
        lidar_path = (
            Path(dataset_root)
            /
            seq
            /
            'os2-64'
            /
            f'os2-64_{lidar_idx}.pcd'
        )


        lidar_points = _load_pcd_xyz(
            lidar_path
        )


        lidar_bev = _render_points_bev(
            lidar_points,
            bev_args,
            source='lidar'
        )


        cv2.imwrite(
            str(output_dir / f'lidar_{idx}.png'),
            lidar_bev
        )


        lidar_imgs.append(
            lidar_bev
        )


        # ---------- 4D Radar ----------
        radar_path = (
            Path(dataset_root)
            /
            radar_folder
            /
            seq
            /
            f'sprdr_{lidar_idx}.npy'
        )


        radar_points = _load_sparse_radar_xyz(
            radar_path
        )


        radar_bev = _render_points_bev(
            radar_points,
            bev_args,
            source='radar'
        )


        cv2.imwrite(
            str(output_dir / f'radar_{idx}.png'),
            radar_bev
        )


        radar_imgs.append(
            radar_bev
        )


    # ---------- temporal overview ----------

    lidar_strip = cv2.hconcat(
        lidar_imgs
    )

    radar_strip = cv2.hconcat(
        radar_imgs
    )


    overview = cv2.vconcat(
        [
            lidar_strip,
            radar_strip
        ]
    )


    cv2.imwrite(
        str(output_dir/'temporal_input.png'),
        overview
    )


def _load_fusion_points(lidar_points, radar_points, lidar_path, radar_path, radar_offset):
    """Load both point sources for the additional sparse-radar BEV output."""
    radar_loaded = False
    if lidar_points is None and lidar_path is not None and lidar_path.exists():
        lidar_points = _load_pcd_xyz(lidar_path)
    if radar_points is None and radar_path is not None and radar_path.exists():
        radar_points = _load_sparse_radar_xyz(radar_path)
        radar_loaded = True
    if radar_loaded:
        radar_points = _convert_points_coord(radar_points, radar_offset, 'radar')
    return lidar_points, radar_points

def _load_temporal_frame(frame_id, dataset_root):
    """
    Load one K-Radar frame:
    LiDAR + sparse 4D radar + GT boxes
    """

    sequence, index = frame_id.split('_')

    # K-Radar uses 5 digit index
    index = str(int(index)).zfill(5)

    lidar_path = (
        Path(dataset_root)
        / sequence
        / 'os2-64'
        / f'os2-64_{index}.pcd'
    )

    radar_path = (
        Path(dataset_root)
        / 'sparse_radar_tensor_wide_range'
        / 'rtnh_wider_1p_1'
        / sequence
        / f'sprdr_{index}.npy'
    )


    lidar_points = _load_pcd_xyz(lidar_path)

    radar_points = _load_sparse_radar_xyz(
        radar_path
    )


    label_path = _find_revised_label(
        REPO_ROOT /
        'tools/revise_label/kradar_revised_label_v2_1/KRadar_revised_visibility',
        frame_id
    )


    gt_boxes = _parse_gt_boxes(label_path)


    return (
        lidar_points,
        radar_points,
        gt_boxes
    )


def _render_temporal_bev(
        frames,
        source='lidar',
        args=None):


    image = np.ones(
        (args.bev_size[1],
         args.bev_size[0],
         3),
        dtype=np.uint8
    ) * 255


    # Keep all input frames as the point-cloud background and draw each
    # frame's original GT boxes with it.
    last_frame_index = len(frames) - 1
    for frame_idx, data in enumerate(frames):

        lidar_points, radar_points, gt_boxes = data


        if source == 'lidar':

            points = lidar_points
            color = (255,0,0)   # all lidar points same color


        else:

            points = radar_points
            color = (30,30,30)      # all radar points same color

        pixels, valid = _bev_pixels(
            points,
            args.x_range,
            args.y_range,
            args.bev_size[0],
            args.bev_size[1]
        )


        for p in pixels[valid]:

            cv2.circle(
                image,
                tuple(p),
                1,
                color,
                -1
            )
        if frame_idx == last_frame_index:
            box_color = (0, 0, 255)
        else:
            progress = frame_idx / max(1, last_frame_index)
            shade = int(round(130.0 + 90.0 * progress))
            box_color = (shade, shade, shade)
        for box in gt_boxes:
            _draw_bev_box(
                image,
                box,
                args.x_range,
                args.y_range,
                box_color,
            )


    return image


def _infer_path(dataset_root, sequence, index, folder, prefix, extension):
    path = Path(dataset_root) / str(sequence) / folder / '{}_{}.{}'.format(prefix, index, extension)
    return path


@lru_cache(maxsize=64)
def _sequence_label_names(dataset_root, sequence):
    # Match KRadarDetection_v2_0_seq._label_sort_key and its sequence-17
    # source override. Evaluation IDs refer to this list before split filtering.
    source = Path('/home/gwk/17/info_label') if sequence == '17' else Path(dataset_root) / sequence / 'info_label'
    def sort_key(name):
        stem = Path(name).stem
        try:
            radar, lidar = stem.split('-')
            return int(radar), int(lidar)
        except ValueError:
            return stem
    return tuple(sorted((path.name for path in source.iterdir()), key=sort_key))


def _find_revised_label(label_root, frame_id, frame_id_kind='lidar', dataset_root=None):
    sequence, index = frame_id.split('_')
    sequence = str(int(sequence))
    if frame_id_kind == 'sequence_index':
        names = _sequence_label_names(str(dataset_root or DEFAULT_HEADLESS_CONFIG['dataset_root']), sequence)
        try:
            path = Path(label_root) / sequence / names[int(index)]
        except IndexError as exc:
            raise ValueError('Evaluation frame index out of range: {}'.format(frame_id)) from exc
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    if frame_id_kind != 'lidar':
        raise ValueError('Unknown frame ID convention: {}'.format(frame_id_kind))
    labels = sorted((Path(label_root) / sequence).glob('*_{:05d}.txt'.format(int(index))))
    if not labels:
        raise FileNotFoundError('No revised label found for frame {}'.format(frame_id))
    return labels[0]


def _scene_paths(args):
    label = Path(args.label).resolve()
    sequence = args.sequence or label.parent.name
    radar_idx, lidar_idx, camera_idx = _header_indices(label)
    root = Path(args.dataset_root)
    paths = {
        'label': label,
        'camera': Path(args.camera) if args.camera else _infer_path(root, sequence, camera_idx, 'cam-front', 'cam-front', 'png'),
        'lidar': Path(args.lidar) if args.lidar else _infer_path(root, sequence, lidar_idx, 'os2-64', 'os2-64', 'pcd'),
        'radar': Path(args.radar) if args.radar else _infer_path(root / 'sparse_radar_tensor_wide_range' / 'rtnh_wider_1p_1', sequence, radar_idx, '', 'sprdr', 'npy'),
        'calib': Path(args.calib_radar_lidar) if args.calib_radar_lidar else root / sequence / 'info_calib/calib_radar_lidar.txt',
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError('{} input missing: {}'.format(name, path))
    return paths


def _radar_offset(args, paths):
    values = [float(value) for value in paths['calib'].read_text().splitlines()[1].split(',')]
    return np.array([values[1], values[2], args.z_offset], dtype=float)


def _camera_visible(box, intrinsics, transform, width, height):
    from utils.util_calib import project_points_to_image
    pixels, depth = project_points_to_image(_box_corners(box), intrinsics, transform)
    pixels = pixels[(depth > 0.1) & np.isfinite(pixels).all(axis=1)]
    if len(pixels) < 4:
        return False
    low = np.maximum(pixels.min(axis=0), [0, 0])
    high = np.minimum(pixels.max(axis=0), [width - 1, height - 1])
    size = high - low
    return bool(size[0] >= 4 and size[1] >= 4 and size.prod() >= 80)


def _choose_visible_case(candidates, kind, args, config, condition):
    """Keep the requested error and a correct match visible in camera views."""
    from utils.util_calib import get_matrices_from_dict_calib
    from utils.vis_frame_selection import analyze_frame
    with open(args.calib_yaml) as stream:
        size, intrinsics, distortion, transform = get_matrices_from_dict_calib(yaml.safe_load(stream))
    if not args.no_undistort:
        intrinsics, _ = cv2.getOptimalNewCameraMatrix(intrinsics, distortion, size, alpha=0.0)
    skipped = []
    accurate_match_fallback = None
    offset_match_fallback = None
    # Favor visibly busy missed-detection scenes and sparse-GT false positives.
    # Keep all candidates available when a weather does not contain such scenes.
    candidates = sorted(candidates, key=lambda item: not (
        item['gt_count'] >= config['miss_min_preferred_gt'] if kind == 'missed'
        else item['gt_count'] <= config['fp_max_preferred_gt']))
    for candidate in candidates:
        job = argparse.Namespace(**vars(args))
        try:
            job.label = str(_find_revised_label(config['label_root'], candidate['frame_id'],
                                              config.get('frame_id_kind', 'lidar'), args.dataset_root))
            paths = _scene_paths(job)
            offset = _radar_offset(job, paths)
            raw_gt = _parse_eval_gt_boxes(candidate['gt_path'])
            for run in config['runs'].values():
                base = config['log_root'] / run / 'test_kitti' / ('epoch_{}_total'.format(config['epoch'])) / config['conf'] / condition
                other_gt = base / 'gts' / (candidate['frame_id'] + '.txt')
                other_pred = base / 'preds' / (candidate['frame_id'] + '.txt')
                if not other_pred.is_file():
                    raise FileNotFoundError(str(other_pred))
                if _parse_eval_gt_boxes(other_gt) != raw_gt:
                    raise ValueError('Evaluation GT differs between runs: {}'.format(other_gt))
        except (FileNotFoundError, ValueError) as exc:
            skipped.append(str(exc))
            continue
        full_gt, annotation_source, _ = _load_full_label_boxes(job)
        if config.get('avoid_pedestrian_frames', False) and _frame_has_pedestrians(job, annotation_source):
            continue
        gt = [_convert_box_coord(box, offset, args.gt_coord) for box in full_gt]
        pred = [_convert_box_coord(box, offset, 'radar') for box in _parse_prediction(candidate['pred_path'])]
        preferred_count = (len(gt) >= config['miss_min_preferred_gt'] if kind == 'missed'
                           else len(gt) <= config['fp_max_preferred_gt'])
        full_stats = analyze_frame(gt, pred, _box_iou_3d, config['match_iou'])
        full_count_ok = len(gt) > len(pred) if kind == 'missed' else len(pred) > len(gt)
        if not (full_count_ok and full_stats['tp'] >= 1):
            continue
        visible_gt = {i for i, box in enumerate(gt) if _camera_visible(box, intrinsics, transform, *size)}
        visible_pred = {i for i, box in enumerate(pred) if _camera_visible(box, intrinsics, transform, *size)}
        visible_matches = [m for m in full_stats['matches'] if m['gt_index'] in visible_gt and m['pred_index'] in visible_pred]
        soft_matches = [m for m in visible_matches if m['iou'] <= 0.75]
        fn_visible = visible_gt.intersection(full_stats['unmatched_gt_indices'])
        fp_visible = visible_pred.intersection(full_stats['unmatched_pred_indices'])
        count_ok = len(visible_gt) > len(visible_pred) if kind == 'missed' else len(visible_pred) > len(visible_gt)
        error_visible = fn_visible if kind == 'missed' else fp_visible
        if not (visible_matches and count_ok and error_visible):
            continue
        result = dict(candidate)
        result.update({
            'condition': condition, 'case': kind, 'label_path': str(paths['label']),
            'visible_gt_count': len(visible_gt), 'visible_pred_count': len(visible_pred),
            'visible_tp': len(visible_matches), 'visible_fn': len(fn_visible), 'visible_fp': len(fp_visible),
            'visible_soft_match_count': len(soft_matches),
            'full_annotation_stats': full_stats,
            'sensor_lidar_index': _header_indices(paths['label'])[1],
            'sensor_camera_index': _header_indices(paths['label'])[2],
            'selection_note': '',
        })
        if soft_matches:
            if preferred_count:
                return result
            if offset_match_fallback is None:
                offset_match_fallback = result
            continue
        if accurate_match_fallback is None or (preferred_count and not accurate_match_fallback['preferred_full_gt_count']):
            result['selection_note'] = (
                'No eligible frame has a visible correct match with 3D IoU <= 0.75. '
                'Kept the real count-gap/error case; its correct match is more accurately localized.'
            )
            result['preferred_full_gt_count'] = preferred_count
            accurate_match_fallback = result
    if offset_match_fallback is not None:
        return offset_match_fallback
    if accurate_match_fallback is not None:
        print('[Selection note] {} / {}: {}'.format(condition, kind, accurate_match_fallback['selection_note']), flush=True)
        return accurate_match_fallback
    detail = '; '.join(skipped[:3])
    raise RuntimeError('No {} / {} frame meets the count, visible error, and correct-but-offset match requirements. {}'
                       .format(condition, kind, detail))


def _write_selection_report(output_root, config, cases):
    """Record real selection statistics separately from the unannotated PNGs."""
    from utils.vis_frame_selection import RANKING_DESCRIPTION
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        'selection_run': config['selection_run'], 'runs': config['runs'],
        'epoch': config['epoch'], 'confidence': config['conf'],
        'checkpoint': config.get('checkpoint'),
        'checkpoint_sha256': config.get('checkpoint_sha256'),
        'frame_id_kind': config.get('frame_id_kind', 'lidar'),
        'match_iou_3d': config['match_iou'],
        'ranking': RANKING_DESCRIPTION,
        'preferred_counts': {'missed_min_gt': config['miss_min_preferred_gt'], 'false_positive_max_gt': config['fp_max_preferred_gt']},
        'selection_note': 'Qualitative error cases ranked using unmodified evaluation logs and checked against full annotations; not representative performance statistics. No boxes are modified, dropped, or added.',
        'rendered_boxes': 'gt_and_prediction',
        'box_colors_bgr': {'gt': [0, 0, 255], 'prediction': [0, 255, 0]},
        'selection_uses_full_annotation_visibility': True,
        'rendered_gt_source': 'full_annotation_without_class_roi_or_visibility_filtering',
        'show_iou': False,
        'views': ['camera.png', 'lidar.png', 'lidar_radar.png', 'lidar_radar_camera.png', 'lidar_camera.png'],
        'cases': cases,
    }
    (output_root / 'selection.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    lines = [
        '# Weather failure-case visualization', '',
        'Reference: `{}`, epoch {}, confidence {}. Selected {} frames for {} configured run(s).'.format(config['selection_run'], config['epoch'], config['conf'], len(cases), len(config['runs'])), '',
        'Selection uses class-aware one-to-one 3D matching at IoU >= {:.2f}, preferring visible correct matches with IoU <= 0.75. Exceptions are recorded below. IoU values are never drawn on the images.'.format(config['match_iou']), '',
        'Missed cases require GT > Pred and FN >= 1. False-positive cases require Pred > GT and FP >= 1. Correct matches are required in both. These requirements are checked against full annotations as well as the evaluation logs; the count gap, an error, and a correct match must also be visible in the camera.', '',
        'Prefer missed cases with at least {} GT boxes and false-positive cases with at most {} GT boxes when available.'.format(config['miss_min_preferred_gt'], config['fp_max_preferred_gt']), '',
        'Missed ranking score: `{}`. False-positive ranking score: `{}`. First prefer frames with an offset correct match; exact matching and tie-breaking rules are recorded in selection.json.'.format(RANKING_DESCRIPTION['missed_score'], RANKING_DESCRIPTION['false_positive_score']), '',
        'These are deliberately selected error examples, not a representative evaluation sample. The first table describes the filtered evaluation logs used for ranking. Images use full annotations in LiDAR coordinates, omitting pedestrian classes without ROI or R/L/L1 filtering. GT boxes are red; predictions are green in every view.', '',
        '| Weather | Case | Frame | Run | Evaluation GT | Pred | TP | FN | FP | Mean matched 3D IoU |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    if config.get('checkpoint'):
        lines[4:4] = ['Checkpoint: `{}` (SHA256 `{}`).'.format(config['checkpoint'], config.get('checkpoint_sha256')), '']
    for case in cases:
        for name, stats in case['models'].items():
            lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.3f} |'.format(
                case['condition'], case['case'], case['frame_id'], name,
                stats['gt_count'], stats['pred_count'], stats['tp'], stats['fn'], stats['fp'], stats['mean_tp_iou'] or 0.0))
    lines += ['', 'Frame IDs use `{}`; actual sensor indices are recorded below.'.format(config.get('frame_id_kind', 'lidar')), '',
              '| Evaluation ID | LiDAR index | Camera index |', '|---|---|---|']
    lines += ['| {} | {} | {} |'.format(case['frame_id'], case['sensor_lidar_index'], case['sensor_camera_index']) for case in cases]
    notes = [case for case in cases if case.get('selection_note')]
    if notes:
        lines += ['', 'Selection limitations:', '']
        lines += ['- {} / {} / {}: {}'.format(case['condition'], case['case'], case['frame_id'], case['selection_note']) for case in notes]
    lines += ['', 'Rendered annotation counts (separate from filtered evaluation GT):', '',
              '| Weather | Case | Frame | Full annotation GT | Pred | Full TP | Full FN | Full FP | Annotation source |',
              '|---|---|---|---:|---:|---:|---:|---:|---|']
    for case in cases:
        stats = case['full_annotation_stats']
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            case['condition'], case['case'], case['frame_id'],
            case['rendered_gt_count'], stats['pred_count'], stats['tp'], stats['fn'], stats['fp'], case['rendered_gt_path']))
    source_notes = [case for case in cases if case['rendered_gt_note']]
    if source_notes:
        lines += ['', 'Annotation source notes:', '']
        lines += ['- {}: {}'.format(case['frame_id'], case['rendered_gt_note']) for case in source_notes]
    lines += ['', 'Each `<weather>/<case>_<frame>/<run>/` contains five PNGs:', '',
              '- `camera.png`: camera + GT/prediction boxes.',
              '- `lidar.png`: LiDAR BEV + GT/prediction boxes.',
              '- `lidar_radar.png`: LiDAR and sparse radar BEV + GT/prediction boxes.',
              '- `lidar_radar_camera.png`: camera with LiDAR and radar projected into it + GT/prediction boxes.',
              '- `lidar_camera.png`: camera with LiDAR projected into it + GT/prediction boxes.', '',
              'GT boxes are red; predictions are green in every view. IoU text is never drawn. Sparse radar points are magenta in camera views and dark gray in BEV.', '']
    lines += ['BEV extents expand when necessary to include every annotated GT box. Camera images remain limited to the actual camera field of view.', '']
    (output_root / 'selection.md').write_text('\n'.join(lines))


def run_paper_batch(args):
    from utils.vis_frame_selection import analyze_frame, rank_weather_candidates
    config = PAPER_BATCH_CONFIG
    output_root = Path(args.output_root) if args.output_root else config['output_root']
    reference_run = config['runs'][config['selection_run']]
    reference_root = config['log_root'] / reference_run / 'test_kitti' / ('epoch_{}_total'.format(config['epoch'])) / config['conf']
    cases = []
    conditions = getattr(args, 'weather', None) or config['conditions']
    for condition in conditions:
        print('[Select] {}'.format(condition), flush=True)
        ranked = rank_weather_candidates(reference_root / condition, _parse_eval_gt_boxes, _parse_prediction, _box_iou_3d, config['match_iou'])
        for kind in ('missed', 'false_positive'):
            case = _choose_visible_case(ranked[kind], kind, args, config, condition)
            label_job = argparse.Namespace(**vars(args))
            label_job.label = case['label_path']
            full_gt, full_gt_source, full_gt_note = _load_full_label_boxes(label_job)
            case.update(rendered_gt_count=len(full_gt), rendered_gt_path=str(full_gt_source),
                        rendered_gt_note=full_gt_note)
            case['models'] = {}
            for name, run in config['runs'].items():
                base = config['log_root'] / run / 'test_kitti' / ('epoch_{}_total'.format(config['epoch'])) / config['conf'] / condition
                gt_path = base / 'gts' / (case['frame_id'] + '.txt')
                pred_path = base / 'preds' / (case['frame_id'] + '.txt')
                stats = analyze_frame(_parse_eval_gt_boxes(gt_path), _parse_prediction(pred_path), _box_iou_3d, config['match_iou'])
                stats.update({'gt_path': str(gt_path), 'pred_path': str(pred_path)})
                case['models'][name] = stats
            cases.append(case)
            print('[Selected] {} {} {} GT={} Pred={} TP={} FN={} FP={}'.format(condition, kind, case['frame_id'], case['gt_count'], case['pred_count'], case['tp'], case['fn'], case['fp']), flush=True)
    _write_selection_report(output_root, config, cases)
    if args.select_only:
        return
    for case in cases:
        scene = None
        for name, stats in case['models'].items():
            job = argparse.Namespace(**vars(args))
            job.label = case['label_path']
            # Evaluation GT has class/ROI filters and is unsuitable for
            # showing all annotated objects in the full camera scene.
            job.eval_gt = None
            job.pred = stats['pred_path']
            job.pred_coord = 'radar'
            job.x_range = [0.0, 80.0]
            job.output_dir = str(output_root / case['condition'] / ('{}_{}'.format(case['case'], case['frame_id'])) / name)
            scene = save_single_frame(job, scene=scene)
    _remove_superseded_comparison_scenes(output_root, config, cases, conditions)
    print('[Done] {} scenes x {} models x 5 views: {}'.format(len(cases), len(config['runs']), output_root), flush=True)


def _remove_superseded_comparison_scenes(output_root, config, cases, conditions):
    """Remove only obsolete generated scenes with the expected five-view layout."""
    selected = {output_root / c['condition'] / (c['case'] + '_' + c['frame_id']) for c in cases}
    runs = set(config['runs'])
    views = {'camera.png', 'lidar.png', 'lidar_radar.png', 'lidar_radar_camera.png', 'lidar_camera.png'}
    for condition in conditions:
        for directory in (output_root / condition).iterdir():
            if not directory.is_dir() or directory in selected:
                continue
            if {p.name for p in directory.iterdir()} != runs:
                continue
            if not all((directory / name).is_dir() and {p.name for p in (directory / name).iterdir()} == views for name in runs):
                continue
            for name in runs:
                for view in views:
                    (directory / name / view).unlink()
                (directory / name).rmdir()
            directory.rmdir()


def _prepare_five_views(args):
    from utils.util_calib import get_matrices_from_dict_calib, prepare_image_for_projection
    paths = _scene_paths(args)
    offset = _radar_offset(args, paths)
    lidar = _load_pcd_xyz(paths['lidar'])
    radar = _convert_points_coord(_load_sparse_radar_xyz(paths['radar']), offset, 'radar')
    image = cv2.imread(str(paths['camera']))
    if image is None:
        raise ValueError('Unreadable camera image: {}'.format(paths['camera']))
    if image.shape[1] >= 2 * image.shape[0] * 1.5:
        image = image[:, :image.shape[1] // 2] if args.camera_view == 'front0' else image[:, image.shape[1] // 2:]
    with open(args.calib_yaml) as stream:
        calibration = get_matrices_from_dict_calib(yaml.safe_load(stream))
    image, intrinsics, transform = prepare_image_for_projection(image, calibration, not args.no_undistort)
    backgrounds = {'camera': image}
    for name, use_radar in [('lidar_camera', False), ('lidar_radar_camera', True)]:
        overlay = image.copy()
        _draw_projected_points(overlay, lidar, intrinsics, transform, args.max_project_points, args.point_radius)
        projected = cv2.addWeighted(overlay, args.alpha, image, 1.0 - args.alpha, 0)
        if use_radar:
            radar_layer = projected.copy()
            _draw_projected_points(radar_layer, radar, intrinsics, transform, args.max_project_radar_points, 1, color=(255, 0, 255))
            projected = cv2.addWeighted(radar_layer, args.radar_alpha, projected, 1.0 - args.radar_alpha, 0)
        backgrounds[name] = projected
    bev_args = argparse.Namespace(**vars(args))
    bev_args.show_iou = False
    bev_args.show_pred = False
    if getattr(args, 'eval_gt', None):
        gt = [_convert_box_coord(box, offset, 'radar') for box in _parse_eval_gt_boxes(args.eval_gt)]
    else:
        full_gt, _, _ = _load_full_label_boxes(args)
        gt = [_convert_box_coord(box, offset, args.gt_coord) for box in full_gt]
    bev_args.x_range, bev_args.y_range = _gt_bev_ranges(gt, args.x_range, args.y_range, args.bev_size)
    for name, source in [('lidar', 'lidar'), ('lidar_radar', 'both')]:
        bev_args.bev_source = source
        backgrounds[name] = _render_bev(lidar, radar, [], [], bev_args)
    return {'backgrounds': backgrounds, 'offset': offset, 'intrinsics': intrinsics, 'transform': transform,
            'x_range': bev_args.x_range, 'y_range': bev_args.y_range}


def _draw_gt_prediction_boxes(image, gt, pred, draw_box):
    """Keep both colors visible when a distant prediction fully covers a GT edge.

    Restore short red portions only along an already drawn GT outline. Neither
    box geometry nor line width changes; shared edges retain green portions.
    """
    for box in gt:
        draw_box(image, box, (0, 0, 255))
    for box in pred:
        draw_box(image, box, (0, 255, 0))
    red_pixels = np.all(image == (0, 0, 255), axis=2)
    for box in gt:
        mask_image = np.zeros_like(image)
        draw_box(mask_image, box, (0, 0, 255))
        mask = np.all(mask_image == (0, 0, 255), axis=2)
        if not mask.any() or red_pixels[mask].any():
            continue
        rows, cols = np.nonzero(mask)
        red = ((rows + cols) // 6) % 2 == 0
        if red.all() or not red.any():
            red = np.arange(len(rows)) < max(1, len(rows) // 2)
        image[rows[red], cols[red]] = (0, 0, 255)
        red_pixels[rows[red], cols[red]] = True


def save_single_frame(args, scene=None, views=None):
    """Save five views with equally thick red GT and green predictions, no text."""
    if scene is None:
        scene = _prepare_five_views(args)
    offset = scene['offset']
    if getattr(args, 'eval_gt', None):
        gt = [_convert_box_coord(box, offset, 'radar') for box in _parse_eval_gt_boxes(args.eval_gt)]
    else:
        full_gt, source, note = _load_full_label_boxes(args)
        gt = [_convert_box_coord(box, offset, args.gt_coord) for box in full_gt]
        if note:
            print('[GT source] {}: {} {}'.format(source, note, args.label), flush=True)
    gt = [box for box in gt if not _is_pedestrian_class(box['class'])]
    pred = [] if getattr(args, 'gt_only', False) else [
        _convert_box_coord(box, offset, args.pred_coord)
        for box in _parse_prediction(args.pred, args.pred_format)
        if not _is_pedestrian_class(box['class'])]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_views = views or ('camera', 'lidar', 'lidar_radar', 'lidar_radar_camera', 'lidar_camera')
    if not set(selected_views).issubset(scene['backgrounds']):
        raise ValueError('Unknown visualization view: {}'.format(selected_views))
    for name in selected_views:
        image = scene['backgrounds'][name].copy()
        with_camera = 'camera' in name
        def draw_box(target, box, color):
            if with_camera:
                _draw_camera_box(target, box, scene['intrinsics'], scene['transform'], color, args.line_thickness)
            else:
                _draw_bev_box(target, box, scene['x_range'], scene['y_range'], color, thickness=args.line_thickness)
        _draw_gt_prediction_boxes(image, gt, pred, draw_box)
        path = output_dir / (name + '.png')
        if not cv2.imwrite(str(path), image):
            raise OSError('Failed to write {}'.format(path))
    print('[Saved] {} ({} views; GT={}, Pred={})'.format(output_dir, len(selected_views), len(gt), len(pred)), flush=True)
    return scene


def visualize_temporal_input(
            frame_ids,
            dataset_root,
            output_dir,
            args):

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )
    frames=[]


    for frame_id in frame_ids:

        data=_load_temporal_frame(
            frame_id,
            dataset_root
        )

        frames.append(data)


    lidar_img = _render_temporal_bev(
        frames,
        'lidar',
        args
    )


    radar_img = _render_temporal_bev(
        frames,
        'radar',
        args
    )


    overview=cv2.vconcat(
        [
            lidar_img,
            radar_img
        ]
    )


    cv2.imwrite(
        str(Path(output_dir) /
            'temporal_input.png'),
        overview
    )


def run_headless():
    parser = argparse.ArgumentParser(description='One distant pedestrian-free scene per weather, five views, red GT only (default); no model inference or IoU text.')
    parser.add_argument('--headless', action='store_true', help='save images instead of starting the GUI')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--gt-only', action='store_true', help='select one distant GT-only scene per weather (default)')
    mode.add_argument('--paper-batch', action='store_true', help='legacy epoch-32 prediction comparison: two cases per weather')
    mode.add_argument('--single-frame', action='store_true', help='render only the specified/default frame')
    parser.add_argument('--output-root', help='batch output directory')
    parser.add_argument('--weather', nargs='+', choices=COMPARISON_BATCH_CONFIG['conditions'],
                        help='select/render only these weather categories; retain other saved categories')
    parser.add_argument('--select-only', action='store_true', help='save hidden selection provenance without rendering')
    parser.add_argument('--label', default=str(DEFAULT_HEADLESS_CONFIG['label']))
    parser.add_argument('--pred', default=str(DEFAULT_HEADLESS_CONFIG['pred']))
    parser.add_argument('--eval-gt', help='explicitly use filtered KITTI evaluation GT instead of full annotations (radar coordinates)')
    parser.add_argument('--dataset-root', default=str(DEFAULT_HEADLESS_CONFIG['dataset_root']))
    parser.add_argument('--sequence')
    parser.add_argument('--camera')
    parser.add_argument('--lidar')
    parser.add_argument('--radar')
    parser.add_argument('--calib-radar-lidar')
    parser.add_argument('--calib-yaml', default=str(DEFAULT_HEADLESS_CONFIG['calib_yaml']))
    parser.add_argument('--camera-view', choices=['front0', 'front1'], default=DEFAULT_HEADLESS_CONFIG['camera_view'])
    parser.add_argument('--gt-coord', choices=['lidar', 'radar'], default=DEFAULT_HEADLESS_CONFIG['gt_coord'])
    parser.add_argument('--pred-coord', choices=['lidar', 'radar'], default=DEFAULT_HEADLESS_CONFIG['pred_coord'])
    parser.add_argument('--pred-format', choices=['auto', 'kitti', 'pp_bbox', 'json'], default=DEFAULT_HEADLESS_CONFIG['pred_format'])
    parser.add_argument('--z-offset', type=float, default=DEFAULT_HEADLESS_CONFIG['z_offset'])
    parser.add_argument('--max-project-points', type=int, default=DEFAULT_HEADLESS_CONFIG['max_project_points'])
    parser.add_argument('--max-project-radar-points', type=int, default=DEFAULT_HEADLESS_CONFIG['max_project_radar_points'])
    parser.add_argument('--radar-alpha', type=float, default=DEFAULT_HEADLESS_CONFIG['radar_alpha'])
    parser.add_argument('--max-bev-points', type=int, default=DEFAULT_HEADLESS_CONFIG['max_bev_points'])
    parser.add_argument('--point-radius', type=int, default=DEFAULT_HEADLESS_CONFIG['point_radius'])
    parser.add_argument('--line-thickness', type=int, default=DEFAULT_HEADLESS_CONFIG['line_thickness'])
    parser.add_argument('--alpha', type=float, default=DEFAULT_HEADLESS_CONFIG['alpha'])
    parser.add_argument('--bev-size', nargs=2, type=int, default=DEFAULT_HEADLESS_CONFIG['bev_size'], metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--x-range', nargs=2, type=float, default=DEFAULT_HEADLESS_CONFIG['x_range'], metavar=('MIN', 'MAX'))
    parser.add_argument('--y-range', nargs=2, type=float, default=DEFAULT_HEADLESS_CONFIG['y_range'], metavar=('MIN', 'MAX'))
    parser.add_argument('--output-dir', default=str(DEFAULT_HEADLESS_CONFIG['output_dir']))
    parser.add_argument('--no-undistort', action='store_true', default=DEFAULT_HEADLESS_CONFIG['no_undistort'])
    args = parser.parse_args()
    if args.single_frame:
        if args.weather:
            parser.error('--weather applies only to batch selection')
        if args.select_only:
            parser.error('--select-only applies only to batch selection')
        save_single_frame(args)
    else:
        single_flags = {'--label', '--pred', '--eval-gt', '--sequence', '--camera', '--lidar', '--radar', '--calib-radar-lidar', '--output-dir'}
        supplied = [token.split('=', 1)[0] for token in sys.argv[1:] if token.split('=', 1)[0] in single_flags]
        if supplied:
            parser.error('{} require --single-frame; use --output-root for batch output'.format(', '.join(supplied)))
        if args.paper_batch:
            from tools.render_epoch32_distinct_cases import run_distinct_batch
            run_distinct_batch(args)
        else:
            from tools.render_weather_gt_distant import run_gt_weather_batch
            run_gt_weather_batch(args)

if __name__ == '__main__':
    if '--gui' in sys.argv:
        from uis.ui_vis import startUi
        path_cfg = './configs/cfg_GUI_TOOL.yml'
        startUi(path_cfg)
    else:
        run_headless()
