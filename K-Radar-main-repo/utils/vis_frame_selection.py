"""Rank real evaluation frames for missed-detection / false-positive figures.

The caller supplies parsers and the 3D IoU implementation; this module never
imports the visualization entry point or modifies any boxes.  GT and prediction
boxes must use the same coordinate system.  Every selected frame has at least
one class-compatible, one-to-one match at the supplied IoU threshold.
"""

from pathlib import Path

import numpy as np


RANKING_DESCRIPTION = {
    'matching': 'Class-aware maximum-cardinality one-to-one 3D IoU matching.',
    'eligibility': {
        'missed': 'TP >= 1, GT > Pred, FN >= 1.',
        'false_positive': 'TP >= 1, Pred > GT, FP >= 1.',
    },
    'localization_preference': (
        'First prefer frames containing a correct match with IoU between the '
        'matching threshold and 0.75; never perturb GT or predictions.'
    ),
    'missed_score': '(FN - FP) + 1.5 * FN / GT + 2 * (1 - mean TP IoU)',
    'false_positive_score': (
        '(FP - FN) + 1.5 * FP / Pred + 2 * (1 - mean TP IoU) - 0.15 * GT'
    ),
    'tie_break': 'Lower mean TP IoU, larger relevant error count, then frame ID.',
}


def _canonical_class(box):
    name = ''.join(character for character in str(box.get('class', '')).lower()
                   if character.isalnum())
    return {'car': 'sed', 'sedan': 'sed', 'busortruck': 'bus', 'pedestrian': 'ped'}.get(name, name)


def _box_bounds(box):
    """Return an axis-aligned envelope, or None for a caller-specific box API."""
    keys = ('x', 'y', 'z', 'yaw', 'length', 'width', 'height')
    if not all(key in box for key in keys):
        return None
    values = np.asarray([box[key] for key in keys], dtype=float)
    if not np.isfinite(values).all() or np.any(values[4:] <= 0):
        raise ValueError('Boxes must have finite coordinates and positive sizes.')
    x, y, z, yaw, length, width, height = values
    cosine, sine = abs(np.cos(yaw)), abs(np.sin(yaw))
    radius = np.array([(length * cosine + width * sine) / 2,
                       (length * sine + width * cosine) / 2, height / 2])
    center = np.array([x, y, z])
    return center - radius, center + radius


def analyze_frame(gt_boxes, pred_boxes, iou_fn, iou_threshold=0.5):
    """Count TP/FP/FN using class-aware maximum-cardinality matching.

    ``iou_fn(gt_box, pred_box)`` returns their 3D IoU in [0, 1].  Augmenting
    paths avoid undercounting TP when greedy best-IoU matching blocks a second
    valid match.  Adjacency and traversal are deterministic and prefer higher
    IoUs; total matched IoU is not claimed to be globally maximized.

    ``matches`` contains dictionaries with ``gt_index``, ``pred_index`` and
    ``iou``.  The two unmatched-index lists refer to the original input lists.
    Empty inputs are supported.  Means/minima are None when TP is zero.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError('iou_threshold must be in (0, 1].')
    gt_count, pred_count = len(gt_boxes), len(pred_boxes)
    gt_classes = [_canonical_class(box) for box in gt_boxes]
    pred_classes = [_canonical_class(box) for box in pred_boxes]
    gt_bounds = [_box_bounds(box) for box in gt_boxes]
    pred_bounds = [_box_bounds(box) for box in pred_boxes]
    overlaps = np.zeros((pred_count, gt_count), dtype=float)
    adjacency = []
    for pred_index, pred_box in enumerate(pred_boxes):
        neighbours = []
        for gt_index, gt_box in enumerate(gt_boxes):
            if pred_classes[pred_index] != gt_classes[gt_index]:
                continue
            bounds_a, bounds_b = pred_bounds[pred_index], gt_bounds[gt_index]
            if bounds_a is not None and bounds_b is not None:
                if np.any(bounds_a[1] <= bounds_b[0]) or np.any(bounds_b[1] <= bounds_a[0]):
                    continue
            overlap = float(iou_fn(gt_box, pred_box))
            if not np.isfinite(overlap) or not -1e-8 <= overlap <= 1 + 1e-8:
                raise ValueError('iou_fn must return a finite value in [0, 1].')
            overlap = min(1.0, max(0.0, overlap))
            overlaps[pred_index, gt_index] = overlap
            if overlap >= iou_threshold:
                neighbours.append(gt_index)
        adjacency.append(sorted(neighbours, key=lambda index: (-overlaps[pred_index, index], index)))

    assigned_gt = [-1] * gt_count

    def augment(pred_index, visited_gt):
        for gt_index in adjacency[pred_index]:
            if gt_index in visited_gt:
                continue
            visited_gt.add(gt_index)
            previous_pred = assigned_gt[gt_index]
            if previous_pred < 0 or augment(previous_pred, visited_gt):
                assigned_gt[gt_index] = pred_index
                return True
        return False

    pred_order = sorted(range(pred_count), key=lambda index: (
        -max((overlaps[index, gt_index] for gt_index in adjacency[index]), default=0), index
    ))
    for pred_index in pred_order:
        augment(pred_index, set())
    matches = [
        {'gt_index': gt_index, 'pred_index': pred_index,
         'iou': float(overlaps[pred_index, gt_index])}
        for gt_index, pred_index in enumerate(assigned_gt) if pred_index >= 0
    ]
    matched_predictions = {match['pred_index'] for match in matches}
    ious = [match['iou'] for match in matches]
    tp = len(matches)
    return {
        'gt_count': gt_count, 'pred_count': pred_count,
        'tp': tp, 'fp': pred_count - tp, 'fn': gt_count - tp,
        'matches': matches,
        'unmatched_gt_indices': [index for index, pred in enumerate(assigned_gt) if pred < 0],
        'unmatched_pred_indices': [index for index in range(pred_count) if index not in matched_predictions],
        'mean_tp_iou': float(np.mean(ious)) if ious else None,
        'min_tp_iou': min(ious) if ious else None,
        'soft_match_count': sum(iou <= 0.75 for iou in ious),
    }


def rank_weather_candidates(condition_dir, load_gt, load_pred, iou_fn, iou_threshold=0.5):
    """Read all unique IDs in ``val.txt`` and return two sorted candidate lists.

    Each result includes analyze_frame's fields plus ``frame_id``, ``gt_path``,
    ``pred_path`` and ``selection_score``. Paths are strings for JSON export.
    The ranking formula is published in ``RANKING_DESCRIPTION``. Category
    eligibility is strict; an empty list means no frame meets the requirements,
    and is never silently replaced by a weaker candidate. Missing files fail
    explicitly instead of treating unavailable predictions as false negatives.
    """
    condition_dir = Path(condition_dir)
    ids = list(dict.fromkeys(line.strip() for line in
                            (condition_dir / 'val.txt').read_text().splitlines()
                            if line.strip()))
    results = {'missed': [], 'false_positive': []}
    for frame_number, frame_id in enumerate(ids, start=1):
        if Path(frame_id).name != frame_id or frame_id in {'.', '..'}:
            raise ValueError('Invalid evaluation frame ID: {}'.format(frame_id))
        gt_path = condition_dir / 'gts' / '{}.txt'.format(frame_id)
        pred_path = condition_dir / 'preds' / '{}.txt'.format(frame_id)
        for path in (gt_path, pred_path):
            if not path.is_file():
                raise FileNotFoundError('Incomplete evaluation frame: {}'.format(path))
        record = analyze_frame(load_gt(gt_path), load_pred(pred_path), iou_fn, iou_threshold)
        record.update(frame_id=frame_id, gt_path=str(gt_path), pred_path=str(pred_path))
        if record['tp'] >= 1:
            gt_count, pred_count = record['gt_count'], record['pred_count']
            fn, fp = record['fn'], record['fp']
            localization_term = 2 * (1 - record['mean_tp_iou'])
            if gt_count > pred_count and fn >= 1:
                record['selection_score'] = (fn - fp) + 1.5 * fn / gt_count + localization_term
                results['missed'].append(record)
            elif pred_count > gt_count and fp >= 1:
                record['selection_score'] = (fp - fn) + 1.5 * fp / pred_count + localization_term - 0.15 * gt_count
                results['false_positive'].append(record)
        if frame_number % 2000 == 0:
            print('[Selection] {}: {}/{} frames'.format(condition_dir.name, frame_number, len(ids)), flush=True)
    for category, records in results.items():
        error_key = 'fn' if category == 'missed' else 'fp'
        records.sort(key=lambda record: (
            -int(record['soft_match_count'] > 0), -record['selection_score'],
            record['mean_tp_iou'], -record[error_key], record['frame_id'],
        ))
    print('[Selection] {}: {} frames; {} missed / {} false-positive candidates'.format(
        condition_dir.name, len(ids), len(results['missed']), len(results['false_positive'])), flush=True)
    return results
