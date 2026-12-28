"""Detached, paired statistics for the LiDAR BEV temporal residual."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


WEATHERS = ('normal', 'overcast', 'fog', 'rain', 'sleet', 'lightsnow', 'heavysnow')
BASE_REGIONS = ('bev', 'gt', 'background', 'raw_empty', 'gt_raw_empty')
TARGET_POINT_REGIONS = (
    'gt_target_supported',
    'gt_nontarget_only',
    'gt_no_current_point',
)
REGIONS = BASE_REGIONS + TARGET_POINT_REGIONS
HISTORY_SUBSETS = ('all_frames', 'with_history', 'full_history')
DEFAULT_CONFIG = {
    'ABS_THRESHOLDS': [0.0001],
    'REL_THRESHOLDS': [0.25, 0.5],
    'MIN_RESPONSE_THRESHOLD': 0.0001,
    'GT_MARGIN': 0.0,
    'TARGET_POINT_STATS': False,
    'TARGET_POINT_XY_MARGIN': 0.0,
    'TARGET_POINT_Z_MARGIN': 0.0,
}
MEASUREMENTS = {
    'raw_occupancy': 'raw_cells',
    'before_coverage': 'before_cells',
    'after_coverage': 'after_cells',
    'new_response': 'new_cells',
    'lost_response': 'lost_cells',
    'before_mean_abs': 'before_energy_sum',
    'after_mean_abs': 'after_energy_sum',
    'update_mean_abs': 'update_energy_sum',
}


def stats_config(config=None):
    result = dict(DEFAULT_CONFIG)
    result.update(config or {})
    for key in ('ABS_THRESHOLDS', 'REL_THRESHOLDS'):
        values = [float(value) for value in result[key]]
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError('%s must contain finite positive thresholds' % key)
        if len(set(values)) != len(values):
            raise ValueError('Duplicate thresholds in %s' % key)
        result[key] = values
    if not result['ABS_THRESHOLDS'] and not result['REL_THRESHOLDS']:
        raise ValueError('At least one BEV response threshold is required')
    result['TARGET_POINT_STATS'] = bool(result['TARGET_POINT_STATS'])
    for key in ('MIN_RESPONSE_THRESHOLD', 'GT_MARGIN',
                'TARGET_POINT_XY_MARGIN', 'TARGET_POINT_Z_MARGIN'):
        result[key] = float(result[key])
        if not math.isfinite(result[key]) or result[key] < 0:
            raise ValueError('%s must be finite and nonnegative' % key)
    if result['MIN_RESPONSE_THRESHOLD'] == 0:
        raise ValueError('MIN_RESPONSE_THRESHOLD must be positive')
    return result


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _gt_mask(boxes, height, width, roi, margin):
    # Use the same cell-center/rotated-box convention as analyze_radar_cat_gt_noise.
    xs = roi[0] + (np.arange(width) + 0.5) * (roi[3] - roi[0]) / width
    ys = roi[1] + (np.arange(height) + 0.5) * (roi[4] - roi[1]) / height
    grid_x, grid_y = np.meshgrid(xs, ys)
    mask = np.zeros((height, width), dtype=bool)
    count = 0
    for box in boxes:
        if len(box) < 8 or box[-1] <= 0 or min(box[3:6]) <= 0:
            continue
        if not np.isfinite(box).all():
            raise ValueError('Non-finite GT box')
        dx, dy = grid_x - box[0], grid_y - box[1]
        cos_yaw, sin_yaw = np.cos(box[6]), np.sin(box[6])
        local_x = cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        mask |= ((np.abs(local_x) <= box[3] / 2 + margin)
                 & (np.abs(local_y) <= box[4] / 2 + margin))
        count += 1
    return mask, count


def _points_in_gt_boxes(points_xyz, boxes, xy_margin=0.0, z_margin=0.0):
    """Classify physical LiDAR points with full rotated 3D GT boxes."""
    points_xyz = np.asarray(points_xyz)
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError('LiDAR points must have shape [N,3]')
    if not np.isfinite(points_xyz).all():
        raise ValueError('Non-finite LiDAR point')
    inside = np.zeros(points_xyz.shape[0], dtype=bool)
    for box in boxes:
        if len(box) < 8 or box[-1] <= 0 or min(box[3:6]) <= 0:
            continue
        if not np.isfinite(box).all():
            raise ValueError('Non-finite GT box')
        dx = points_xyz[:, 0] - box[0]
        dy = points_xyz[:, 1] - box[1]
        dz = points_xyz[:, 2] - box[2]
        cos_yaw, sin_yaw = np.cos(box[6]), np.sin(box[6])
        local_x = cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        inside |= (
            (np.abs(local_x) <= box[3] / 2 + xy_margin)
            & (np.abs(local_y) <= box[4] / 2 + xy_margin)
            & (np.abs(dz) <= box[5] / 2 + z_margin)
        )
    return inside


def _assert_current_frame_lidar(batch, batch_size):
    """Prevent historical concatenated points from being labeled by current GT."""
    relative_times = batch.get('ldr64_rel_time')
    if relative_times is None:
        return
    if len(relative_times) != batch_size:
        raise ValueError('LiDAR relative-time batch size mismatch')
    for offsets in relative_times:
        if hasattr(offsets, 'detach'):
            offsets = _numpy(offsets)
        offsets = np.asarray(offsets, dtype=np.float64).reshape(-1)
        if offsets.size != 1 or not np.allclose(offsets, 0.0):
            raise ValueError(
                'Target-point statistics require current-frame-only LiDAR input; '
                'historical concatenated points cannot be labeled by current-frame GT.'
            )


def _voxel_point_support(batch, boxes, batch_size, height, width,
                         xy_margin=0.0, z_margin=0.0):
    """Return per-cell counts of voxelized target and non-target input points."""
    required = ('lidar_voxels', 'lidar_voxel_coords', 'lidar_voxel_num_points')
    missing = [key for key in required if key not in batch]
    if missing:
        raise KeyError('Missing target-point statistics inputs: %s' % ', '.join(missing))
    _assert_current_frame_lidar(batch, batch_size)

    voxels = _numpy(batch['lidar_voxels'])
    coords = _numpy(batch['lidar_voxel_coords']).astype(np.int64)
    counts = _numpy(batch['lidar_voxel_num_points']).astype(np.int64)
    if voxels.ndim != 3 or voxels.shape[2] < 3:
        raise ValueError('LiDAR voxels must have shape [V,P,C>=3]')
    if coords.shape != (voxels.shape[0], 4) or counts.shape != (voxels.shape[0],):
        raise ValueError('LiDAR voxel tensors have inconsistent shapes')
    if np.any(counts < 0) or np.any(counts > voxels.shape[1]):
        raise ValueError('Invalid LiDAR voxel point count')
    if np.any(coords[:, 0] < 0) or np.any(coords[:, 0] >= batch_size):
        raise ValueError('Invalid LiDAR voxel batch index')
    if np.any(coords[:, 2] < 0) or np.any(coords[:, 2] >= height) \
            or np.any(coords[:, 3] < 0) or np.any(coords[:, 3] >= width):
        raise ValueError('LiDAR voxel coordinate is outside the BEV grid')

    target_counts = np.zeros((batch_size, height, width), dtype=np.int32)
    nontarget_counts = np.zeros_like(target_counts)
    for batch_idx in range(batch_size):
        selected = np.flatnonzero((coords[:, 0] == batch_idx) & (counts > 0))
        if selected.size == 0:
            continue
        selected_counts = counts[selected]
        valid_slots = np.arange(voxels.shape[1])[None, :] < selected_counts[:, None]
        points_xyz = voxels[selected, :, :3][valid_slots]
        voxel_rows = np.repeat(np.arange(selected.size), selected_counts)
        point_y = coords[selected, 2][voxel_rows]
        point_x = coords[selected, 3][voxel_rows]
        is_target = _points_in_gt_boxes(
            points_xyz, boxes[batch_idx], xy_margin=xy_margin, z_margin=z_margin)
        np.add.at(target_counts[batch_idx],
                  (point_y[is_target], point_x[is_target]), 1)
        np.add.at(nontarget_counts[batch_idx],
                  (point_y[~is_target], point_x[~is_target]), 1)
    return target_counts, nontarget_counts


def collect_lidar_bev_stats(before, after, history_valid, batch, roi, config=None):
    """Return per-frame rows; no batch averages or trainable operations are used."""
    config = stats_config(config)
    if before.ndim != 4 or after.shape != before.shape:
        raise ValueError('Before/after LiDAR features must share [B,C,H,W] shape')
    batch_size, _, height, width = before.shape
    if len(batch['meta']) != batch_size or history_valid.shape[0] != batch_size:
        raise ValueError('Metadata/history batch size does not match BEV features')
    before_fp32, after_fp32 = before.detach().float(), after.detach().float()
    before_energy = _numpy(before_fp32.abs().mean(dim=1))
    after_energy = _numpy(after_fp32.abs().mean(dim=1))
    update_energy = _numpy((after_fp32 - before_fp32).abs().mean(dim=1))
    if not all(np.isfinite(x).all() for x in (before_energy, after_energy, update_energy)):
        raise ValueError('Non-finite LiDAR BEV feature response')
    coords = _numpy(batch['lidar_voxel_coords']).astype(np.int64)
    num_points = _numpy(batch['lidar_voxel_num_points'])
    boxes = _numpy(batch['gt_boxes'])
    valid_history = _numpy(history_valid).astype(bool)
    raw_occ = np.zeros((batch_size, height, width), dtype=bool)
    valid = ((num_points > 0) & (coords[:, 0] >= 0) & (coords[:, 0] < batch_size)
             & (coords[:, 2] >= 0) & (coords[:, 2] < height)
             & (coords[:, 3] >= 0) & (coords[:, 3] < width))
    coords = coords[valid]
    raw_occ[coords[:, 0], coords[:, 2], coords[:, 3]] = True

    target_point_counts = nontarget_point_counts = None
    if config['TARGET_POINT_STATS']:
        target_point_counts, nontarget_point_counts = _voxel_point_support(
            batch, boxes, batch_size, height, width,
            xy_margin=config['TARGET_POINT_XY_MARGIN'],
            z_margin=config['TARGET_POINT_Z_MARGIN'],
        )
        point_occ = (target_point_counts + nontarget_point_counts) > 0
        if not np.array_equal(point_occ, raw_occ):
            mismatch = int(np.logical_xor(point_occ, raw_occ).sum())
            raise ValueError('Point-support/voxel occupancy mismatch in %d cells' % mismatch)

    rows = []
    for b, meta in enumerate(batch['meta']):
        gt, gt_count = _gt_mask(boxes[b], height, width, roi, config['GT_MARGIN'])
        regions = {
            'bev': np.ones((height, width), dtype=bool),
            'gt': gt,
            'background': ~gt,
            'raw_empty': ~raw_occ[b],
            'gt_raw_empty': gt & ~raw_occ[b],
        }
        point_fields = {}
        if config['TARGET_POINT_STATS']:
            target_occ = target_point_counts[b] > 0
            nontarget_occ = nontarget_point_counts[b] > 0
            regions.update({
                # A mixed cell counts as target-supported because it contains at
                # least one point inside a full 3D GT box.
                'gt_target_supported': gt & target_occ,
                'gt_nontarget_only': gt & ~target_occ & nontarget_occ,
                'gt_no_current_point': gt & ~target_occ & ~nontarget_occ,
            })
            point_fields = {
                'gt_current_target_point_count': int(target_point_counts[b][gt].sum()),
                'gt_current_nontarget_point_count': int(nontarget_point_counts[b][gt].sum()),
                'gt_mixed_point_cell_count': int((gt & target_occ & nontarget_occ).sum()),
                'target_point_boundary_cell_count': int((target_occ & ~gt).sum()),
            }
        weather = str(meta.get('desc', {}).get('climate', 'unknown')).strip().lower()
        if weather not in WEATHERS:
            weather = 'unknown'
        common = {
            'seq': str(meta['seq']),
            'frame_idx': int(meta['frame_idx']),
            'label_file': meta['label_file'],
            'weather': weather,
            'sequence_group_idx': int(meta['sequence_group_idx']),
            'start_of_sequence': bool(meta['start_of_sequence']),
            'history_count': int(valid_history[b].sum()),
            'history_capacity': int(valid_history.shape[1]),
            'grid_height': height,
            'grid_width': width,
            'gt_box_count': gt_count,
        }
        common.update(point_fields)
        before_mean = float(before_energy[b].mean(dtype=np.float64))
        thresholds = [('abs_%g' % t, t) for t in config['ABS_THRESHOLDS']]
        thresholds += [
            ('rel_before_%g' % t, max(t * before_mean, config['MIN_RESPONSE_THRESHOLD']))
            for t in config['REL_THRESHOLDS']
        ]
        for threshold_id, threshold in thresholds:
            row = dict(common, threshold_id=threshold_id, threshold_value=threshold)
            active_before = before_energy[b] > threshold
            active_after = after_energy[b] > threshold
            masks = {
                'raw_cells': raw_occ[b],
                'before_cells': active_before,
                'after_cells': active_after,
                'new_cells': ~active_before & active_after,
                'lost_cells': active_before & ~active_after,
            }
            for region, region_mask in regions.items():
                cells = int(region_mask.sum())
                row[region + '_cell_count'] = cells
                for name, mask in masks.items():
                    row[region + '_' + name] = int((mask & region_mask).sum())
                for name, energy in (
                    ('before', before_energy[b]), ('after', after_energy[b]),
                    ('update', update_energy[b]),
                ):
                    row[region + '_' + name + '_energy_sum'] = float(
                        energy[region_mask].sum(dtype=np.float64))
                for name, count_key in MEASUREMENTS.items():
                    row[region + '_' + name] = (
                        row[region + '_' + count_key] / cells if cells else None)
                row[region + '_delta_pp'] = (
                    100 * (row[region + '_after_coverage'] - row[region + '_before_coverage'])
                    if cells else None)
            rows.append(row)
    return rows


def summarize_lidar_bev_stats(rows):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        identity = (row['seq'], row['frame_idx'], row['label_file'], row['threshold_id'])
        if identity in seen:
            raise ValueError('Duplicate current-frame statistics: %r' % (identity,))
        seen.add(identity)
        weather_tags = ['all', row['weather']]
        if row['weather'] in WEATHERS and row['weather'] != 'normal':
            weather_tags.append('unnormal')
        subsets = ['all_frames']
        if row['history_count'] > 0:
            subsets.append('with_history')
            if row['history_count'] == row['history_capacity']:
                subsets.append('full_history')
        for weather in weather_tags:
            for subset in subsets:
                groups[(weather, subset, row['threshold_id'])].append(row)

    summaries = []
    weather_order = ('all',) + WEATHERS + ('unnormal',)
    if any(row['weather'] == 'unknown' for row in rows):
        weather_order += ('unknown',)
    available_regions = tuple(
        region for region in REGIONS
        if any(region + '_cell_count' in row for row in rows)
    )
    for weather in weather_order:
        for subset in HISTORY_SUBSETS:
            for threshold_id in sorted({row['threshold_id'] for row in rows}):
                items = groups[(weather, subset, threshold_id)]
                for region in available_regions:
                    eligible = [row for row in items if row[region + '_cell_count'] > 0]
                    total_cells = sum(row[region + '_cell_count'] for row in eligible)
                    summary = {
                        'weather': weather, 'history_subset': subset,
                        'threshold_id': threshold_id, 'region': region,
                        'sample_count': len(items), 'valid_region_frames': len(eligible),
                        'no_history_frames': sum(row['history_count'] == 0 for row in items),
                        'mean_history_count': (sum(row['history_count'] for row in items) / len(items)
                                               if items else None),
                        'mean_threshold': (sum(row['threshold_value'] for row in items) / len(items)
                                           if items else None),
                    }
                    for name in tuple(MEASUREMENTS) + ('delta_pp',):
                        summary['mean_' + name] = (
                            sum(row[region + '_' + name] for row in eligible) / len(eligible)
                            if eligible else None)
                    summary['pooled_before_coverage'] = (
                        sum(row[region + '_before_cells'] for row in eligible) / total_cells
                        if total_cells else None)
                    summary['pooled_after_coverage'] = (
                        sum(row[region + '_after_cells'] for row in eligible) / total_cells
                        if total_cells else None)
                    summaries.append(summary)
    return summaries


def _write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_excel(path, summaries, metadata):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        return False
    book = Workbook()
    book.remove(book.active)
    for subset in HISTORY_SUBSETS:
        sheet = book.create_sheet(subset)
        rows = [row for row in summaries if row['history_subset'] == subset]
        if rows:
            sheet.append(list(rows[0]))
            for row in rows:
                sheet.append(list(row.values()))
            for index, name in enumerate(rows[0], 1):
                sheet.column_dimensions[get_column_letter(index)].width = min(32, max(17, len(name) + 2))
                for cell in list(sheet.columns)[index - 1][1:]:
                    if any(term in name for term in ('coverage', 'occupancy', 'response')):
                        cell.number_format = '0.00%'
                    elif name.startswith('mean_'):
                        cell.number_format = '0.0000'
            sheet.auto_filter.ref = sheet.dimensions
        sheet.freeze_panes = 'E2'
    sheet = book.create_sheet('definitions')
    sheet.append(['item', 'definition'])
    for key, value in metadata.items():
        sheet.append([key, json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value])
    sheet.column_dimensions['A'].width = 30
    sheet.column_dimensions['B'].width = 110
    for row in sheet.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical='top')
    for sheet in book.worksheets:
        sheet.sheet_view.showGridLines = False
        for cell in sheet[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='245066')
            cell.alignment = Alignment(wrap_text=True, vertical='center')
        sheet.row_dimensions[1].height = 36
    book.save(path)
    return True


def write_lidar_bev_report(output_dir, rows, metadata):
    if not rows:
        raise ValueError('No LiDAR BEV statistics collected; no report was produced')
    summaries = summarize_lidar_bev_stats(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = dict(metadata)
    metadata.update({
        'stage': 'LiDAR branch immediately before/after temporal_conv_fusion, before backbone_2d',
        'compensation_inputs': 'Current LiDAR BEV, valid historical LiDAR BEV, radar BEV',
        'energy': 'Mean absolute feature value across channels, computed in float32',
        'threshold_rule': 'abs: fixed; rel_before: factor * pre-fusion frame mean, floored by MIN_RESPONSE_THRESHOLD. The same threshold is applied before and after.',
        'raw_occupancy': 'Fraction of cells with input LiDAR voxels containing points. This is not feature coverage and is unchanged by feature compensation.',
        'regions': 'bev: whole ROI; gt: union of rotated GT boxes at grid centers; background: complement of gt; raw_empty: no input LiDAR points; gt_raw_empty: intersection of gt and raw_empty.',
        'target_point_definition': 'When TARGET_POINT_STATS is enabled, a target point is a current-frame voxelized LiDAR input point whose XYZ lies inside a valid current-frame rotated 3D GT box.',
        'target_point_regions': 'Within the 2D GT footprint: gt_target_supported has >=1 3D target point; gt_nontarget_only has input points but no target point; gt_no_current_point has no current-frame input point. These three regions partition gt.',
        'target_response_interpretation': 'The physical target-point mask is fixed before/after compensation. What changes is the intersection between that mask and thresholded BEV feature response.',
        'averaging': 'mean_*: arithmetic mean over frames with a nonempty region; pooled_*: sum of active cells / sum of region cells. Missing regions are blank, not zero.',
        'units': 'Coverage/occupancy/new/lost_response are fractions [0,1]; delta_pp is percentage points. Excel displays fractions as percentages.',
        'history_subsets': 'all_frames includes sequence starts; with_history requires >=1 valid history frame; full_history requires every history slot valid.',
        'frame_count': len({(r['seq'], r['frame_idx'], r['label_file']) for r in rows}),
        'frame_csv_rows': len(rows),
        'interpretation': 'Increased feature coverage alone does not prove detection improvement or recovered physical points. Inspect GT/background separately.',
    })
    _write_csv(output_dir / 'frame_stats.csv', rows)
    _write_csv(output_dir / 'summary_by_weather.csv', summaries)
    excel_saved = _write_excel(output_dir / 'lidar_bev_before_after.xlsx', summaries, metadata)
    metadata['excel_saved'] = excel_saved
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False))
    (output_dir / 'summary_by_weather.json').write_text(json.dumps(summaries, indent=2, ensure_ascii=False, allow_nan=False))
    return {'output_dir': str(output_dir), 'frame_count': metadata['frame_count'], 'excel_saved': excel_saved}
