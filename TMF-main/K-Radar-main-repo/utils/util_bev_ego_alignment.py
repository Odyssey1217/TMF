
import math

import torch
from torch import nn
from torch.nn import functional as F


class LidarBEVEgoAlignment(nn.Module):

    def __init__(self, point_cloud_range, reference_z=0.0, pose_frame='lidar',
                 use_lidar_calibration=True, pose_to_bev_matrix=None):
        super().__init__()
        extent = torch.as_tensor(point_cloud_range, dtype=torch.float64)
        if extent.shape != (6,) or not torch.isfinite(extent).all():
            raise ValueError('point_cloud_range must contain six finite values')
        if not torch.all(extent[3:] > extent[:3]):
            raise ValueError('point_cloud_range maxima must exceed minima')
        if not math.isfinite(reference_z):
            raise ValueError('reference_z must be finite')
        if pose_frame not in ('lidar', 'bev'):
            raise ValueError("pose_frame must be 'lidar' or 'bev'")
        self.register_buffer('point_cloud_range', extent, persistent=False)
        self.reference_z = float(reference_z)
        self.pose_frame = pose_frame
        self.use_lidar_calibration = bool(use_lidar_calibration)
        override = None
        if pose_to_bev_matrix is not None:
            override = torch.as_tensor(pose_to_bev_matrix, dtype=torch.float64)
            self._check_transforms(override[None], 'POSE_TO_BEV_MATRIX')
            if abs(float(torch.det(override))) < 1e-12:
                raise ValueError('POSE_TO_BEV_MATRIX must be invertible')
        self.register_buffer('pose_to_bev_override', override, persistent=False)

    @staticmethod
    def _check_transforms(matrices, name):
        if matrices.shape[-2:] != (4, 4) or not torch.isfinite(matrices).all():
            raise ValueError('{} must contain finite 4x4 transforms'.format(name))
        bottom = matrices.new_tensor([0., 0., 0., 1.]).expand_as(matrices[..., 3, :])
        if not torch.allclose(matrices[..., 3, :], bottom, atol=1e-5, rtol=0):
            raise ValueError('{} must use homogeneous last row [0,0,0,1]'.format(name))

    def _pose_to_bev(self, img_metas, device, dtype):
        batch = len(img_metas)
        if self.pose_to_bev_override is not None:
            return self.pose_to_bev_override.to(device=device, dtype=dtype)[None].expand(batch, -1, -1)
        transform = torch.eye(4, device=device, dtype=dtype).repeat(batch, 1, 1)
        if self.pose_frame == 'lidar' and self.use_lidar_calibration:
            for index, meta in enumerate(img_metas):
                if meta.get('calib') is None:
                    raise ValueError('LiDAR BEV alignment requires meta[calib] when LiDAR calibration is enabled')
                offset = torch.as_tensor(meta['calib'], device=device, dtype=dtype)
                if offset.shape != (3,) or not torch.isfinite(offset).all():
                    raise ValueError('meta[calib] must contain three finite LiDAR-to-BEV offsets')
                transform[index, :3, 3] = offset
        return transform

    def forward(self, hist_bev, history_valid, current_pose, history_poses, img_metas):
        """Return aligned history and boolean [B,T,1,H,W] source-ROI mask.

        Invalid slots return zeros and are never inverted or sampled. Cached
        features and poses are left untouched. Geometry and interpolation use
        at least float32, including under CUDA autocast.
        """
        if hist_bev.ndim != 5 or not hist_bev.is_floating_point():
            raise ValueError('hist_bev must be floating [B,T,C,H,W]')
        batch, steps, channels, height, width = hist_bev.shape
        if height < 1 or width < 1:
            raise ValueError('BEV spatial dimensions must be positive')
        if tuple(history_valid.shape) != (batch, steps):
            raise ValueError('history_valid must have shape [B,T]')
        if tuple(current_pose.shape) != (batch, 4, 4):
            raise ValueError('current_pose must have shape [B,4,4]')
        if tuple(history_poses.shape) != (batch, steps, 4, 4):
            raise ValueError('history_poses must have shape [B,T,4,4]')
        if len(img_metas) != batch or any('pose' not in meta for meta in img_metas):
            raise ValueError('LiDAR BEV alignment requires an explicit pose for every sample')

        aligned = torch.zeros_like(hist_bev)
        spatial_valid = torch.zeros((batch, steps, 1, height, width),
                                    device=hist_bev.device, dtype=torch.bool)
        active = history_valid.to(device=hist_bev.device, dtype=torch.bool).nonzero(as_tuple=False)
        if active.numel() == 0:
            return aligned, spatial_valid

        geom_dtype = torch.float64 if hist_bev.dtype == torch.float64 else torch.float32
        with torch.cuda.amp.autocast(enabled=False):
            current = current_pose.to(device=hist_bev.device, dtype=geom_dtype)
            history = history_poses.to(device=hist_bev.device, dtype=geom_dtype)
            batch_idx, time_idx = active[:, 0], active[:, 1]
            selected_current = current[batch_idx]
            selected_history = history[batch_idx, time_idx]
            self._check_transforms(selected_current, 'current poses')
            self._check_transforms(selected_history, 'valid historical poses')
            extrinsic = self._pose_to_bev(img_metas, hist_bev.device, geom_dtype)[batch_idx]
            current_to_history = extrinsic @ torch.linalg.solve(
                selected_history, selected_current) @ torch.linalg.inv(extrinsic)

            extent = self.point_cloud_range.to(device=hist_bev.device, dtype=geom_dtype)
            dx = (extent[3] - extent[0]) / width
            dy = (extent[4] - extent[1]) / height
            xs = extent[0] + (torch.arange(width, device=hist_bev.device, dtype=geom_dtype) + .5) * dx
            ys = extent[1] + (torch.arange(height, device=hist_bev.device, dtype=geom_dtype) + .5) * dy
            yy, xx = torch.meshgrid(ys, xs, indexing='ij')
            cells = torch.stack([xx, yy, torch.full_like(xx, self.reference_z),
                                 torch.ones_like(xx)], dim=-1).reshape(-1, 4)
            source = current_to_history @ cells.t()[None]
            source_x, source_y = source[:, 0], source[:, 1]
            grid_x = 2. * (source_x - extent[0]) / (extent[3] - extent[0]) - 1.
            grid_y = 2. * (source_y - extent[1]) / (extent[4] - extent[1]) - 1.
            grid = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, height, width, 2)
            valid = ((source_x >= extent[0]) & (source_x < extent[3]) &
                     (source_y >= extent[1]) & (source_y < extent[4]))
            valid = valid.reshape(-1, 1, height, width)
            sampled = F.grid_sample(
                hist_bev[batch_idx, time_idx].to(dtype=geom_dtype), grid,
                mode='bilinear', padding_mode='zeros', align_corners=False)
            sampled = sampled * valid.to(dtype=geom_dtype)
            aligned[batch_idx, time_idx] = sampled.to(dtype=hist_bev.dtype)
            spatial_valid[batch_idx, time_idx] = valid
        return aligned, spatial_valid
