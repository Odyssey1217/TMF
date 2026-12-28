# Modified from OpenPCDet (https://github.com/open-mmlab/OpenPCDet)
# Based on PVRCNNPlusPlus & Detector3DTemplate
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from ops.iou3d_nms import iou3d_nms_utils
from utils.spconv_utils import find_all_spconv_keys
from utils.util_lidar_bev_stats import collect_lidar_bev_stats
from utils.util_bev_ego_alignment import LidarBEVEgoAlignment
from models import backbone_2d, backbone_3d, head, roi_head
from models.backbone_2d import map_to_bev
from models.backbone_3d import pfe, vfe
from models.model_utils import model_nms_utils
from .utils import common_utils
from models.backbone_2d.fusion1 import (
    TemporalConvFusion, PostMFBEVTemporalFusion,
)
from models.skeletons.fused_bev_history_bank import FusionFusedBEVHistoryBank
tv = None
try:
    import cumm.tensorview as tv
except:
    pass

class VoxelGeneratorWrapper():
    def __init__(self, vsize_xyz, coors_range_xyz, num_point_features, max_num_points_per_voxel, max_num_voxels):
        try:
            from spconv.utils import VoxelGeneratorV2 as VoxelGenerator
            self.spconv_ver = 1
        except:
            try:
                from spconv.utils import VoxelGenerator
                self.spconv_ver = 1
            except:
                from spconv.utils import Point2VoxelCPU3d as VoxelGenerator
                self.spconv_ver = 2

        if self.spconv_ver == 1:
            self._voxel_generator = VoxelGenerator(
                voxel_size=vsize_xyz,
                point_cloud_range=coors_range_xyz,
                max_num_points=max_num_points_per_voxel,
                max_voxels=max_num_voxels
            )
        else:
            self._voxel_generator = VoxelGenerator(
                vsize_xyz=vsize_xyz,
                coors_range_xyz=coors_range_xyz,
                num_point_features=num_point_features,
                max_num_points_per_voxel=max_num_points_per_voxel,
                max_num_voxels=max_num_voxels
            )

    def generate(self, points):
        if self.spconv_ver == 1:
            voxel_output = self._voxel_generator.generate(points)
            if isinstance(voxel_output, dict):
                voxels, coordinates, num_points = \
                    voxel_output['voxels'], voxel_output['coordinates'], voxel_output['num_points_per_voxel']
            else:
                voxels, coordinates, num_points = voxel_output
        else:
            assert tv is not None, f"Unexpected error, library: 'cumm' wasn't imported properly."
            voxel_output = self._voxel_generator.point_to_voxel(tv.from_numpy(points))
            tv_voxels, tv_coordinates, tv_num_points = voxel_output
            # make copy with numpy(), since numpy_view() will disappear as soon as the generator is deleted
            voxels = tv_voxels.numpy()
            coordinates = tv_coordinates.numpy()
            num_points = tv_num_points.numpy()
        return voxels, coordinates, num_points

class PointPillar_RLF(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model_cfg = cfg.MODEL
        self.dataset_cfg = cfg.DATASET

        # class
        self.num_class = 0
        self.class_names = []
        self.k = self.dataset_cfg.nearbyK
        dict_label = self.cfg.DATASET.label.copy()
        list_for_pop = ['calib', 'onlyR', 'Label', 'consider_cls', 'consider_roi', 'remove_0_obj']
        for temp_key in list_for_pop:
            dict_label.pop(temp_key)
        self.dict_cls_name_to_id = dict()
        for k, v in dict_label.items():
            _, logit_idx, _, _ = v
            self.dict_cls_name_to_id[k] = logit_idx
            self.dict_cls_name_to_id['Background'] = 0
            if logit_idx > 0:
                self.num_class += 1
                self.class_names.append(k)
        self.model_cfg.DENSE_HEAD.CLASS_NAMES_EACH_HEAD.append(self.class_names)
        
        # Common params
        num_point_features = [self.dataset_cfg.ldr64.n_used,self.dataset_cfg.rdr_sparse.n_used]
        self.num_point_features = num_point_features
        point_cloud_range = np.array(self.dataset_cfg.roi.xyz)
        voxel_size = self.dataset_cfg.roi.voxel_size
        grid_size = (point_cloud_range[3:6] - point_cloud_range[0:3]) / np.array(voxel_size)
        grid_size = np.round(grid_size).astype(np.int64)
        model_info_dict = dict(
            module_list = [],
            num_rawpoint_features = num_point_features,
            num_point_features = num_point_features,
            grid_size = grid_size,
            point_cloud_range = point_cloud_range,
            voxel_size = voxel_size,
        )
        self.ldr_voxel_generator_train = VoxelGeneratorWrapper(
            vsize_xyz=voxel_size,
            coors_range_xyz=point_cloud_range,
            num_point_features=num_point_features[0],
            max_num_points_per_voxel=self.model_cfg.PRE_PROCESSING.MAX_POINTS_PER_VOXEL,
            max_num_voxels=self.model_cfg.PRE_PROCESSING.MAX_NUMBER_OF_VOXELS['train'],
        )
        self.ldr_voxel_generator_test = VoxelGeneratorWrapper(
            vsize_xyz=voxel_size,
            coors_range_xyz=point_cloud_range,
            num_point_features=num_point_features[0],
            max_num_points_per_voxel=self.model_cfg.PRE_PROCESSING.MAX_POINTS_PER_VOXEL,
            max_num_voxels=self.model_cfg.PRE_PROCESSING.MAX_NUMBER_OF_VOXELS['test'],
        )
        self.rdr_voxel_generator_train = VoxelGeneratorWrapper(
            vsize_xyz=voxel_size,
            coors_range_xyz=point_cloud_range,
            num_point_features=num_point_features[1],
            max_num_points_per_voxel=self.model_cfg.PRE_PROCESSING.MAX_POINTS_PER_VOXEL,
            max_num_voxels=self.model_cfg.PRE_PROCESSING.MAX_NUMBER_OF_VOXELS['train'],
        )
        self.rdr_voxel_generator_test = VoxelGeneratorWrapper(
            vsize_xyz=voxel_size,
            coors_range_xyz=point_cloud_range,
            num_point_features=num_point_features[1],
            max_num_points_per_voxel=self.model_cfg.PRE_PROCESSING.MAX_POINTS_PER_VOXEL,
            max_num_voxels=self.model_cfg.PRE_PROCESSING.MAX_NUMBER_OF_VOXELS['test'],
        )

        self.point_head = None
        # Build modules
        self.vfe = vfe.__all__[self.model_cfg.VFE.NAME](
            model_cfg=self.model_cfg.VFE,
            num_point_features=model_info_dict['num_rawpoint_features'],
            point_cloud_range=model_info_dict['point_cloud_range'],
            voxel_size=model_info_dict['voxel_size'],
            grid_size=model_info_dict['grid_size'],
        )
        model_info_dict['num_point_features'] = self.vfe.get_output_feature_dim()
        self.map_to_bev_module = map_to_bev.__all__[self.model_cfg.MAP_TO_BEV.NAME](
            model_cfg=self.model_cfg.MAP_TO_BEV,
            grid_size=model_info_dict['grid_size']
        )
        
        model_info_dict['num_bev_features'] = np.array(self.map_to_bev_module.num_bev_features).sum()
        self.backbone_2d = backbone_2d.__all__[self.model_cfg.BACKBONE_2D.NAME](
            model_cfg=self.model_cfg.BACKBONE_2D,
            input_channels=model_info_dict.get('num_bev_features', None)
        )
        model_info_dict['num_bev_features'] = self.backbone_2d.num_bev_features
        self.dense_head = head.__all__[self.model_cfg.DENSE_HEAD.NAME](
            model_cfg=self.model_cfg.DENSE_HEAD,
            input_channels=model_info_dict['num_bev_features'] if 'num_bev_features' in model_info_dict else self.model_cfg.DENSE_HEAD.INPUT_FEATURES,
            num_class=self.num_class if not self.model_cfg.DENSE_HEAD.CLASS_AGNOSTIC else 1,
            class_names=self.class_names,
            grid_size=model_info_dict['grid_size'],
            point_cloud_range=model_info_dict['point_cloud_range'],
            predict_boxes_when_training=self.model_cfg.get('ROI_HEAD', False),
            voxel_size=model_info_dict.get('voxel_size', False)
        )
        self.model_info_dict = model_info_dict

        self.is_pre_processing = self.model_cfg.PRE_PROCESSING.get('VER', None)
        self.shuffle_points = self.model_cfg.PRE_PROCESSING.get('SHUFFLE_POINTS', False)
        self.transform_points_to_voxels = self.model_cfg.PRE_PROCESSING.get('TRANSFORM_POINTS_TO_VOXELS', False)
        self.TP = common_utils.AverageMeter()
        self.P = common_utils.AverageMeter()
        self.TP_FN = common_utils.AverageMeter()
        self.TP_FP_FN = common_utils.AverageMeter()
        self.is_logging = cfg.GENERAL.LOGGING.IS_LOGGING

        time_values = tuple(float(-i) for i in range(self.dataset_cfg.seq_num + 1))

        self.temporal_radar_refiner = TemporalRadarGateV2(
           in_channels=5,                 
           hidden_dim=32,
           time_index=-1,
           time_values=time_values,
           current_time_value=0.0,        
        )

        temporal_cfg = self.dataset_cfg.temporal
        if isinstance(temporal_cfg, dict):
            bank_history_len = int(temporal_cfg.get('bank_history_len', cfg.DATASET.seq_num))
        else:
            bank_history_len = int(getattr(temporal_cfg, 'bank_history_len', cfg.DATASET.seq_num))
        self.fused_bev_history_bank = FusionFusedBEVHistoryBank(
            history_cat_num=bank_history_len,
        )

        lidar_alignment_cfg = self.model_cfg.get('LIDAR_BEV_EGO_ALIGNMENT', {})
        self.lidar_bev_ego_alignment = None
        if bool(lidar_alignment_cfg.get('ENABLED', False)):
            self.lidar_bev_ego_alignment = LidarBEVEgoAlignment(
                point_cloud_range=point_cloud_range,
                reference_z=float(lidar_alignment_cfg.get('REFERENCE_Z', 0.0)),
                pose_frame=lidar_alignment_cfg.get('POSE_FRAME', 'lidar'),
                use_lidar_calibration=bool(self.dataset_cfg.ldr64.get('calib', False)),
                pose_to_bev_matrix=lidar_alignment_cfg.get('POSE_TO_BEV_MATRIX', None),
            )

        lidar_bev_channels = int(self.map_to_bev_module.num_bev_features[0])

        self.temporal_conv_fusion = TemporalConvFusion(
            bev_channels=lidar_bev_channels,
            radar_channels=int(self.map_to_bev_module.num_bev_features[1]),
            history_len=bank_history_len,
            hidden_channels=lidar_bev_channels,
            alpha_init=-4.0,
        )

        post_mf_cfg = self.model_cfg.get('POST_MF_TEMPORAL', {})
        post_mf_channels = int(self.backbone_2d.num_bev_features)
        post_mf_prior_hidden_channels = int(post_mf_cfg.get('PRIOR_HIDDEN_CHANNELS', 32))
        post_mf_alpha_init = float(post_mf_cfg.get('ALPHA_INIT', -4.0))
        post_mf_object_bias_init = float(post_mf_cfg.get('OBJECT_BIAS_INIT', 0.0))
        post_mf_compensation_bias_init = float(post_mf_cfg.get('COMPENSATION_BIAS_INIT', 0.0))
        roi_cfg = self.dataset_cfg.roi
        post_mf_point_cloud_range = roi_cfg['xyz'] if isinstance(roi_cfg, dict) else roi_cfg.xyz
        post_mf_alignment_cfg = post_mf_cfg.get('EGO_ALIGNMENT', {})
        self.post_mf_bev_ego_alignment = None
        if bool(post_mf_alignment_cfg.get('ENABLED', False)):
            self.post_mf_bev_ego_alignment = LidarBEVEgoAlignment(
                point_cloud_range=post_mf_point_cloud_range,
                reference_z=float(post_mf_alignment_cfg.get('REFERENCE_Z', 0.0)),
                pose_frame=post_mf_alignment_cfg.get('POSE_FRAME', 'lidar'),
                use_lidar_calibration=bool(self.dataset_cfg.ldr64.get('calib', False)),
                pose_to_bev_matrix=post_mf_alignment_cfg.get('POSE_TO_BEV_MATRIX', None),
            )
        self.post_mf_object_loss_weight = float(post_mf_cfg.get('OBJECT_LOSS_WEIGHT', 0.05))
        self.post_mf_object_fg_weight_max = float(post_mf_cfg.get('OBJECT_FG_WEIGHT_MAX', 20.0))
        self.post_mf_object_contrast_loss_weight = float(post_mf_cfg.get('OBJECT_CONTRAST_LOSS_WEIGHT', 0.02))
        self.post_mf_object_contrast_margin = float(post_mf_cfg.get('OBJECT_CONTRAST_MARGIN', 0.05))
        self.post_mf_bev_history_bank = FusionFusedBEVHistoryBank(
            history_cat_num=bank_history_len,
        )
        self.post_mf_temporal_fusion = PostMFBEVTemporalFusion(
            channels=post_mf_channels,
            history_len=bank_history_len,
            prior_hidden_channels=post_mf_prior_hidden_channels,
            alpha_init=post_mf_alpha_init,
            object_bias_init=post_mf_object_bias_init,
            compensation_bias_init=post_mf_compensation_bias_init,
            point_cloud_range=post_mf_point_cloud_range,
        )

    def reset_history(self):
        if hasattr(self, 'fused_bev_history_bank'):
            self.fused_bev_history_bank.reset_history()
        if hasattr(self, 'post_mf_bev_history_bank'):
            self.post_mf_bev_history_bank.reset_history()

    def build_history_bev_tensor(self, curr_bev, history_pack):
        B, C, H, W = curr_bev.shape
        device, dtype = curr_bev.device, curr_bev.dtype

        his_occ_feat = history_pack["his_occ_feat"].to(device=device, dtype=dtype)
        his_occ_mask = history_pack["his_occ_mask"].to(device=device).bool()
        history_valid = history_pack["history_valid"].to(device=device).bool()

        T = history_valid.shape[1]
        hist_occ = his_occ_feat.view(-1, T, C)

        hist_bev_hw_tc = curr_bev.new_zeros(B, H, W, T, C)
        hist_bev_hw_tc[his_occ_mask] = hist_occ
        hist_bev = hist_bev_hw_tc.permute(0, 3, 4, 1, 2).contiguous()
        return hist_bev, history_valid

    def get_bev_range(self, bev_like):
        roi = self.dataset_cfg.roi
        xyz = roi['xyz'] if isinstance(roi, dict) else roi.xyz
        x_min, y_min = float(xyz[0]), float(xyz[1])
        x_max, y_max = float(xyz[3]), float(xyz[4])
        _, _, H, W = bev_like.shape
        return x_min, y_min, x_max, y_max, H, W

    @torch.no_grad()
    def build_gt_bev_foreground_mask(self, gt_boxes, bev_like):
        B, _, H, W = bev_like.shape
        device = bev_like.device
        dtype = bev_like.dtype
        fg_mask = torch.zeros(B, 1, H, W, device=device, dtype=dtype)

        if gt_boxes is None:
            return fg_mask

        x_min, y_min, x_max, y_max, H, W = self.get_bev_range(bev_like)
        cell_x = (x_max - x_min) / float(W)
        cell_y = (y_max - y_min) / float(H)

        gt_boxes = gt_boxes.to(device=device, dtype=dtype)
        for b in range(min(B, gt_boxes.shape[0])):
            for box in gt_boxes[b]:
                if box.numel() < 8 or box[-1] <= 0:
                    continue
                x = float(box[0].item())
                y = float(box[1].item())
                dx = max(float(box[3].abs().item()), cell_x)
                dy = max(float(box[4].abs().item()), cell_y)
                if x < x_min or x >= x_max or y < y_min or y >= y_max:
                    continue

                cx = int((x - x_min) / cell_x)
                cy = int((y - y_min) / cell_y)
                rx = max(1, int(np.ceil(0.5 * dx / cell_x)))
                ry = max(1, int(np.ceil(0.5 * dy / cell_y)))
                x0 = max(0, cx - rx)
                x1 = min(W, cx + rx + 1)
                y0 = max(0, cy - ry)
                y1 = min(H, cy + ry + 1)
                fg_mask[b, 0, y0:y1, x0:x1] = 1.0

        return fg_mask

    def build_post_mf_object_gate_loss(self, temporal_aux, gt_boxes, bev_like):
        loss_dict = {}
        object_gate = temporal_aux.get('object_gate', None)
        if object_gate is None:
            return loss_dict

        has_history = temporal_aux['has_history'].to(dtype=bev_like.dtype)
        B, _, H, W = object_gate.shape
        valid_mask = has_history.expand(B, 1, H, W)
        if valid_mask.sum() <= 0:
            zero = object_gate.sum() * 0.0
            loss_dict['loss_post_mf_object_gate'] = zero
            return loss_dict

        fg_mask = self.build_gt_bev_foreground_mask(gt_boxes, bev_like).to(dtype=object_gate.dtype)
        target = fg_mask
        bg_mask = 1.0 - fg_mask
        fg_count = (fg_mask * valid_mask).sum()
        bg_count = (bg_mask * valid_mask).sum()
        if fg_count <= 0 or bg_count <= 0:
            zero = object_gate.sum() * 0.0
            loss_dict['loss_post_mf_object_gate'] = zero
            return loss_dict

        fg_weight = (bg_count / fg_count.clamp_min(1.0)).clamp(max=self.post_mf_object_fg_weight_max)
        weight = valid_mask * torch.where(fg_mask > 0, fg_weight, torch.ones_like(fg_mask))
        pred = object_gate.clamp(min=1e-4, max=1.0 - 1e-4)
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        loss_obj = (bce * weight).sum() / weight.sum().clamp_min(1.0)

        def masked_mean(value, mask):
            return (value * mask).sum() / mask.sum().clamp_min(1.0)

        gate_fg = masked_mean(object_gate, fg_mask * valid_mask)
        gate_bg = masked_mean(object_gate, bg_mask * valid_mask)
        contrast = F.relu(self.post_mf_object_contrast_margin - (gate_fg - gate_bg))

        loss_dict['loss_post_mf_object_gate'] = self.post_mf_object_loss_weight * loss_obj
        loss_dict['loss_post_mf_object_gate_contrast'] = self.post_mf_object_contrast_loss_weight * contrast
        return loss_dict

    @property
    def mode(self):
        return 'TRAIN' if self.training else 'TEST'
    
    def pre_processor(self, batch_dict):
        if self.is_pre_processing is None:
            return batch_dict
        elif self.is_pre_processing == 'v1_0':
            # Shuffle (DataProcessor.shuffle_points)
            batched_rdr= batch_dict['rdr_sparse'].detach()
            batched_indices_rdr= batch_dict['batch_indices_rdr_sparse'].detach()
            list_points = []
            list_voxels = []
            list_voxel_coords = []
            list_voxel_num_points = []
            for batch_idx in range(batch_dict['batch_size']):  # 一个个样本进行体素化
                temp_points = batched_rdr[torch.where(batched_indices_rdr == batch_idx)[0],:self.num_point_features[1]]
                
                if (self.shuffle_points) and (self.training):
                    shuffle_idx = np.random.permutation(temp_points.shape[0])
                    temp_points = temp_points[shuffle_idx,:]
                list_points.append(temp_points)
                
                if self.transform_points_to_voxels:
                    if self.training:
                        voxels, coordinates, num_points = self.rdr_voxel_generator_train.generate(temp_points.cpu().numpy())
                    else:
                        voxels, coordinates, num_points = self.rdr_voxel_generator_test.generate(temp_points.cpu().numpy())
                    voxel_batch_idx = np.full((coordinates.shape[0], 1), batch_idx, dtype=np.int64)
                    coordinates = np.concatenate((voxel_batch_idx, coordinates), axis=-1) # bzyx

                    list_voxels.append(voxels)
                    list_voxel_coords.append(coordinates)
                    list_voxel_num_points.append(num_points)
            
            batched_points = torch.cat(list_points, dim=0)
            batch_dict['radar_points'] = torch.cat((batched_indices_rdr.reshape(-1,1), batched_points), dim=1).cuda() # b, x, y, z, intensity
            batch_dict['radar_voxels'] = torch.from_numpy(np.concatenate(list_voxels, axis=0)).cuda()
            batch_dict['radar_voxel_coords'] = torch.from_numpy(np.concatenate(list_voxel_coords, axis=0)).cuda()
            batch_dict['radar_voxel_num_points'] = torch.from_numpy(np.concatenate(list_voxel_num_points, axis=0)).cuda()
            batch_dict['gt_boxes'] = batch_dict['gt_boxes'].cuda()
            batch_dict['points'] = batch_dict['radar_points']

            batched_ldr64 = batch_dict['ldr64']
            batched_indices_ldr64 = batch_dict['batch_indices_ldr64']
            list_points = []
            list_voxels = []
            list_voxel_coords = []
            list_voxel_num_points = []
            for batch_idx in range(batch_dict['batch_size']):
                temp_points = batched_ldr64[torch.where(batched_indices_ldr64 == batch_idx)[0],:self.num_point_features[0]]
                # lidar_keep_idx = [0, 1, 2, 3, 9]
                # temp_points = batched_ldr64[torch.where(batched_indices_ldr64 == batch_idx)[0]][:, lidar_keep_idx]
                if (self.shuffle_points) and (self.training):
                    shuffle_idx = np.random.permutation(temp_points.shape[0])
                    temp_points = temp_points[shuffle_idx,:]
                list_points.append(temp_points)
                
                if self.transform_points_to_voxels:
                    if self.training:
                        voxels, coordinates, num_points = self.ldr_voxel_generator_train.generate(temp_points.cpu().numpy())
                    else:
                        voxels, coordinates, num_points = self.ldr_voxel_generator_test.generate(temp_points.cpu().numpy())
                    voxel_batch_idx = np.full((coordinates.shape[0], 1), batch_idx, dtype=np.int64)
                    coordinates = np.concatenate((voxel_batch_idx, coordinates), axis=-1) # bzyx

                    list_voxels.append(voxels)
                    list_voxel_coords.append(coordinates)
                    list_voxel_num_points.append(num_points)
            
            batched_points = torch.cat(list_points, dim=0)
            batch_dict['lidar_points'] = torch.cat((batched_indices_ldr64.reshape(-1,1), batched_points), dim=1).cuda() # b, x, y, z, intensity
            batch_dict['lidar_voxels'] = torch.from_numpy(np.concatenate(list_voxels, axis=0)).cuda()
            batch_dict['lidar_voxel_coords'] = torch.from_numpy(np.concatenate(list_voxel_coords, axis=0)).cuda()
            batch_dict['lidar_voxel_num_points'] = torch.from_numpy(np.concatenate(list_voxel_num_points, axis=0)).cuda()
            return batch_dict
        
    def forward(self, batch_dict):
        batch_dict = self.pre_processor(batch_dict)
        radar_gate = self.temporal_radar_refiner(
            batch_dict['radar_voxels'], batch_dict['radar_voxel_num_points'], batch_dict['radar_voxel_coords']
        )   # [V,T,4]

        radar_gate = radar_gate.view(-1)
        num_voxels = radar_gate.numel()
        num_keep = max(1, int(num_voxels * self.k))
        topk_idx = torch.topk(radar_gate, k=num_keep, largest=True).indices
        keep_mask = torch.zeros_like(radar_gate, dtype=torch.bool)
        keep_mask[topk_idx] = True
        batch_dict['radar_voxels'] = batch_dict['radar_voxels'][keep_mask]
        batch_dict['radar_voxel_coords'] = batch_dict['radar_voxel_coords'][keep_mask]
        batch_dict['radar_voxel_num_points'] = batch_dict['radar_voxel_num_points'][keep_mask]
        batch_dict['radar_gate'] = radar_gate[keep_mask].unsqueeze(-1)

        batch_dict = self.vfe(batch_dict)
        batch_dict = self.map_to_bev_module(batch_dict)
        lidar_bev = batch_dict['lidar_spatial_features']
        radar_bev = batch_dict['radar_spatial_features']

        history_pack = self.fused_bev_history_bank(
            curr_bev=lidar_bev,
            img_metas=batch_dict['meta'],
            occ_mask=None,
        )

        hist_bev, history_valid = self.build_history_bev_tensor(lidar_bev, history_pack)
        history_spatial_valid = None
        if self.lidar_bev_ego_alignment is not None:
            hist_bev, history_spatial_valid = self.lidar_bev_ego_alignment(
                hist_bev=hist_bev,
                history_valid=history_valid,
                current_pose=history_pack['curr_lidar_pose'],
                history_poses=history_pack['history_poses'],
                img_metas=batch_dict['meta'],
            )
            history_valid = history_valid & history_spatial_valid.flatten(2).any(dim=2)
            batch_dict['lidar_history_spatial_valid'] = history_spatial_valid
        temporal_lidar_bev = self.temporal_conv_fusion(
            curr_bev=lidar_bev,
            hist_bev=hist_bev,
            history_valid=history_valid,
            radar_bev=radar_bev,
            history_spatial_valid=history_spatial_valid,
        )

        batch_dict['lidar_spatial_features'] = temporal_lidar_bev
        batch_dict['radar_spatial_features'] = radar_bev

        batch_dict = self.backbone_2d(batch_dict)

        post_mf_bev = batch_dict['spatial_features_2d']
        post_mf_history_pack = self.post_mf_bev_history_bank(
            curr_bev=post_mf_bev,
            img_metas=batch_dict['meta'],
            occ_mask=None,
        )
        post_mf_hist_bev, post_mf_history_valid = self.build_history_bev_tensor(
            post_mf_bev, post_mf_history_pack
        )
        post_mf_history_spatial_valid = None
        if self.post_mf_bev_ego_alignment is not None:
            post_mf_hist_bev, post_mf_history_spatial_valid = self.post_mf_bev_ego_alignment(
                hist_bev=post_mf_hist_bev,
                history_valid=post_mf_history_valid,
                current_pose=post_mf_history_pack['curr_lidar_pose'],
                history_poses=post_mf_history_pack['history_poses'],
                img_metas=batch_dict['meta'],
            )
            post_mf_history_valid = (
                post_mf_history_valid & post_mf_history_spatial_valid.flatten(2).any(dim=2))
            batch_dict['post_mf_history_spatial_valid'] = post_mf_history_spatial_valid
        post_mf_result = self.post_mf_temporal_fusion(
            curr_bev=post_mf_bev,
            hist_bev=post_mf_hist_bev,
            history_valid=post_mf_history_valid,
            return_aux=self.training,
            history_spatial_valid=post_mf_history_spatial_valid,
        )
        if self.training:
            post_mf_bev, post_mf_temporal_aux = post_mf_result
            batch_dict['temporal_loss_dict'] = self.build_post_mf_object_gate_loss(
                temporal_aux=post_mf_temporal_aux,
                gt_boxes=batch_dict.get('gt_boxes', None),
                bev_like=post_mf_bev,
            )
        else:
            post_mf_bev = post_mf_result
            batch_dict['temporal_loss_dict'] = {}
        batch_dict['spatial_features_2d'] = post_mf_bev

        batch_dict = self.dense_head(batch_dict)
        if self.training:
            return batch_dict
        else:

            batch_dict = self.post_processing(batch_dict)
            return batch_dict

    def loss(self, dict_item):
        loss_rpn, tb_dict = self.dense_head.get_loss()

        temporal_aux_loss = 0
        if "temporal_loss_dict" in dict_item:
            for loss_name, loss_value in dict_item["temporal_loss_dict"].items():
                if loss_name.startswith('loss_') and torch.is_tensor(loss_value):
                    temporal_aux_loss = temporal_aux_loss + loss_value
                    if self.is_logging:
                        tb_dict[loss_name] = loss_value.detach().item()

        if "loss_offset" in dict_item:
            loss_offset = dict_item["loss_offset"]
            tb_dict["loss_offset"] = loss_offset.item()
            loss = loss_rpn + loss_offset + temporal_aux_loss
        else:
            loss = loss_rpn + temporal_aux_loss

        if self.is_logging:
            dict_item['logging'] = dict()
            dict_item['logging'].update(tb_dict)

        return loss

    def post_processing(self, batch_dict):

        post_process_cfg = self.model_cfg.POST_PROCESSING
        batch_size = batch_dict['batch_size']
        recall_dict = {}
        pred_dicts = []
        for index in range(batch_size):
            if batch_dict.get('batch_index', None) is not None:
                assert batch_dict['batch_box_preds'].shape.__len__() == 2
                batch_mask = (batch_dict['batch_index'] == index)
            else:
                assert batch_dict['batch_box_preds'].shape.__len__() == 3
                batch_mask = index

            box_preds = batch_dict['batch_box_preds'][batch_mask]
            src_box_preds = box_preds
            
            if not isinstance(batch_dict['batch_cls_preds'], list):
                cls_preds = batch_dict['batch_cls_preds'][batch_mask]

                src_cls_preds = cls_preds
                assert cls_preds.shape[1] in [1, self.num_class]

                if not batch_dict['cls_preds_normalized']:
                    cls_preds = torch.sigmoid(cls_preds)
            else:
                cls_preds = [x[batch_mask] for x in batch_dict['batch_cls_preds']]
                src_cls_preds = cls_preds
                if not batch_dict['cls_preds_normalized']:
                    cls_preds = [torch.sigmoid(x) for x in cls_preds]

            if post_process_cfg.NMS_CONFIG.MULTI_CLASSES_NMS:
                if not isinstance(cls_preds, list):
                    cls_preds = [cls_preds]
                    multihead_label_mapping = [torch.arange(1, self.num_class, device=cls_preds[0].device)]
                else:
                    multihead_label_mapping = batch_dict['multihead_label_mapping']

                cur_start_idx = 0
                pred_scores, pred_labels, pred_boxes = [], [], []
                for cur_cls_preds, cur_label_mapping in zip(cls_preds, multihead_label_mapping):
                    assert cur_cls_preds.shape[1] == len(cur_label_mapping)
                    cur_box_preds = box_preds[cur_start_idx: cur_start_idx + cur_cls_preds.shape[0]]
                    cur_pred_scores, cur_pred_labels, cur_pred_boxes = model_nms_utils.multi_classes_nms(
                        cls_scores=cur_cls_preds, box_preds=cur_box_preds,
                        nms_config=post_process_cfg.NMS_CONFIG,
                        score_thresh=post_process_cfg.SCORE_THRESH
                    )
                    cur_pred_labels = cur_label_mapping[cur_pred_labels]
                    pred_scores.append(cur_pred_scores)
                    pred_labels.append(cur_pred_labels)
                    pred_boxes.append(cur_pred_boxes)
                    cur_start_idx += cur_cls_preds.shape[0]

                final_scores = torch.cat(pred_scores, dim=0)
                final_labels = torch.cat(pred_labels, dim=0)
                final_boxes = torch.cat(pred_boxes, dim=0)
            else:
                cls_preds, label_preds = torch.max(cls_preds, dim=-1)
                if batch_dict.get('has_class_labels', False):
                    label_key = 'roi_labels' if 'roi_labels' in batch_dict else 'batch_pred_labels'
                    label_preds = batch_dict[label_key][index]
                else:
                    label_preds = label_preds + 1 
                selected, selected_scores = model_nms_utils.class_agnostic_nms(
                    box_scores=cls_preds, box_preds=box_preds,
                    nms_config=post_process_cfg.NMS_CONFIG,
                    score_thresh=post_process_cfg.SCORE_THRESH
                )

                if post_process_cfg.OUTPUT_RAW_SCORE:
                    max_cls_preds, _ = torch.max(src_cls_preds, dim=-1)
                    selected_scores = max_cls_preds[selected]

                final_scores = selected_scores
                final_labels = label_preds[selected]
                final_boxes = box_preds[selected]
                    
            recall_dict = self.generate_recall_record(
                box_preds=final_boxes if 'rois' not in batch_dict else src_box_preds,
                recall_dict=recall_dict, batch_index=index, data_dict=batch_dict,
                thresh_list=post_process_cfg.RECALL_THRESH_LIST
            )        

            record_dict = {
                'pred_boxes': final_boxes,
                'pred_scores': final_scores,
                'pred_labels': final_labels
            }
            pred_dicts.append(record_dict)
            
            batch_dict['pred_dicts'] = pred_dicts
            batch_dict['recall_dict'] = recall_dict

        return batch_dict
    
    @staticmethod
    def generate_recall_record(box_preds, recall_dict, batch_index, data_dict=None, thresh_list=None):
        if 'gt_boxes' not in data_dict:
            return recall_dict

        rois = data_dict['rois'][batch_index] if 'rois' in data_dict else None
        gt_boxes = data_dict['gt_boxes'][batch_index]

        if recall_dict.__len__() == 0:
            recall_dict = {'gt': 0}
            for cur_thresh in thresh_list:
                recall_dict['roi_%s' % (str(cur_thresh))] = 0
                recall_dict['rcnn_%s' % (str(cur_thresh))] = 0

        cur_gt = gt_boxes
        k = cur_gt.__len__() - 1
        while k >= 0 and cur_gt[k].sum() == 0:
            k -= 1
        cur_gt = cur_gt[:k + 1]

        if cur_gt.shape[0] > 0:
            if box_preds.shape[0] > 0:
                iou3d_rcnn = iou3d_nms_utils.boxes_iou3d_gpu(box_preds[:, 0:7], cur_gt[:, 0:7])
            else:
                iou3d_rcnn = torch.zeros((0, cur_gt.shape[0]))

            if rois is not None:
                iou3d_roi = iou3d_nms_utils.boxes_iou3d_gpu(rois[:, 0:7], cur_gt[:, 0:7])

            for cur_thresh in thresh_list:
                if iou3d_rcnn.shape[0] == 0:
                    recall_dict['rcnn_%s' % str(cur_thresh)] += 0
                else:
                    rcnn_recalled = (iou3d_rcnn.max(dim=0)[0] > cur_thresh).sum().item()
                    recall_dict['rcnn_%s' % str(cur_thresh)] += rcnn_recalled
                if rois is not None:
                    roi_recalled = (iou3d_roi.max(dim=0)[0] > cur_thresh).sum().item()
                    recall_dict['roi_%s' % str(cur_thresh)] += roi_recalled

            recall_dict['gt'] += cur_gt.shape[0]
        else:
            gt_iou = box_preds.new_zeros(box_preds.shape[0])
        return recall_dict


class TemporalRadarGateV2(nn.Module):

    def __init__(
        self,
        in_channels=5,
        time_index=-1,
        intensity_index=3,
        time_values=(0.0, -1.0, -2.0),
        current_time_value=0.0,
        time_epsilon=1e-6,
        hidden_dim=32,
        use_feature_tokens=True,
        use_count_stats=True,
        use_centroid_drift=True,
        use_intensity_stats=True,
        use_spatial_compactness=True,
        use_neighbor_consistency=True,
        neighbor_radius=1,       
        include_self_neighbor=False,

        time_decay_lambda=0.2,
        current_gate_floor=0.20,
        gate_bias_init=0.50,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.time_index = time_index
        self.intensity_index = intensity_index
        self.time_values = tuple(float(v) for v in time_values)
        self.current_time_value = float(current_time_value)
        self.time_epsilon = float(time_epsilon)
        self.hidden_dim = hidden_dim

        self.use_feature_tokens = use_feature_tokens
        self.use_count_stats = use_count_stats
        self.use_centroid_drift = use_centroid_drift
        self.use_intensity_stats = use_intensity_stats
        self.use_spatial_compactness = use_spatial_compactness

        self.use_neighbor_consistency = use_neighbor_consistency
        self.neighbor_radius = int(neighbor_radius)
        self.include_self_neighbor = include_self_neighbor

        self.time_decay_lambda = float(time_decay_lambda)
        self.current_gate_floor = float(current_gate_floor)

        cur_idx = None
        for i, v in enumerate(self.time_values):
            if abs(v - self.current_time_value) < self.time_epsilon:
                cur_idx = i
                break

        if cur_idx is None:
            raise ValueError("current_time_value 不在 time_values 中")

        self.current_index = cur_idx

        self.point_feat_dim = in_channels - 1

        if self.use_feature_tokens:
            self.point_mlp = nn.Sequential(
                nn.Linear(self.point_feat_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
            )
        else:
            self.point_mlp = None

        K = len(self.time_values)

        time_abs = torch.tensor([abs(v) for v in self.time_values], dtype=torch.float32)
        self.register_buffer("time_abs", time_abs, persistent=False)

        gate_in_dim = 0

        # 1. 每个时间帧一个 feature token
        if self.use_feature_tokens:
            gate_in_dim += K * hidden_dim

        # 2. count 统计:
        if self.use_count_stats:
            gate_in_dim += 3 * K + 3

        # 3. centroid drift:
        if self.use_centroid_drift:
            gate_in_dim += 2 * (K - 1)

        # 4. intensity 统计:
        if self.use_intensity_stats:
            gate_in_dim += 3 * K + 3

        # 5. spatial compactness:
        if self.use_spatial_compactness:
            gate_in_dim += K + 1

        # 6. neighborhood consistency:
        if self.use_neighbor_consistency:
            gate_in_dim += 13

        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.constant_(self.gate_mlp[-1].bias, gate_bias_init)

    @staticmethod
    def build_valid_mask(num_points, max_points):
        """
        Args:
            num_points: [V]
            max_points: int

        Returns:
            valid_mask: [V, P]
        """
        device = num_points.device
        arange = torch.arange(max_points, device=device).unsqueeze(0)  # [1, P]
        return arange < num_points.unsqueeze(1)                        # [V, P]

    @staticmethod
    def masked_mean(x, mask):
        """
        Args:
            x:    [V, P, D]
            mask: [V, P]

        Returns:
            mean: [V, D]
        """
        mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)                  # [V, P, 1]
        denom = mask_f.sum(dim=1).clamp_min(1.0)                       # [V, 1]
        return (x * mask_f).sum(dim=1) / denom                         # [V, D]

    @staticmethod
    def masked_std(x, mask):
    
        mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)                  # [V, P, 1]
        count = mask_f.sum(dim=1)                                      # [V, 1]
        denom = count.clamp_min(1.0)                                   # [V, 1]

        mean = (x * mask_f).sum(dim=1, keepdim=True) / denom.unsqueeze(1)
        var = ((x - mean) ** 2 * mask_f).sum(dim=1) / denom

        std = torch.sqrt(var.clamp_min(1e-6))                          # [V, D]
        std = std * (count > 0).to(dtype=x.dtype)                      # 空 mask 时置 0

        return std

    @staticmethod
    def masked_max(x, mask):
        """
        Args:
            x:    [V, P, D]
            mask: [V, P]

        Returns:
            max_val: [V, D]
        """
        mask_f = mask.unsqueeze(-1)
        x_masked = x.masked_fill(~mask_f, -1e8)
        max_val = x_masked.max(dim=1).values
        max_val = torch.where(max_val < -1e7, torch.zeros_like(max_val), max_val)
        return max_val

    def split_feature_and_time(self, voxels):
        """
        Args:
            voxels: [V, P, C]

        Returns:
            feat_wo_time: [V, P, C-1]
            tau:          [V, P]
        """
        C = voxels.shape[-1]

        if self.time_index == -1 or self.time_index == C - 1:
            tau = voxels[..., -1]
            feat_wo_time = voxels[..., :-1]
        else:
            tau = voxels[..., self.time_index]
            feat_wo_time = torch.cat(
                [
                    voxels[..., :self.time_index],
                    voxels[..., self.time_index + 1:]
                ],
                dim=-1
            )

        return feat_wo_time, tau

    @staticmethod
    def _build_coord_encoder(coords):
        
        coords = coords.to(torch.int64)

        mins = coords.min(dim=0).values
        maxs = coords.max(dim=0).values

        ranges = (maxs - mins + 1).clamp_min(1)

        D = coords.size(1)
        strides = torch.empty(D, dtype=torch.int64, device=coords.device)
        strides[-1] = 1

        for i in range(D - 2, -1, -1):
            strides[i] = strides[i + 1] * ranges[i + 1]

        return mins, maxs, strides

    @staticmethod
    def _encode_coords_with_encoder(coords, mins, strides):

        coords_shift = coords.to(torch.int64) - mins
        key = (coords_shift * strides).sum(dim=1)
        return key

    def aggregate_neighbor_values(
        self,
        voxel_coords,
        values,
        radius=1,
        include_self=False,
    ):
        
        assert voxel_coords.dim() == 2
        assert values.dim() == 2
        assert voxel_coords.shape[0] == values.shape[0]
        assert voxel_coords.shape[1] >= 4, \
            "voxel_coords should be [V, 4], i.e., [batch,z,y,x]"

        device = voxel_coords.device
        dtype = values.dtype
        V = voxel_coords.shape[0]

        if V == 0:
            return values, torch.zeros((0, 1), device=device, dtype=dtype)

        coords = voxel_coords.to(torch.int64)

        mins, maxs, strides = self._build_coord_encoder(coords)
        key = self._encode_coords_with_encoder(coords, mins, strides)

        key_sorted, perm = torch.sort(key)

        neighbor_sum = torch.zeros_like(values)
        neighbor_count = torch.zeros((V, 1), device=device, dtype=dtype)

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):

                if (dy == 0 and dx == 0) and (not include_self):
                    continue

                query_coords = coords.clone()
                query_coords[:, 2] += dy   # y
                query_coords[:, 3] += dx   # x

                valid_query = torch.ones(V, dtype=torch.bool, device=device)
                for d in range(coords.shape[1]):
                    valid_query = (
                        valid_query
                        & (query_coords[:, d] >= mins[d])
                        & (query_coords[:, d] <= maxs[d])
                    )

                query_key = self._encode_coords_with_encoder(query_coords, mins, strides)

                pos = torch.searchsorted(key_sorted, query_key)
                valid = valid_query & (pos < key_sorted.numel())

                if key_sorted.numel() > 0:
                    pos_safe = pos.clamp(max=key_sorted.numel() - 1)
                    matched = key_sorted[pos_safe] == query_key
                    valid = valid & matched
                else:
                    pos_safe = pos

                if valid.any():
                    src_idx = perm[pos_safe[valid]]
                    dst_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)

                    neighbor_sum[dst_idx] += values[src_idx]
                    neighbor_count[dst_idx] += 1.0

        neighbor_mean = neighbor_sum / neighbor_count.clamp_min(1.0)

        return neighbor_mean, neighbor_count

    def forward(self, voxels, num_points, voxel_coords=None):

        assert voxels.dim() == 3
        assert num_points.dim() == 1
        assert voxels.shape[0] == num_points.shape[0]

        V, P, C = voxels.shape
        device = voxels.device
        dtype = voxels.dtype

        assert C == self.in_channels, \
            f"Expected voxels.shape[-1]={self.in_channels}, but got {C}"

        feat_wo_time, tau = self.split_feature_and_time(voxels)  # [V, P, C-1], [V, P]
        assert feat_wo_time.shape[-1] == self.point_feat_dim, \
            f"Expected feat_wo_time dim={self.point_feat_dim}, but got {feat_wo_time.shape[-1]}"

        xyz = voxels[..., :3]                                    # [V, P, 3]
        intensity = voxels[..., self.intensity_index:self.intensity_index + 1]  # [V, P, 1]

        valid_mask = self.build_valid_mask(num_points, P)         # [V, P]

        if self.use_feature_tokens:
            point_embed = self.point_mlp(feat_wo_time)            # [V, P, H]

        K = len(self.time_values)

        token_list = []
        count_list = []
        presence_list = []
        centroid_list = []

        intensity_mean_list = []
        intensity_max_list = []
        intensity_std_list = []

        compactness_list = []

        for t_val in self.time_values:
            mask_t = (torch.abs(tau - t_val) < self.time_epsilon) & valid_mask  # [V, P]

            count_t = mask_t.sum(dim=1, keepdim=True).to(dtype=dtype)           # [V, 1]
            presence_t = (count_t > 0).to(dtype=dtype)                          # [V, 1]

            count_list.append(count_t)
            presence_list.append(presence_t)

            centroid_t = self.masked_mean(xyz, mask_t)                          # [V, 3]
            centroid_list.append(centroid_t)

            if self.use_feature_tokens:
                token_t = self.masked_mean(point_embed, mask_t)                 # [V, H]
                token_list.append(token_t)

            if self.use_intensity_stats:
                intensity_mean_t = self.masked_mean(intensity, mask_t)          # [V, 1]
                intensity_max_t = self.masked_max(intensity, mask_t)            # [V, 1]
                intensity_std_t = self.masked_std(intensity, mask_t)            # [V, 1]

                intensity_mean_list.append(intensity_mean_t)
                intensity_max_list.append(intensity_max_t)
                intensity_std_list.append(intensity_std_t)

            if self.use_spatial_compactness:
                dist_to_centroid = torch.norm(
                    xyz - centroid_t.unsqueeze(1),
                    dim=-1,
                    keepdim=True
                )                                                              # [V, P, 1]
                compact_t = self.masked_mean(dist_to_centroid, mask_t)          # [V, 1]
                compactness_list.append(compact_t)

        gate_inputs = []

        if self.use_feature_tokens:
            token_cat = torch.cat(token_list, dim=-1)                           # [V, K*H]
            gate_inputs.append(token_cat)

        counts_cat = torch.cat(count_list, dim=-1)                              # [V, K]
        presence_cat = torch.cat(presence_list, dim=-1)                         # [V, K]

        cur_count = count_list[self.current_index]                              # [V, 1]
        cur_has = presence_list[self.current_index]                             # [V, 1]

        raw_total_count = num_points.to(dtype=dtype).unsqueeze(-1)              # [V, 1]
        total_count = raw_total_count.clamp_min(1.0)                            # [V, 1]

        log_counts = torch.log1p(counts_cat)                                    # [V, K]
        count_ratio = counts_cat / total_count                                  # [V, K]
        presence_ratio = presence_cat.mean(dim=-1, keepdim=True)                # [V, 1]
        current_count_ratio = cur_count / total_count                           # [V, 1]

        time_weights = torch.exp(
            -self.time_decay_lambda * self.time_abs.to(device=device, dtype=dtype)
        ).view(1, K)                                                            # [1, K]

        temporal_support = (presence_cat * time_weights).sum(
            dim=-1,
            keepdim=True
        ) / time_weights.sum().clamp_min(1e-6)                                  # [V, 1]

        if self.use_count_stats:
            gate_inputs.extend([
                log_counts,
                count_ratio,
                presence_cat,
                presence_ratio,
                current_count_ratio,
                temporal_support,
            ])

        drift_list = []
        drift_valid_list = []

        if self.use_centroid_drift:
            cur_centroid = centroid_list[self.current_index]                    # [V, 3]

            for i, cent in enumerate(centroid_list):
                if i == self.current_index:
                    continue

                his_has = presence_list[i]                                      # [V, 1]
                valid_pair = cur_has * his_has                                  # [V, 1]

                drift = torch.norm(cent - cur_centroid, dim=-1, keepdim=True)   # [V, 1]
                drift = drift * valid_pair

                drift_list.append(drift)
                drift_valid_list.append(valid_pair)

            if len(drift_list) > 0:
                drift_cat = torch.cat(drift_list, dim=-1)                       # [V, K-1]
                drift_valid_cat = torch.cat(drift_valid_list, dim=-1)           # [V, K-1]

                gate_inputs.append(drift_cat)
                gate_inputs.append(drift_valid_cat)

        if self.use_intensity_stats:
            intensity_mean_cat = torch.cat(intensity_mean_list, dim=-1)         # [V, K]
            intensity_max_cat = torch.cat(intensity_max_list, dim=-1)           # [V, K]
            intensity_std_cat = torch.cat(intensity_std_list, dim=-1)           # [V, K]

            cur_intensity_mean = intensity_mean_list[self.current_index]        # [V, 1]

            hist_mean_list = []
            hist_presence_list = []

            for i in range(K):
                if i == self.current_index:
                    continue

                hist_mean_list.append(intensity_mean_list[i])
                hist_presence_list.append(presence_list[i])

            hist_mean_cat = torch.cat(hist_mean_list, dim=-1)                  # [V, K-1]
            hist_presence_cat = torch.cat(hist_presence_list, dim=-1)          # [V, K-1]

            hist_denom = hist_presence_cat.sum(dim=-1, keepdim=True).clamp_min(1.0)
            hist_intensity_mean = (hist_mean_cat * hist_presence_cat).sum(
                dim=-1,
                keepdim=True
            ) / hist_denom                                                     # [V, 1]

            cur_hist_intensity_diff = torch.abs(
                cur_intensity_mean - hist_intensity_mean
            ) * cur_has                                                        # [V, 1]

            present_denom = presence_cat.sum(dim=-1, keepdim=True).clamp_min(1.0)
            intensity_temporal_mean = (intensity_mean_cat * presence_cat).sum(
                dim=-1,
                keepdim=True
            ) / present_denom                                                  # [V, 1]

            intensity_temporal_var = (
                ((intensity_mean_cat - intensity_temporal_mean) ** 2) * presence_cat
            ).sum(dim=-1, keepdim=True) / present_denom                         # [V, 1]

            intensity_temporal_std = torch.sqrt(
                intensity_temporal_var.clamp_min(1e-6)
            )                                                                  # [V, 1]

            intensity_temporal_std = intensity_temporal_std * (
                presence_cat.sum(dim=-1, keepdim=True) > 0
            ).to(dtype=dtype)

            global_intensity_std = self.masked_std(intensity, valid_mask)       # [V, 1]

            gate_inputs.extend([
                intensity_mean_cat,
                intensity_max_cat,
                intensity_std_cat,
                intensity_temporal_std,
                global_intensity_std,
                cur_hist_intensity_diff,
            ])

        else:
            intensity_mean_cat = torch.zeros((V, K), device=device, dtype=dtype)
            intensity_max_cat = torch.zeros((V, K), device=device, dtype=dtype)
            intensity_std_cat = torch.zeros((V, K), device=device, dtype=dtype)
            intensity_temporal_std = torch.zeros((V, 1), device=device, dtype=dtype)
            global_intensity_std = torch.zeros((V, 1), device=device, dtype=dtype)
            cur_hist_intensity_diff = torch.zeros((V, 1), device=device, dtype=dtype)

        if self.use_spatial_compactness:
            compactness_cat = torch.cat(compactness_list, dim=-1)               # [V, K]

            global_centroid = self.masked_mean(xyz, valid_mask)                 # [V, 3]
            global_dist = torch.norm(
                xyz - global_centroid.unsqueeze(1),
                dim=-1,
                keepdim=True
            )                                                                  # [V, P, 1]
            global_compactness = self.masked_mean(global_dist, valid_mask)      # [V, 1]

            gate_inputs.extend([
                compactness_cat,
                global_compactness,
            ])

        else:
            compactness_cat = torch.zeros((V, K), device=device, dtype=dtype)
            global_compactness = torch.zeros((V, 1), device=device, dtype=dtype)

        if self.use_neighbor_consistency:
            if voxel_coords is None:
                neighbor_features = torch.zeros((V, 13), device=device, dtype=dtype)

            else:
                assert voxel_coords.shape[0] == V, \
                    f"voxel_coords.shape[0]={voxel_coords.shape[0]} but V={V}"

                center_log_count = torch.log1p(raw_total_count)                 # [V, 1]
                center_presence_ratio = presence_ratio                          # [V, 1]
                center_temporal_support = temporal_support                      # [V, 1]

                if self.use_intensity_stats:
                    present_denom = presence_cat.sum(dim=-1, keepdim=True).clamp_min(1.0)

                    center_intensity_mean = (
                        intensity_mean_cat * presence_cat
                    ).sum(dim=-1, keepdim=True) / present_denom                 # [V, 1]

                    center_intensity_std = intensity_temporal_std               # [V, 1]
                else:
                    center_intensity_mean = torch.zeros((V, 1), device=device, dtype=dtype)
                    center_intensity_std = torch.zeros((V, 1), device=device, dtype=dtype)

                if self.use_spatial_compactness:
                    center_compactness = global_compactness                     # [V, 1]
                else:
                    center_compactness = torch.zeros((V, 1), device=device, dtype=dtype)

                center_stats = torch.cat([
                    center_log_count,             # 0
                    center_presence_ratio,        # 1
                    center_temporal_support,      # 2
                    center_intensity_mean,        # 3
                    center_intensity_std,         # 4
                    center_compactness,           # 5
                ], dim=-1)                         # [V, 6]

                neighbor_mean, neighbor_count = self.aggregate_neighbor_values(
                    voxel_coords=voxel_coords,
                    values=center_stats,
                    radius=self.neighbor_radius,
                    include_self=self.include_self_neighbor
                )                              

                if self.include_self_neighbor:
                    max_neighbors = float((2 * self.neighbor_radius + 1) ** 2)
                else:
                    max_neighbors = float((2 * self.neighbor_radius + 1) ** 2 - 1)

                neighbor_occupancy_ratio = neighbor_count / max(max_neighbors, 1.0)

                neighbor_count_mean = neighbor_mean[:, 0:1]
                neighbor_presence_mean = neighbor_mean[:, 1:2]
                neighbor_temporal_support_mean = neighbor_mean[:, 2:3]
                neighbor_intensity_mean = neighbor_mean[:, 3:4]
                neighbor_intensity_std_mean = neighbor_mean[:, 4:5]
                neighbor_compactness_mean = neighbor_mean[:, 5:6]

                center_neighbor_count_diff = torch.abs(
                    center_log_count - neighbor_count_mean
                )

                center_neighbor_presence_diff = torch.abs(
                    center_presence_ratio - neighbor_presence_mean
                )

                center_neighbor_temporal_support_diff = torch.abs(
                    center_temporal_support - neighbor_temporal_support_mean
                )

                center_neighbor_intensity_diff = torch.abs(
                    center_intensity_mean - neighbor_intensity_mean
                )

                center_neighbor_intensity_std_diff = torch.abs(
                    center_intensity_std - neighbor_intensity_std_mean
                )

                center_neighbor_compactness_diff = torch.abs(
                    center_compactness - neighbor_compactness_mean
                )

                neighbor_features = torch.cat([
                    neighbor_occupancy_ratio,                  # [V,1]
                    neighbor_count_mean,                       # [V,1]
                    neighbor_presence_mean,                    # [V,1]
                    neighbor_temporal_support_mean,            # [V,1]
                    neighbor_intensity_mean,                   # [V,1]
                    neighbor_intensity_std_mean,               # [V,1]
                    neighbor_compactness_mean,                 # [V,1]
                    center_neighbor_count_diff,                # [V,1]
                    center_neighbor_presence_diff,             # [V,1]
                    center_neighbor_temporal_support_diff,     # [V,1]
                    center_neighbor_intensity_diff,            # [V,1]
                    center_neighbor_intensity_std_diff,        # [V,1]
                    center_neighbor_compactness_diff,          # [V,1]
                ], dim=-1)                                    # [V,13]

            gate_inputs.append(neighbor_features)

        gate_feat = torch.cat(gate_inputs, dim=-1)                              # [V, D]
        gate_raw = torch.sigmoid(self.gate_mlp(gate_feat))                      # [V, 1]

        if self.current_gate_floor > 0:
            gate = gate_raw * (1.0 - self.current_gate_floor * cur_has) \
                   + self.current_gate_floor * cur_has
        else:
            gate = gate_raw

        return gate
