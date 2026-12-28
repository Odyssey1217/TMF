import torch
import torch.nn as nn


def generate_forward_transformation_matrix_kradar(img_meta_dict):
    res = torch.eye(3)

    if 'transformation_3d_flow' in img_meta_dict:
        for transform_type in img_meta_dict['transformation_3d_flow']:
            if transform_type == "R":
                if "pcd_rotation" in img_meta_dict:
                    pcd_rotation = torch.as_tensor(img_meta_dict['pcd_rotation']).float()
                    res = pcd_rotation.T @ res

            elif transform_type == "S":
                if "pcd_scale_factor" in img_meta_dict:
                    res = res * float(img_meta_dict['pcd_scale_factor'])

            elif transform_type == "T":
                pass

            elif transform_type == "HF":
                if img_meta_dict.get("pcd_horizontal_flip", False):
                    tmp = torch.eye(3)
                    tmp[1, 1] = -1
                    res = tmp @ res

            elif transform_type == "VF":
                if img_meta_dict.get("pcd_vertical_flip", False):
                    tmp = torch.eye(3)
                    tmp[0, 0] = -1
                    res = tmp @ res

            else:
                raise RuntimeError(f"Unknown transform_type: {transform_type}")

    hom_res = torch.eye(4)
    hom_res[:3, :3] = res
    return hom_res


class FusionFusedBEVHistoryBank(nn.Module):

    def __init__(
        self,
        history_cat_num=6,
        debug=False,
        max_debug_print=10,
    ):
        super().__init__()

        self.history_cat_num = history_cat_num
        self.debug = debug
        self.max_debug_print = max_debug_print
        self.debug_print_count = 0

        self.history_sweep_time = None      
        self.history_seq_ids = None         
        self.history_forward_augs = None    
        self.his_occ_feat = None            
        self.his_occ_mask = None            

        self.history_valid = None           
        self.history_poses = None           

    @torch.no_grad()
    def reset_history(self):
        
        self.history_sweep_time = None
        self.history_seq_ids = None
        self.history_forward_augs = None
        self.his_occ_feat = None
        self.his_occ_mask = None
        self.history_valid = None
        self.history_poses = None
        self.debug_print_count = 0

    def _get_rank(self):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return 0

    def _parse_meta(self, img_metas, device, dtype):
        
        seq_ids = torch.LongTensor([
            int(single_meta['sequence_group_idx'])
            for single_meta in img_metas
        ]).to(device)

        start_of_sequence = torch.BoolTensor([
            bool(single_meta['start_of_sequence'])
            for single_meta in img_metas
        ]).to(device)

        forward_augs = torch.stack([
            generate_forward_transformation_matrix_kradar(single_meta)
            for single_meta in img_metas
        ], dim=0).to(device=device, dtype=dtype)

        curr_to_prev_lidar_rt = torch.stack([
            torch.as_tensor(
                single_meta.get('curr_to_prev_lidar_rt', torch.eye(4)),
                device=device,
                dtype=dtype
            )
            for single_meta in img_metas
        ], dim=0)

        curr_lidar_pose = torch.stack([
            torch.as_tensor(
                single_meta.get('pose', torch.eye(4)),
                device=device,
                dtype=torch.float32
            )
            for single_meta in img_metas
        ], dim=0)

        return seq_ids, start_of_sequence, forward_augs, curr_to_prev_lidar_rt, curr_lidar_pose

    def _init_history(self, curr_bev, occ_mask, occ_bev_feat, seq_ids, forward_augs, curr_lidar_pose):
        
        B, C, H, W = curr_bev.shape
        device = curr_bev.device

        self.history_seq_ids = seq_ids.clone()
        self.history_forward_augs = forward_augs.clone()
        self.his_occ_mask = occ_mask.detach().clone()

        self.history_valid = torch.zeros(
            B,
            self.history_cat_num,
            dtype=torch.bool,
            device=device
        )

        self.history_sweep_time = curr_bev.new_zeros(B, self.history_cat_num)

        self.his_occ_feat = occ_bev_feat.repeat(1, self.history_cat_num).detach()
        self.history_poses = curr_lidar_pose[:, None].repeat(
            1, self.history_cat_num, 1, 1
        ).detach()

    def _reset_batch_slots(
        self,
        curr_bev,
        occ_mask,
        occ_bev_feat,
        seq_ids,
        start_of_sequence,
        forward_augs,
        curr_lidar_pose,
    ):
       
        B, C, H, W = curr_bev.shape

        
        true_counts = self.his_occ_mask.sum(dim=(1, 2))

        occ_indices = torch.nonzero(occ_mask, as_tuple=False)

        for batch_idx in range(B):
            if not bool(start_of_sequence[batch_idx]):
                continue

            batch_indices = (occ_indices[:, 0] == batch_idx).nonzero(as_tuple=True)[0]
            batch_occ_bev_feat = occ_bev_feat[batch_indices]  # [N_b, C]

            repeated_occ_bev_feat = batch_occ_bev_feat.repeat(1, self.history_cat_num)

            start = int(true_counts[:batch_idx].sum().item())
            end = start + int(true_counts[batch_idx].item())

            self.his_occ_feat = torch.cat([
                self.his_occ_feat[:start],
                repeated_occ_bev_feat.detach(),
                self.his_occ_feat[end:]
            ], dim=0)

            self.history_valid[batch_idx] = False
            self.history_sweep_time[batch_idx] = 0
            self.history_poses[batch_idx] = curr_lidar_pose[batch_idx].view(
                1, 4, 4
            ).repeat(self.history_cat_num, 1, 1)
            self.history_seq_ids[batch_idx] = seq_ids[batch_idx]
            self.history_forward_augs[batch_idx] = forward_augs[batch_idx]

    def _assert_sequence_consistency(self, seq_ids, start_of_sequence):
        not_start = ~start_of_sequence

        if not_start.any():
            mismatch = (self.history_seq_ids != seq_ids)[not_start].sum()
            assert mismatch == 0, \
                "History sequence mismatch: history_seq_ids={}, seq_ids={}, start={}".format(
                    self.history_seq_ids.detach().cpu().tolist(),
                    seq_ids.detach().cpu().tolist(),
                    start_of_sequence.detach().cpu().tolist()
                )

    def _make_history_pack(
        self,
        curr_bev,
        img_metas,
        seq_ids,
        start_of_sequence,
        curr_to_prev_lidar_rt,
        curr_lidar_pose,
    ):
        history_pack = {
            'his_occ_feat': self.his_occ_feat.detach(),

            'his_occ_mask': self.his_occ_mask.detach(),

            'history_valid': self.history_valid.detach(),

            'history_sweep_time': self.history_sweep_time.detach(),

            'history_seq_ids': self.history_seq_ids.detach(),

            'history_forward_augs': self.history_forward_augs.detach(),

            'curr_to_prev_lidar_rt': curr_to_prev_lidar_rt.detach(),

            'curr_lidar_pose': curr_lidar_pose.detach(),
            'history_poses': self.history_poses.detach(),

            'seq_ids': seq_ids.detach(),
            'start_of_sequence': start_of_sequence.detach(),

            'curr_bev_shape': curr_bev.shape,

            'img_metas': img_metas,
        }

        return history_pack

    def _debug_print(self, curr_bev, img_metas, seq_ids, start_of_sequence):
        if not self.debug:
            return

        if self.debug_print_count >= self.max_debug_print:
            return

        rank = self._get_rank()
        if rank == 0:
            frame_debug = [m.get('frame_idx', None) for m in img_metas]
            print(
                '[FUSED BEV HISTORY DEBUG]',
                'frame=', frame_debug,
                'seq_ids=', seq_ids.detach().cpu().tolist(),
                'start=', start_of_sequence.detach().cpu().tolist(),
                'history_seq_ids=', self.history_seq_ids.detach().cpu().tolist(),
                'history_valid=', self.history_valid.detach().cpu().int().tolist(),
                'history_sweep_time=', self.history_sweep_time.detach().cpu().tolist(),
                'history_poses_shape=', list(self.history_poses.shape),
                'his_occ_feat_shape=', list(self.his_occ_feat.shape),
                'curr_bev_shape=', list(curr_bev.shape),
            )

        self.debug_print_count += 1

    def _update_history(self, curr_bev, occ_mask, occ_bev_feat, curr_lidar_pose):

        B, C, H, W = curr_bev.shape
        device = curr_bev.device
        dtype = curr_bev.dtype

        old_history = self.his_occ_feat[:, : C * (self.history_cat_num - 1)].detach()

        self.his_occ_feat = torch.cat(
            [
                occ_bev_feat.detach().clone(),  
                old_history                     
            ],
            dim=1
        )

        old_valid = self.history_valid[:, : self.history_cat_num - 1]  # [B, T-1]

        new_valid_first = torch.ones(
            B, 1,
            dtype=torch.bool,
            device=device
        )

        self.history_valid = torch.cat(
            [
                new_valid_first,  
                old_valid         
            ],
            dim=1
        )

        old_time = self.history_sweep_time[:, : self.history_cat_num - 1]  # [B, T-1]

        new_time_first = torch.ones(
            B, 1,
            dtype=dtype,
            device=device
        )

        new_time_rest = torch.where(
            old_valid,                  
            old_time + 1,
            torch.zeros_like(old_time)  
        )

        self.history_sweep_time = torch.cat(
            [
                new_time_first,
                new_time_rest
            ],
            dim=1
        )

        old_poses = self.history_poses[:, : self.history_cat_num - 1].detach()
        self.history_poses = torch.cat(
            [
                curr_lidar_pose[:, None].detach().clone(),
                old_poses
            ],
            dim=1
        )

        self.his_occ_mask = occ_mask.detach().clone()

    def forward(self, curr_bev, img_metas, occ_mask=None):

        device = curr_bev.device
        dtype = curr_bev.dtype

        B, C, H, W = curr_bev.shape

        seq_ids, start_of_sequence, forward_augs, curr_to_prev_lidar_rt, curr_lidar_pose = self._parse_meta(
            img_metas=img_metas,
            device=device,
            dtype=dtype
        )

        if occ_mask is None:
            occ_mask = torch.ones((B, H, W), dtype=torch.bool, device=device)
        else:
            occ_mask = occ_mask.to(device=device, dtype=torch.bool)

        occ_bev_feat = curr_bev.permute(0, 2, 3, 1).contiguous()[occ_mask]

        if self.his_occ_feat is None:
            self._init_history(
                curr_bev=curr_bev,
                occ_mask=occ_mask,
                occ_bev_feat=occ_bev_feat,
                seq_ids=seq_ids,
                forward_augs=forward_augs,
                curr_lidar_pose=curr_lidar_pose
            )

        if self.history_seq_ids.shape[0] != B:
            self.reset_history()
            return self.forward(curr_bev, img_metas, occ_mask)

        if self.his_occ_mask.shape != occ_mask.shape:
            self.reset_history()
            return self.forward(curr_bev, img_metas, occ_mask)

        self._reset_batch_slots(
            curr_bev=curr_bev,
            occ_mask=occ_mask,
            occ_bev_feat=occ_bev_feat,
            seq_ids=seq_ids,
            start_of_sequence=start_of_sequence,
            forward_augs=forward_augs,
            curr_lidar_pose=curr_lidar_pose
        )

        self._assert_sequence_consistency(
            seq_ids=seq_ids,
            start_of_sequence=start_of_sequence
        )

        history_pack = self._make_history_pack(
            curr_bev=curr_bev,
            img_metas=img_metas,
            seq_ids=seq_ids,
            start_of_sequence=start_of_sequence,
            curr_to_prev_lidar_rt=curr_to_prev_lidar_rt,
            curr_lidar_pose=curr_lidar_pose
        )

        self._debug_print(
            curr_bev=curr_bev,
            img_metas=img_metas,
            seq_ids=seq_ids,
            start_of_sequence=start_of_sequence
        )

        self._update_history(
            curr_bev=curr_bev,
            occ_mask=occ_mask,
            occ_bev_feat=occ_bev_feat,
            curr_lidar_pose=curr_lidar_pose
        )

        self.history_seq_ids = seq_ids.clone()
        self.history_forward_augs = forward_augs.clone()

        return history_pack
