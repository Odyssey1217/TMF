import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalRadarVoxelRefiner(nn.Module):

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 32,
        time_index: int = -1,
        time_values=(0.0, -1.0, -2.0),
        current_time_value: float = 0.0,
        time_epsilon: float = 1e-6,
        use_count_stats: bool = True,
        use_centroid_drift: bool = True,
        gate_type: str = "channel",   # "scalar" or "channel"
        keep_time_channel: bool = False,
    ):
        super().__init__()

        assert in_channels >= 2, "输入至少要包含 1 个特征维 + 1 个时间维"
        assert len(time_values) >= 1
        assert gate_type in ["scalar", "channel"]

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.time_index = time_index
        self.time_values = tuple(float(v) for v in time_values)
        self.current_time_value = float(current_time_value)
        self.time_epsilon = float(time_epsilon)
        self.use_count_stats = use_count_stats
        self.use_centroid_drift = use_centroid_drift
        self.gate_type = gate_type
        self.keep_time_channel = keep_time_channel

        cur_idx = None
        for i, v in enumerate(self.time_values):
            if abs(v - self.current_time_value) < self.time_epsilon:
                cur_idx = i
                break
        if cur_idx is None:
            raise ValueError("current_time_value 不在 time_values 中")
        self.current_index = cur_idx

        self.point_feat_dim = in_channels - 1

        self.point_mlp = nn.Sequential(
            nn.Linear(self.point_feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # 融合所有时间 token
        self.hist_fuse = nn.Sequential(
            nn.Linear(len(self.time_values) * hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

        gate_in_dim = len(self.time_values) * hidden_dim
        if self.use_count_stats:
            gate_in_dim += len(self.time_values) + 1
        if self.use_centroid_drift:
            gate_in_dim += (len(self.time_values) - 1)

        gate_out_dim = hidden_dim if gate_type == "channel" else 1
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, gate_out_dim),
        )

        self.scale_mlp = nn.Linear(hidden_dim, self.point_feat_dim)
        self.bias_mlp = nn.Linear(hidden_dim, self.point_feat_dim)

    @staticmethod
    def build_valid_mask(num_points: torch.Tensor, max_points: int) -> torch.Tensor:
        """
        num_points: [V]
        return: [V, T]
        """
        device = num_points.device
        arange = torch.arange(max_points, device=device).unsqueeze(0)  # [1,T]
        return arange < num_points.unsqueeze(1)

    @staticmethod
    def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x:    [V,T,D]
        mask: [V,T]
        out:  [V,D]
        """
        mask_f = mask.unsqueeze(-1).float()
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        return (x * mask_f).sum(dim=1) / denom

    def split_feature_and_time(self, voxels: torch.Tensor):
        """
        voxels: [V,T,C]
        return:
            feat_wo_time: [V,T,C-1]
            tau:          [V,T]
        """
        if self.time_index == -1 or self.time_index == voxels.shape[-1] - 1:
            tau = voxels[..., -1]
            feat_wo_time = voxels[..., :-1]
        else:
            tau = voxels[..., self.time_index]
            feat_wo_time = torch.cat(
                [voxels[..., :self.time_index], voxels[..., self.time_index + 1:]],
                dim=-1
            )
        return feat_wo_time, tau

    def forward(self, voxels: torch.Tensor, num_points: torch.Tensor):
        """
        voxels:     [V,T,C]
        num_points: [V]
        """
        assert voxels.dim() == 3
        assert num_points.dim() == 1
        assert voxels.shape[0] == num_points.shape[0]

        V, T, C = voxels.shape

        feat_wo_time, tau = self.split_feature_and_time(voxels)  # [V,T,C-1], [V,T]
        xyz = voxels[..., :3]                                    # 默认前三维是 xyz

        valid_mask = self.build_valid_mask(num_points, T)        # [V,T]

        # 点级编码
        point_embed = self.point_mlp(feat_wo_time)               # [V,T,H]

        token_list = []
        count_list = []
        centroid_list = []

        # 对每个时间标签分别做 voxel 内聚合
        for t_val in self.time_values:
            mask_t = (torch.abs(tau - t_val) < self.time_epsilon) & valid_mask  # [V,T]

            count_t = mask_t.sum(dim=1, keepdim=True).float()      # [V,1]
            token_t = self.masked_mean(point_embed, mask_t)        # [V,H]
            centroid_t = self.masked_mean(xyz, mask_t)             # [V,3]

            token_list.append(token_t)
            count_list.append(count_t)
            centroid_list.append(centroid_t)

        z_cur = token_list[self.current_index]                     # [V,H]
        z_hist = self.hist_fuse(torch.cat(token_list, dim=-1))    # [V,H]

        gate_inputs = [torch.cat(token_list, dim=-1)]

        if self.use_count_stats:
            counts_cat = torch.cat(count_list, dim=-1)                         # [V,K]
            presence_ratio = (counts_cat > 0).float().mean(dim=-1, keepdim=True)  # [V,1]
            gate_inputs.append(counts_cat)
            gate_inputs.append(presence_ratio)

        if self.use_centroid_drift:
            cur_centroid = centroid_list[self.current_index]
            drift_list = []
            for i, cent in enumerate(centroid_list):
                if i == self.current_index:
                    continue
                drift = torch.norm(cent - cur_centroid, dim=-1, keepdim=True)  # [V,1]
                drift = drift * (count_list[i] > 0).float()
                drift_list.append(drift)
            if len(drift_list) > 0:
                gate_inputs.append(torch.cat(drift_list, dim=-1))

        gate_feat = torch.cat(gate_inputs, dim=-1)
        gate = torch.sigmoid(self.gate_mlp(gate_feat))            # [V,1] or [V,H]

        ctx = z_cur + gate * (z_hist - z_cur)                     # [V,H]

        scale = torch.sigmoid(self.scale_mlp(ctx)).unsqueeze(1)   # [V,1,C-1]
        bias = self.bias_mlp(ctx).unsqueeze(1)                    # [V,1,C-1]

        refined_feat = feat_wo_time * (1.0 + scale) + bias       # [V,T,C-1]

        refined_feat = refined_feat * valid_mask.unsqueeze(-1).float()

        if self.keep_time_channel:
            out_voxels = torch.cat([refined_feat, tau.unsqueeze(-1)], dim=-1)  # [V,T,C]
        else:
            out_voxels = refined_feat                                           # [V,T,C-1]

        aux_dict = {
            "token_list": token_list,
            "count_list": count_list,
            "centroid_list": centroid_list,
            "z_cur": z_cur,
            "z_hist": z_hist,
            "ctx": ctx,
            "gate": gate,
        }

        return out_voxels, aux_dict