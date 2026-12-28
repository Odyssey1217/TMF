import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalConvFusion(nn.Module):

    def __init__(self,
                 bev_channels,
                 radar_channels,
                 history_len,
                 hidden_channels=None,
                 alpha_init=-4.0):
        super().__init__()
        self.bev_channels = int(bev_channels)
        self.radar_channels = int(radar_channels)
        self.history_len = int(history_len)
        hidden_channels = int(hidden_channels or bev_channels)

        self.hist_encoder = nn.Sequential(
            nn.Conv2d(self.history_len * self.bev_channels,
                      self.bev_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.bev_channels),
            nn.ReLU(inplace=True),
        )

        self.radar_encoder = nn.Sequential(
            nn.Conv2d(self.radar_channels,
                      self.bev_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.bev_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.bev_channels,
                      self.bev_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.bev_channels),
            nn.ReLU(inplace=True),
        )

        self.fusion_net = nn.Sequential(
            nn.Conv2d(self.bev_channels * 4,
                      hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels,
                      self.bev_channels, kernel_size=3, padding=1, bias=False),
        )
        nn.init.constant_(self.fusion_net[-1].weight, 0.0)
        self.alpha_logit = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, curr_bev, hist_bev, history_valid, radar_bev,
                return_debug=False, history_spatial_valid=None):
        if curr_bev.dim() != 4:
            raise ValueError(f'curr_bev should be [B,C,H,W], got {curr_bev.shape}')
        if hist_bev.dim() != 5:
            raise ValueError(f'hist_bev should be [B,T,C,H,W], got {hist_bev.shape}')

        B, T, C, H, W = hist_bev.shape
        if C != self.bev_channels or curr_bev.shape != (B, C, H, W):
            raise ValueError(
                f'curr/hist shape mismatch: curr={curr_bev.shape}, hist={hist_bev.shape}, C={self.bev_channels}')
        if T != self.history_len:
            raise ValueError(f'history_len mismatch: module={self.history_len}, input={T}')

        valid = history_valid.to(device=curr_bev.device, dtype=curr_bev.dtype)
        valid = valid.view(B, T, 1, 1, 1)
        if history_spatial_valid is not None:
            if tuple(history_spatial_valid.shape) != (B, T, 1, H, W):
                raise ValueError('history_spatial_valid must be [B,T,1,H,W]')
            valid = valid * history_spatial_valid.to(device=curr_bev.device, dtype=curr_bev.dtype)
        hist_bev = hist_bev * valid
        hist_cat = hist_bev.reshape(B, T * C, H, W)
        hist_encoded = self.hist_encoder(hist_cat)

        if radar_bev.dim() != 4:
            raise ValueError(f'radar_bev should be [B,C,H,W], got {radar_bev.shape}')
        if radar_bev.shape[0] != B or radar_bev.shape[1] != self.radar_channels:
            raise ValueError(
                f'radar shape mismatch: radar={radar_bev.shape}, expected B={B}, C={self.radar_channels}')
        if radar_bev.shape[-2:] != curr_bev.shape[-2:]:
            radar_bev = F.interpolate(
                radar_bev,
                size=curr_bev.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        radar_encoded = self.radar_encoder(radar_bev)

        fusion_input = torch.cat([
            curr_bev,
            hist_encoded,
            hist_encoded - curr_bev,
            radar_encoded,
        ], dim=1)

        delta = self.fusion_net(fusion_input)
        alpha = torch.sigmoid(self.alpha_logit)
        if history_spatial_valid is None:
            has_history = (history_valid.sum(dim=1) > 0).to(
                device=curr_bev.device, dtype=curr_bev.dtype).view(B, 1, 1, 1)
        else:
            has_history = (valid.sum(dim=1) > 0).to(dtype=curr_bev.dtype)
        out = curr_bev + alpha * has_history * delta

        return out


class PostMFBEVTemporalFusion(nn.Module):

    def __init__(self,
                 channels,
                 history_len,
                 prior_hidden_channels=32,
                 alpha_init=-4.0,
                 object_bias_init=0.0,
                 compensation_bias_init=0.0,
                 point_cloud_range=None):
        super().__init__()
        self.channels = int(channels)
        self.history_len = int(history_len)
        prior_hidden_channels = int(prior_hidden_channels)
        if point_cloud_range is None:
            point_cloud_range = (0.0, -15.0, 0.0, 72.0, 15.0, 0.0)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)

        local_channels = 7
        range_channels = 4
        compensation_channels = local_channels + range_channels + 3

        self.hist_encoder = nn.Sequential(
            nn.Conv2d(self.history_len * self.channels,
                      self.channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.channels),
            nn.ReLU(inplace=True),
        )

        self.object_gate_net = nn.Sequential(
            nn.Conv2d(local_channels, prior_hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(prior_hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(prior_hidden_channels, 1, kernel_size=3, padding=1, bias=True),
        )
        nn.init.constant_(self.object_gate_net[-1].weight, 0.0)
        nn.init.constant_(self.object_gate_net[-1].bias, float(object_bias_init))

        self.compensation_gate_net = nn.Sequential(
            nn.Conv2d(compensation_channels, prior_hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(prior_hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(prior_hidden_channels, 1, kernel_size=3, padding=1, bias=True),
        )
        nn.init.constant_(self.compensation_gate_net[-1].weight, 0.0)
        nn.init.constant_(self.compensation_gate_net[-1].bias, float(compensation_bias_init))
        self.alpha_logit = nn.Parameter(torch.tensor(float(alpha_init)))

    @staticmethod
    def spatial_mean(value, spatial_valid=None):
        if spatial_valid is None:
            return value.flatten(1).mean(dim=1).view(-1, 1, 1, 1)
        # Accumulate masked spatial reductions in float32 under AMP.
        work = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
        weight = spatial_valid.to(device=value.device, dtype=work.dtype).expand_as(work)
        count = weight.flatten(1).sum(dim=1).view(-1, 1, 1, 1).clamp_min(1.0)
        total = (work * weight).flatten(1).sum(dim=1).view(-1, 1, 1, 1)
        return (total / count).to(dtype=value.dtype)

    def normalize_response(self, value, spatial_valid=None):
        denom = self.spatial_mean(value, spatial_valid).clamp_min(1e-6)
        normalized = value / denom
        if spatial_valid is not None:
            normalized = normalized * spatial_valid.to(dtype=value.dtype)
        return normalized

    def spatial_zscore(self, value, spatial_valid=None):
        if spatial_valid is not None:
            work = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
            mean = self.spatial_mean(work, spatial_valid)
            variance = self.spatial_mean((work - mean).square(), spatial_valid)
            std = variance.clamp_min(1e-12).sqrt()
            normalized = (work - mean) / std
            return (normalized * spatial_valid.to(dtype=work.dtype)).to(dtype=value.dtype)
        flat = value.flatten(1)
        mean = flat.mean(dim=1).view(-1, 1, 1, 1)
        std = flat.std(dim=1, unbiased=False).view(-1, 1, 1, 1).clamp_min(1e-6)
        return (value - mean) / std

    def build_range_prior(self, bev_like):
        B, _, H, W = bev_like.shape
        device, dtype = bev_like.device, bev_like.dtype
        x_min, y_min = self.point_cloud_range[0], self.point_cloud_range[1]
        x_max, y_max = self.point_cloud_range[3], self.point_cloud_range[4]
        xs = torch.linspace(x_min, x_max, W + 1, device=device, dtype=dtype)[:-1]
        ys = torch.linspace(y_min, y_max, H + 1, device=device, dtype=dtype)[:-1]
        xs = xs + (x_max - x_min) / float(W) * 0.5
        ys = ys + (y_max - y_min) / float(H) * 0.5
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        dist = torch.sqrt(xx.square() + yy.square())
        range_norm = (dist / dist.max().clamp_min(1e-6)).view(1, 1, H, W)
        near_mask = (dist < 20.0).to(dtype).view(1, 1, H, W)
        mid_mask = ((dist >= 20.0) & (dist < 40.0)).to(dtype).view(1, 1, H, W)
        far_mask = (dist >= 40.0).to(dtype).view(1, 1, H, W)
        return torch.cat([range_norm, near_mask, mid_mask, far_mask], dim=1).expand(B, 4, H, W)

    def forward(self, curr_bev, hist_bev, history_valid,
                return_debug=False, return_aux=False, history_spatial_valid=None):
        """Return fused BEV features, with gate supervision tensors when requested."""
        if curr_bev.dim() != 4:
            raise ValueError(f'curr_bev should be [B,C,H,W], got {curr_bev.shape}')
        if hist_bev.dim() != 5:
            raise ValueError(f'hist_bev should be [B,T,C,H,W], got {hist_bev.shape}')

        B, T, C, H, W = hist_bev.shape
        if C != self.channels or curr_bev.shape != (B, C, H, W):
            raise ValueError(
                f'curr/hist shape mismatch: curr={curr_bev.shape}, hist={hist_bev.shape}, C={self.channels}')
        if T != self.history_len:
            raise ValueError(f'history_len mismatch: module={self.history_len}, input={T}')

        valid = history_valid.to(device=curr_bev.device, dtype=curr_bev.dtype)
        valid = valid.view(B, T, 1, 1, 1)
        if history_spatial_valid is not None:
            if tuple(history_spatial_valid.shape) != (B, T, 1, H, W):
                raise ValueError('history_spatial_valid must be [B,T,1,H,W]')
            valid = valid * history_spatial_valid.to(device=curr_bev.device, dtype=curr_bev.dtype)
            hist_bev = torch.where(valid.bool(), hist_bev, torch.zeros_like(hist_bev))
        else:
            hist_bev = hist_bev * valid
        hist_cat = hist_bev.reshape(B, T * C, H, W)
        hist_ctx = self.hist_encoder(hist_cat)

        valid_hw = valid.squeeze(2)
        valid_count = valid_hw.sum(dim=1, keepdim=True).clamp_min(1.0)
        if history_spatial_valid is None:
            has_history = (history_valid.sum(dim=1) > 0).to(
                device=curr_bev.device, dtype=curr_bev.dtype).view(B, 1, 1, 1)
            spatial_support = None
        else:
            has_history = (valid_hw.sum(dim=1, keepdim=True) > 0).to(dtype=curr_bev.dtype)
            spatial_support = has_history
            # BatchNorm can produce a response even where the input was all zero.
            hist_ctx = hist_ctx * spatial_support
        valid_ratio = valid_hw.mean(dim=1, keepdim=True).expand(B, 1, H, W)

        interp_delta = hist_ctx - curr_bev
        if spatial_support is not None:
            interp_delta = interp_delta * spatial_support
        abs_diff = interp_delta.abs()
        co_activation = curr_bev * hist_ctx

        curr_response = curr_bev.abs().mean(dim=1, keepdim=True)
        hist_response_each = hist_bev.abs().mean(dim=2)
        hist_response = (hist_response_each * valid_hw).sum(dim=1, keepdim=True) / valid_count
        hist_response_var = (((hist_response_each - hist_response) ** 2) * valid_hw).sum(
            dim=1, keepdim=True) / valid_count

        curr_response_norm = self.normalize_response(curr_response)
        hist_response_norm = self.normalize_response(hist_response, spatial_support)
        response_gain = hist_response_norm - curr_response_norm
        if spatial_support is not None:
            response_gain = response_gain * spatial_support
        hist_var_norm = hist_response_var / (hist_response.square() + 1e-6)
        delta_ratio = abs_diff.mean(dim=1, keepdim=True) / (curr_response + hist_response + 1e-6)
        delta_ratio_norm = self.normalize_response(delta_ratio, spatial_support)
        co_map = self.normalize_response(co_activation.abs().mean(dim=1, keepdim=True), spatial_support)

        local_input = torch.cat([
            curr_response_norm,
            hist_response_norm,
            response_gain,
            hist_var_norm,
            delta_ratio_norm,
            co_map,
            valid_ratio,
        ], dim=1)
        object_gate = torch.sigmoid(self.object_gate_net(local_input))

        scene_gain_pos = self.spatial_mean(F.relu(response_gain), spatial_support).expand(B, 1, H, W)
        scene_hist_var = self.spatial_mean(hist_var_norm, spatial_support).expand(B, 1, H, W)
        scene_delta = self.spatial_mean(delta_ratio, spatial_support).expand(B, 1, H, W)
        range_prior = self.build_range_prior(curr_bev)

        compensation_input = torch.cat([
            local_input,
            range_prior,
            scene_gain_pos,
            scene_hist_var,
            scene_delta,
        ], dim=1)
        compensation_gate = torch.sigmoid(self.compensation_gate_net(compensation_input))

        base_gate = object_gate * compensation_gate
        final_gate = base_gate
        if spatial_support is not None:
            final_gate = final_gate * spatial_support

        alpha = torch.sigmoid(self.alpha_logit)
        raw_update = final_gate * interp_delta
        scaled_update = alpha * has_history * raw_update
        out = curr_bev + scaled_update

        if not return_debug:
            if return_aux:
                return out, {'object_gate': object_gate, 'has_history': has_history}
            return out

        range_norm = range_prior[:, 0:1]
        near_mask = range_prior[:, 1:2]
        mid_mask = range_prior[:, 2:3]
        far_mask = range_prior[:, 3:4]

        var_noise = torch.sigmoid(self.spatial_zscore(hist_var_norm, spatial_support))
        delta_noise = torch.sigmoid(self.spatial_zscore(delta_ratio, spatial_support))
        low_co_noise = torch.sigmoid(-self.spatial_zscore(co_map, spatial_support))
        noise_proxy = (var_noise + delta_noise + low_co_noise) / 3.0
        if spatial_support is not None:
            noise_proxy = noise_proxy * spatial_support

        update_abs = scaled_update.abs().mean()
        curr_abs = curr_bev.abs().mean()
        interp_delta_abs = interp_delta.abs().mean()

        debug = {
            'post_mf_temporal_alpha': alpha.detach(),
            'post_mf_has_history_mean': has_history.mean().detach(),
            'post_mf_hist_ctx_abs': hist_ctx.abs().mean().detach(),
            'post_mf_curr_abs': curr_abs.detach(),
            'post_mf_hist_curr_diff_abs': abs_diff.mean().detach(),
            'post_mf_object_gate_mean': object_gate.mean().detach(),
            'post_mf_compensation_gate_mean': compensation_gate.mean().detach(),
            'post_mf_noise_proxy_mean': noise_proxy.mean().detach(),
            'post_mf_base_gate_mean': base_gate.mean().detach(),
            'post_mf_final_gate_mean': final_gate.mean().detach(),
            'post_mf_gate_mean': final_gate.mean().detach(),
            'post_mf_curr_response_mean': curr_response.mean().detach(),
            'post_mf_hist_response_mean': hist_response.mean().detach(),
            'post_mf_response_gain_mean': response_gain.mean().detach(),
            'post_mf_hist_var_norm_mean': hist_var_norm.mean().detach(),
            'post_mf_delta_ratio_mean': delta_ratio.mean().detach(),
            'post_mf_range_norm_mean': range_norm.mean().detach(),
            'post_mf_near_ratio': near_mask.mean().detach(),
            'post_mf_mid_ratio': mid_mask.mean().detach(),
            'post_mf_far_ratio': far_mask.mean().detach(),
            'post_mf_scene_gain_pos_mean': scene_gain_pos.mean().detach(),
            'post_mf_scene_hist_var_mean': scene_hist_var.mean().detach(),
            'post_mf_scene_delta_mean': scene_delta.mean().detach(),
            'post_mf_interp_delta_abs': interp_delta_abs.detach(),
            'post_mf_update_abs': update_abs.detach(),
            'post_mf_update_curr_ratio': (update_abs / curr_abs.clamp_min(1e-6)).detach(),
            'post_mf_update_delta_ratio': (update_abs / interp_delta_abs.clamp_min(1e-6)).detach(),
        }
        if not return_aux:
            return out, debug

        aux = {
            'gate': final_gate,
            'base_gate': base_gate,
            'object_gate': object_gate,
            'compensation_gate': compensation_gate,
            'noise_proxy': noise_proxy,
            'hist_ctx': hist_ctx,
            'abs_diff': abs_diff,
            'delta_ratio': delta_ratio,
            'interp_delta': interp_delta,
            'raw_update': raw_update,
            'scaled_update': scaled_update,
            'has_history': has_history,
            'history_valid_ratio': valid_ratio,
            'curr_response': curr_response,
            'hist_response': hist_response,
            'response_gain': response_gain,
            'hist_response_var': hist_response_var,
            'hist_var_norm': hist_var_norm,
            'co_map': co_map,
            'var_noise': var_noise,
            'delta_noise': delta_noise,
            'low_co_noise': low_co_noise,
            'range_norm': range_norm,
            'near_mask': near_mask,
            'mid_mask': mid_mask,
            'far_mask': far_mask,
            'scene_gain_pos': scene_gain_pos,
            'scene_hist_var': scene_hist_var,
            'scene_delta': scene_delta,
        }
        return out, debug, aux
