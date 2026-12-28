'''
* Copyright (c) AVELab, KAIST. All rights reserved.
* author: Donghee Paek, AVELab, KAIST
* e-mail: donghee.paek@kaist.ac.kr
'''

import os
import os.path as osp
import torch
import numpy as np
import open3d as o3d
import copy

from tqdm import tqdm
from easydict import EasyDict
import random
from torch.utils.data import Dataset

roi = [0,-15,-2,72,15,7.6]
dict_cfg = dict(
    path_data = dict(
        list_dir_kradar = ['/mnt/32THHD/K-Radar-dataset'],
        split = ['/mnt/32THHD/gwk/TMF-main/K-Radar-main-repo/resources/split/train.txt',
                 '/mnt/32THHD/gwk/TMF-main/K-Radar-main-repo/resources/split/test.txt'],
        revised_label_v1_1 = '/mnt/32THHD/gwk/TMF-main/K-Radar-main-repo/tools/revise_label/kradar_revised_label_v1_1',
        revised_label_v2_0 = '/mnt/32THHD/gwk/TMF-main/K-Radar-main-repo/tools/revise_label/kradar_revised_label_v2_0/KRadar_refined_label_by_UWIPL',
        revised_label_v2_1 = '/mnt/32THHD/gwk/TMF-main/K-Radar-main-repo/tools/kradar_revised_label_v2_1/KRadar_revised_visibility',
        seq_pose = '/mnt/32THHD/gwk/K-Radar/odometry/gt/',
    ),
    label = { # (consider, logit_idx, rgb, bgr)
        'calib':            True,
        'onlyR':            False,
        'consider_cls':     True,
        'consider_roi':     True,
        'remove_0_obj':     True,
        'Sedan':            [True,  1,  [0, 1, 0],       [0,255,0]],
        'Bus or Truck':     [True,  2,  [1, 0.2, 0],     [0,50,255]],
        'Motorcycle':       [False, -1, [1, 0, 0],       [0,0,255]],
        'Bicycle':          [False, -1, [1, 1, 0],       [0,255,255]],
        'Bicycle Group':    [False, -1, [0, 0.5, 1],     [0,128,255]],
        'Pedestrian':       [False, -1, [0, 0, 1],       [255,0,0]],
        'Pedestrian Group': [False, -1, [0.4, 0, 1],     [255,0,100]],
        'Label':            [False, -1, [0.5, 0.5, 0.5], [128,128,128]],
    },
    label_version = 'v2_1', # ['v1_0', 'v1_1', 'v2_0', 'v2_1']
    item = dict(calib=True, ldr64=True, ldr128=False, rdr=False, rdr_sparse=True, cam=False),
    calib = dict(z_offset=0.7),
    ldr64 = dict(processed=False, skip_line=13, n_attr=9, inside_ldr64=True, calib=True,),
    rdr = dict(cube=False,),
    rdr_sparse = dict(
        processed=True,
        dir='/mnt/32THHD/K-Radar-dataset/sparse_radar_tensor_wide_range/rtnh_wider_1p_1/',
        n_used=5,
        sample_points=10240
    ),
    roi = dict(filter=True, xyz=roi, keys=['ldr64', 'rdr_sparse'], check_azimuth_for_rdr=True, azimuth_deg=[-53,53]),
    seq_num = 6,

    temporal = dict(
        use_multiframe_to = 'radar',  
        add_time_dim = True,         
        use_future_frames = False,    
        time_scale = 1.0,
    )
)


class KRadarDetection_v2_0_seq(Dataset):
    def __init__(self, cfg=None, split='all'):
        if cfg == None:
            cfg = EasyDict(dict_cfg)
            cfg_from_yaml = False
            self.cfg = cfg
        else:
            cfg_from_yaml = True
            self.cfg = cfg.DATASET

        self.seq_num = self.cfg.seq_num
        self.label = self.cfg.label
        self.label_version = self.cfg.get('label_version', 'v2_1')
        self.load_label_in_advance = True if self.label.remove_0_obj else False
        
        self.item = self.cfg.item
        self.calib = self.cfg.calib
        self.ldr64 = self.cfg.ldr64
        self.rdr_sparse = self.cfg.rdr_sparse
        self.roi = self.cfg.roi

        self.temporal = self.cfg.get('temporal', EasyDict({
            'use_multiframe_to': 'none',
            'add_time_dim': False,
            'use_future_frames': False,
            'time_scale': 1.0,
        }))

        if self._should_use_multiframe('radar') or self._should_use_multiframe('lidar'):
            self.load_label_in_advance = True

        self.list_dict_item = self.load_dict_item(self.cfg.path_data, split)
        if cfg_from_yaml:
            self.cfg.NUM = len(self)
         
        self.collate_ver = self.cfg.get('collate_fn', 'v2_0') # Post-processing

    def _should_use_multiframe(self, sensor_name):
        """
        sensor_name: 'radar' or 'lidar'
        """
        mode = self.temporal.use_multiframe_to
        if mode == 'both':
            return True
        if mode == sensor_name:
            return True
        return False

    def _get_full_time_offsets(self):

        if (not self._should_use_multiframe('radar')) and (not self._should_use_multiframe('lidar')):
            return [0]

        if self.temporal.use_future_frames:
            return list(range(-self.seq_num, self.seq_num + 1))
        else:
            return list(range(-self.seq_num, 1))

    def _get_valid_time_pairs(self, idx_cur, seq_len, time_offsets):

        valid_pairs = []
        for rel_t in time_offsets:
            idx_seq = idx_cur + rel_t
            if 0 <= idx_seq < seq_len:
                valid_pairs.append((rel_t, idx_seq))
        return valid_pairs
    
    def _label_sort_key(self, label_name):
        
        stem = osp.splitext(label_name)[0]

        try:
            radar_str, lidar_str = stem.split('-')
            radar_idx = int(radar_str)
            lidar_idx = int(lidar_str)
            return radar_idx, lidar_idx
        except Exception:
            return stem

    def _build_temporal_groups_after_split(self, list_dict_item, time_offsets):

        # 保证顺序是 seq -> frame_idx
        list_dict_item = sorted(
            list_dict_item,
            key=lambda item: (int(item['meta']['seq']), int(item['meta']['frame_idx']))
        )

        grouped_items = []
        current_group = []
        current_group_id = -1
        train_chunk_len = int(getattr(self.temporal, 'train_chunk_len', -1))

        def flush_group(group_items, group_id):
            
            if len(group_items) == 0:
                return []

            out_items = []
            group_len = len(group_items)

            for local_idx, dict_item in enumerate(group_items):
                new_dict_item = copy.deepcopy(dict_item)

                valid_pairs = self._get_valid_time_pairs(
                    local_idx,
                    group_len,
                    time_offsets
                )

                new_dict_item['seq_meta'] = []
                new_dict_item['seq_rel_time'] = []

                for rel_t, idx_seq in valid_pairs:
                    new_dict_item['seq_meta'].append(group_items[idx_seq]['meta'])
                    new_dict_item['seq_rel_time'].append(rel_t)

                new_dict_item['meta']['seq_rel_time'] = new_dict_item['seq_rel_time']

                new_dict_item['meta']['sequence_group_idx'] = int(group_id)
                new_dict_item['meta']['start_of_sequence'] = (local_idx == 0)

                # 当前帧 -> 上一帧 的pose变换
                if local_idx == 0:
                    new_dict_item['meta']['curr_to_prev_lidar_rt'] = np.eye(4, dtype=np.float32)
                else:
                    cur_pose = new_dict_item['meta']['pose']
                    prev_pose = group_items[local_idx - 1]['meta']['pose']

                    curr_to_prev = prev_pose @ np.linalg.inv(cur_pose)
                    new_dict_item['meta']['curr_to_prev_lidar_rt'] = curr_to_prev.astype(np.float32)

                out_items.append(new_dict_item)

            return out_items

        prev_meta = None

        for item in list_dict_item:
            meta = item['meta']
            new_group = False

            if prev_meta is None:
                new_group = True
            else:
                # seq变化，必须开新group
                if meta['seq'] != prev_meta['seq']:
                    new_group = True

                # split变化，必须开新group
                elif meta['split'] != prev_meta['split']:
                    new_group = True

                # frame_idx不连续，必须开新group
                elif int(meta['frame_idx']) != int(prev_meta['frame_idx']) + 1:
                    new_group = True

                # train split only: keep short ordered chunks, then let sampler shuffle chunks.
                elif (
                    train_chunk_len > 0
                    and meta['split'] == 'train'
                    and len(current_group) >= train_chunk_len
                ):
                    new_group = True

            if new_group:
                if len(current_group) > 0:
                    grouped_items.extend(
                        flush_group(current_group, current_group_id)
                    )

                current_group_id += 1
                current_group = []

            current_group.append(item)
            prev_meta = meta

        if len(current_group) > 0:
            grouped_items.extend(
                flush_group(current_group, current_group_id)
            )

        # 这个 self.flag 给后续 CRTFusion-style sequence sampler 使用
        self.flag = np.array(
            [item['meta']['sequence_group_idx'] for item in grouped_items],
            dtype=np.int64
        )

        return grouped_items

    def _get_sensor_seq(self, dict_item, sensor_name):
        full_meta = dict_item['seq_meta']
        full_rel_time = dict_item['seq_rel_time']

        if self._should_use_multiframe(sensor_name):
            return full_meta, full_rel_time

        # 单帧模式：只取当前帧
        cur_idx = full_rel_time.index(0)
        return [full_meta[cur_idx]], [0]

    def _should_add_time_to_sensor(self, sensor_name):
        
        return self.temporal.add_time_dim and self._should_use_multiframe(sensor_name)

    def _append_time_feature(self, points, rel_t, sensor_name):
        
        if points.shape[0] == 0:
            return points

        if not self._should_add_time_to_sensor(sensor_name):
            return points

        time_val = float(rel_t) * float(self.temporal.time_scale)
        time_col = np.full((points.shape[0], 1), time_val, dtype=points.dtype)
        return np.concatenate([points, time_col], axis=1)

    def load_dict_item(self, path_data, split):
        def get_split(split_txt, list_dict_split, val):
            f = open(split_txt, 'r')
            lines = f.readlines()
            f.close()
            for line in lines:
                seq, label = line.split(',')
                list_dict_split[int(seq)][label.rstrip('\n')] = val

        list_dict_split = [dict() for _ in range(58 + 1)]
        get_split(path_data.split[0], list_dict_split, 'train')
        get_split(path_data.split[1], list_dict_split, 'test')

        pose_root_path = path_data.seq_pose

        # 找出每一个seq所属的path
        list_seqs_w_header = []
        for path_header in path_data.list_dir_kradar:
            list_seqs = os.listdir(path_header)
            for seq in list_seqs:
                if seq.find("sparse") == -1:
                    list_seqs_w_header.extend([(seq, path_header)])

        new_header_for_17 = '/home/gwk/'

        # 先删掉旧的17
        list_seqs_w_header = [
            (seq, header) for seq, header in list_seqs_w_header
            if seq != '17'
        ]

        # 再手动加上新的17
        if os.path.isdir(osp.join(new_header_for_17, '17')):
            list_seqs_w_header.append(('17', new_header_for_17))
        else:
            raise FileNotFoundError(
                f"Sequence 17 not found in new path: {osp.join(new_header_for_17, '17')}"
            )

        list_seqs_w_header = [
            x for x in list_seqs_w_header
            if str(x[0]).isdigit()
        ]

        list_seqs_w_header = sorted(
            list_seqs_w_header,
            key=lambda x: int(x[0])
        )

        time_offsets = self._get_full_time_offsets()

        # 先收集所有出现在train/test split里的样本
        list_dict_item = []

        for seq, path_header in list_seqs_w_header:
            list_labels = sorted(
                os.listdir(osp.join(path_header, seq, 'info_label')),
                key=self._label_sort_key
            )

            pose_file = osp.join(
                pose_root_path,
                'gt_{:02d}.txt'.format(int(seq))
            )

            pose_list = np.loadtxt(pose_file)
            N = pose_list.shape[0]

            pose_3x4 = pose_list.reshape(N, 3, 4)
            pose_4x4 = np.zeros((N, 4, 4), dtype=np.float64)
            pose_4x4[:, :3, :] = pose_3x4
            pose_4x4[:, 3, 3] = 1.0

            for frame_idx, label in enumerate(list_labels):
                # 如果该label不在train/test split文件中，跳过
                if label not in list_dict_split[int(seq)].keys():
                    continue

                # pose数量和label数量最好一致；如果不一致，直接跳过避免越界
                if frame_idx >= len(pose_4x4):
                    print(
                        f"[Warning] pose index out of range: seq={seq}, "
                        f"frame_idx={frame_idx}, pose_len={len(pose_4x4)}"
                    )
                    continue

                path_label_v1_0 = osp.join(
                    path_header,
                    seq,
                    'info_label',
                    label
                )

                path_label_v1_1 = osp.join(
                    f'/home/gwk/TMF-main/K-Radar-main-repo/tools/revise_label/kradar_revised_label_v1_1/{seq}_info_label_revised',
                    label
                )

                path_label_v2_0 = osp.join(
                    f'/home/gwk/TMF-main/K-Radar-main-repo/tools/revise_label/kradar_revised_label_v2_0',
                    'KRadar_refined_label_by_UWIPL',
                    seq,
                    label
                )

                path_label_v2_1 = osp.join(
                    f'/home/gwk/TMF-main/K-Radar-main-repo/tools/revise_label/kradar_revised_label_v2_1',
                    'KRadar_revised_visibility',
                    seq,
                    label
                )

                dict_item = dict(
                    meta=dict(
                        header=path_header,
                        seq=seq,
                        frame_idx=frame_idx,
                        label_file=label,

                        label_v1_0=path_label_v1_0,
                        label_v1_1=path_label_v1_1,
                        label_v2_0=path_label_v2_0,
                        label_v2_1=path_label_v2_1,

                        split=list_dict_split[int(seq)][label],
                        pose=pose_4x4[frame_idx],
                    ),
                )

                if self.load_label_in_advance:
                    dict_item = self.get_label(dict_item)
                else:
                    if self._should_use_multiframe('radar') or self._should_use_multiframe('lidar'):
                        dict_item = self.get_label(dict_item)

                list_dict_item.append(dict_item)

        if split == 'all':
            pass
        else:
            list_dict_item = list(
                filter(lambda item: item['meta']['split'] == split, list_dict_item)
            )

        if self.label.remove_0_obj:
            list_dict_item = list(
                filter(lambda item: item['meta']['num_obj'] > 0, list_dict_item)
            )

        list_dict_item = self._build_temporal_groups_after_split(
            list_dict_item,
            time_offsets
        )

        print(
            f"[KRadarDetection_v2_0_seq] split={split}, "
            f"num_samples={len(list_dict_item)}, "
            f"num_groups={len(np.unique(self.flag)) if hasattr(self, 'flag') else 0}"
        )

        return list_dict_item
    
    def get_label(self, dict_item):
        meta = dict_item['meta']
        temp_key = 'label_' + self.label_version
        path_label = meta[temp_key]
        ver = self.label_version

        f = open(path_label)
        lines = f.readlines()
        f.close()
        list_tuple_objs = []
        deg2rad = np.pi/180.
        
        header = (lines[0]).rstrip('\n')
        try:
            temp_idx, tstamp = header.split(', ')
        except:
            _, header_prime, line0 = header.split('*')
            header = '*' + header_prime
            temp_idx, tstamp = header.split(', ')
            lines.insert(1, '*'+line0)
            lines[0] = header
            
        rdr, ldr64, camf, ldr128, camr = temp_idx.split('=')[1].split('_')
        tstamp = tstamp.split('=')[1]
        dict_idx = dict(rdr=rdr, ldr64=ldr64, camf=camf,\
                        ldr128=ldr128, camr=camr, tstamp=tstamp)

        if ver == 'v1_0':
            for line in lines[1:]:
                list_vals = line.rstrip('\n').split(', ')
                if len(list_vals) != 11:
                    print('* split err in ', path_label)
                    continue
                idx_p = int(list_vals[1])
                idx_b4 = int(list_vals[2])
                cls_name = list_vals[3]
                x = float(list_vals[4]); y = float(list_vals[5]); z = float(list_vals[6])
                th = float(list_vals[7])*deg2rad
                l = 2*float(list_vals[8]); w = 2*float(list_vals[9]); h = 2*float(list_vals[10])
                list_tuple_objs.append((cls_name, (x, y, z, th, l, w, h), (idx_p, idx_b4), 'R'))

        elif ver == 'v1_1':
            for line in lines[1:]:
                list_vals = line.rstrip('\n').split(',')
                if len(list_vals) != 12:
                    print('* split err in ', path_label)
                    continue
                avail = (list_vals[1]).lstrip(' ').rstrip(' ')
                try:
                    idx_p = int(list_vals[2]); idx_b4 = int(list_vals[3])
                except:
                    print('* split err in ', path_label)
                    continue
                cls_name = (list_vals[4]).lstrip(' ').rstrip(' ')
                x = float(list_vals[5]); y = float(list_vals[6]); z = float(list_vals[7])
                th = float(list_vals[8])*deg2rad
                l = 2*float(list_vals[9]); w = 2*float(list_vals[10]); h = 2*float(list_vals[11])
                list_tuple_objs.append((cls_name, (x, y, z, th, l, w, h), (idx_p, idx_b4), avail))

        elif ver == 'v2_0':
            for line in lines[1:]:
                list_vals = line.rstrip('\n').split(', ')
                idx_p = int(list_vals[1])
                cls_name = (list_vals[2])
                x = float(list_vals[3]); y = float(list_vals[4]); z = float(list_vals[5])
                th = float(list_vals[6])*deg2rad
                l = 2*float(list_vals[7]); w = 2*float(list_vals[8]); h = 2*float(list_vals[9])
                list_tuple_objs.append((cls_name, (x, y, z, th, l, w, h), (idx_p), 'R'))

        elif ver == 'v2_1':
            for line in lines[1:]:
                list_vals = line.rstrip('\n').split(', ')
                avail = list_vals[1]
                idx_p = int(list_vals[2])
                cls_name = (list_vals[3])
                x = float(list_vals[4]); y = float(list_vals[5]); z = float(list_vals[6])
                th = float(list_vals[7])*deg2rad
                l = 2*float(list_vals[8]); w = 2*float(list_vals[9]); h = 2*float(list_vals[10])
                list_tuple_objs.append((cls_name, (x, y, z, th, l, w, h), (idx_p), avail))

        header = dict_item['meta']['header']
        seq = dict_item['meta']['seq']
        path_calib = osp.join(header, seq, 'info_calib', 'calib_radar_lidar.txt')
        dict_path = dict(
            calib = path_calib,
            ldr64 = osp.join(header, seq, 'os2-64', f'os2-64_{ldr64}.pcd'),
            desc = osp.join(header, seq, 'description.txt'),
        )

        onlyR = self.label.onlyR
        consider_cls = self.label.consider_cls
        if consider_cls | onlyR:
            list_temp = []
            for obj in list_tuple_objs:
                cls_name, _, _, avail = obj
                if consider_cls:
                    is_consider, _, _, _ = self.label[cls_name]
                    if not is_consider:
                        continue
                if onlyR:
                    if avail != 'R':
                        continue
                list_temp.append(obj)
            list_tuple_objs = list_temp

        dict_item['meta']['calib'] = self.get_calib_values(path_calib) if self.item.calib else None
        if self.label.calib:
            list_temp = []
            dx, dy, dz = dict_item['meta']['calib']
            for obj in list_tuple_objs:
                cls_name, (x, y, z, th, l, w, h), trk, avail = obj
                x = x + dx; y = y + dy; z = z + dz
                list_temp.append((cls_name, (x, y, z, th, l, w, h), trk, avail))
            list_tuple_objs = list_temp

        if self.label.consider_roi:
            x_min, y_min, z_min, x_max, y_max, z_max = self.roi.xyz
            check_azimuth_for_rdr = self.roi.check_azimuth_for_rdr
            azimuth_min, azimuth_max = self.roi.azimuth_deg
            rad2deg = 180./np.pi
            temp_list = []
            for obj in list_tuple_objs:
                cls_name, (x, y, z, th, l, w, h), trk, avail = obj
                azimuth = np.arctan2(y, x)*rad2deg
                if check_azimuth_for_rdr & ((azimuth < azimuth_min) | (azimuth > azimuth_max)):
                    continue
                if (x < x_min) | (x > x_max) | (y < y_min) | (y > y_max) | (z < z_min) | (z > z_max):
                    continue
                temp_list.append(obj)
            list_tuple_objs = temp_list

        num_obj = len(list_tuple_objs)

        dict_item['meta'].update(dict(
            path=dict_path, idx=dict_idx, label=list_tuple_objs, num_obj=num_obj))
        return dict_item
    
    def get_calib_values(self, path_calib):
        f = open(path_calib, 'r')
        lines = f.readlines()
        f.close()
        list_calib = list(map(lambda x: float(x), lines[1].split(',')))
        list_values = [list_calib[1], list_calib[2], self.calib['z_offset']]
        return list_values
    
    def sample_points(self, points):
        num_points = self.cfg.rdr_sparse['sample_points']
        if num_points == -1:
            return points
        if num_points < len(points):
            pts_depth = np.linalg.norm(points[:, 0:3], axis=1)
            pts_near_flag = pts_depth < 40.0
            far_idxs_choice = np.where(pts_near_flag == 0)[0]
            near_idxs = np.where(pts_near_flag == 1)[0]
            choice = []
            if num_points > len(far_idxs_choice):
                near_idxs_choice = np.random.choice(near_idxs, num_points - len(far_idxs_choice), replace=False)
                choice = np.concatenate((near_idxs_choice, far_idxs_choice), axis=0) \
                    if len(far_idxs_choice) > 0 else near_idxs_choice
            else:
                choice = np.arange(0, len(points), dtype=np.int32)
                choice = np.random.choice(choice, num_points, replace=False)
            np.random.shuffle(choice)
        else:
            choice = np.arange(0, len(points), dtype=np.int32)
            num_points -= len(points)
            while num_points > 0:
                extra_choice = np.random.choice(choice, min(num_points,len(points)), replace=False)
                num_points -= len(points)
                choice = np.concatenate((choice, extra_choice), axis=0)
            np.random.shuffle(choice)
        return points[choice]
    
    def get_description(self, dict_item):
        f = open(dict_item['meta']['path']['desc'])
        line = f.readline()
        road_type, capture_time, climate = line.split(',')
        dict_desc = {
            'capture_time': capture_time,
            'road_type': road_type,
            'climate': climate,
        }
        f.close()
        dict_item['meta']['desc'] = dict_desc
        
        return dict_item
    
    def seq_to_current(self, points, pose, pose_current):

        if np.allclose(pose, pose_current):
            return points
        
        T = np.linalg.inv(pose)
        T = pose_current @ T

        xyz = points[:, :3]
        ones = np.ones((xyz.shape[0], 1))
        xyz_hom = np.hstack((xyz, ones))
        xyz_transformed = (T @ xyz_hom.T).T[:, :3]

        new_points = points.copy()
        new_points[:, :3] = xyz_transformed

        return new_points
        
    def get_ldr64(self, dict_item):
        if self.ldr64.processed:
            pass
        else:
            pc_lidar_list = []
            pose_current = dict_item['meta']['pose']

            seq_meta_use, seq_rel_time_use = self._get_sensor_seq(dict_item, 'lidar')
            dict_item['ldr64_rel_time'] = seq_rel_time_use
            
            for meta_i, rel_t in zip(seq_meta_use, seq_rel_time_use):
                with open(meta_i['path']['ldr64'], 'r') as f:
                    lines = [line.rstrip('\n') for line in f][self.ldr64.skip_line:]
                    pc_lidar = [point.split() for point in lines]
                    f.close()
                pc_lidar = np.array(pc_lidar, dtype=float).reshape(-1, self.ldr64.n_attr)

                if self.ldr64.inside_ldr64:
                    pc_lidar = pc_lidar[np.where(
                        (pc_lidar[:, 0] > 0.01) | (pc_lidar[:, 0] < -0.01) |
                        (pc_lidar[:, 1] > 0.01) | (pc_lidar[:, 1] < -0.01))]
            
                if self.ldr64.calib:
                    n_pts, _ = pc_lidar.shape
                    calib_vals = np.array(dict_item['meta']['calib']).reshape(-1,3).repeat(n_pts, axis=0)
                    pc_lidar[:,:3] = pc_lidar[:,:3] + calib_vals
                
                pose = meta_i['pose']
                pc_lidar = self.seq_to_current(pc_lidar, pose, pose_current)

                rel_t = rel_t
                pc_lidar = self._append_time_feature(pc_lidar, rel_t, sensor_name='lidar')

                pc_lidar_list.append(pc_lidar)
            
        dict_item['ldr64'] = pc_lidar_list
        return dict_item

    def get_fog_ldr64(self, dict_item, delidar = False):
        if self.ldr64.processed:
            pass
        else:
            self.sim_info_path_list = [
                'fog_0.005','fog_0.010','fog_0.020','fog_0.030','fog_0.060','fog_0.100',
            ]
            pc_path = dict_item['meta']['path']['ldr64']
            aug = random.randint(0, 12)
            if aug < 6:
                pc_path = pc_path[:-4] + '_' + self.sim_info_path_list[aug] + '.npy'
                if os.path.exists(pc_path):
                    pc_lidar = np.load(pc_path)
                    de_pc_lidar = pc_lidar[pc_lidar[:,-1]!=1,:-1]
                    pc_lidar = pc_lidar[:,:-1]
                else:
                    pc_path = dict_item['meta']['path']['ldr64']
                    with open(pc_path, 'r') as f:
                        lines = [line.rstrip('\n') for line in f][self.ldr64.skip_line:]
                        pc_lidar = [point.split() for point in lines]
                        f.close()
                    pc_lidar = np.array(pc_lidar, dtype = float).reshape(-1, self.ldr64.n_attr)
                    de_pc_lidar = pc_lidar
            else:
                with open(pc_path, 'r') as f:
                    lines = [line.rstrip('\n') for line in f][self.ldr64.skip_line:]
                    pc_lidar = [point.split() for point in lines]
                    f.close()
                pc_lidar = np.array(pc_lidar, dtype = float).reshape(-1, self.ldr64.n_attr)
                de_pc_lidar = pc_lidar

            if self.ldr64.inside_ldr64:
                pc_lidar = pc_lidar[np.where(
                    (pc_lidar[:, 0] > 0.01) | (pc_lidar[:, 0] < -0.01) |
                    (pc_lidar[:, 1] > 0.01) | (pc_lidar[:, 1] < -0.01))]
            
            if self.ldr64.calib:
                n_pts, _ = pc_lidar.shape
                calib_vals = np.array(dict_item['meta']['calib']).reshape(-1,3).repeat(n_pts, axis=0)
                pc_lidar[:,:3] = pc_lidar[:,:3] + calib_vals

            if self.ldr64.inside_ldr64:
                de_pc_lidar = de_pc_lidar[np.where(
                    (de_pc_lidar[:, 0] > 0.01) | (de_pc_lidar[:, 0] < -0.01) |
                    (de_pc_lidar[:, 1] > 0.01) | (de_pc_lidar[:, 1] < -0.01))]
            
            if self.ldr64.calib:
                n_pts, _ = de_pc_lidar.shape
                calib_vals = np.array(dict_item['meta']['calib']).reshape(-1,3).repeat(n_pts, axis=0)
                de_pc_lidar[:,:3] = de_pc_lidar[:,:3] + calib_vals

        dict_item['ldr64'] = pc_lidar
        if delidar:
            dict_item['de_ldr64'] = de_pc_lidar
        return dict_item

    def get_ldr64_from_path(self, path_ldr64):
        with open(path_ldr64, 'r') as f:
            lines = [line.rstrip('\n') for line in f][self.ldr64.skip_line:]
            pc_lidar = [point.split() for point in lines]
            f.close()
        pc_lidar = np.array(pc_lidar, dtype = float).reshape(-1, self.ldr64.n_attr)

        if self.ldr64.inside_ldr64:
            pc_lidar = pc_lidar[np.where(
                (pc_lidar[:, 0] > 0.01) | (pc_lidar[:, 0] < -0.01) |
                (pc_lidar[:, 1] > 0.01) | (pc_lidar[:, 1] < -0.01))]
        
        if self.ldr64.calib:
            n_pts, _ = pc_lidar.shape
            calib_vals = np.array([-2.54,0.3,0.7]).reshape(-1,3).repeat(n_pts, axis=0)
            pc_lidar[:,:3] = pc_lidar[:,:3] + calib_vals

        return pc_lidar
    
    def get_rdr_sparse(self, dict_item):
        if self.rdr_sparse.processed:
            rdr_sparse_list = []
            pose_current = dict_item['meta']['pose']
            dir_rdr_sparse = self.rdr_sparse.dir

            seq_meta_use, seq_rel_time_use = self._get_sensor_seq(dict_item, 'radar')
            dict_item['rdr_sparse_rel_time'] = seq_rel_time_use
            
            for meta_i, rel_t in zip(seq_meta_use, seq_rel_time_use):
                seq = meta_i['seq']
                rdr_idx = meta_i['idx']['rdr']
                path_rdr_sparse = osp.join(dir_rdr_sparse, seq, f'sprdr_{rdr_idx}.npy')
                rdr_sparse = np.load(path_rdr_sparse)
                
                pose = meta_i['pose']
                rdr_sparse = self.seq_to_current(rdr_sparse, pose, pose_current)

                rdr_sparse = self._append_time_feature(rdr_sparse, rel_t, sensor_name='radar')
                rdr_sparse_list.append(rdr_sparse)
    
        else:
            pass
        dict_item['rdr_sparse'] = rdr_sparse_list
        
        return dict_item
    
    def filter_roi(self, dict_item):
        x_min, y_min, z_min, x_max, y_max, z_max = self.roi.xyz
        list_keys = self.roi.keys
        for temp_key in list_keys:
            if temp_key in ['rdr_sparse', 'ldr64']:
                temp_data_list = dict_item[temp_key]
                for i, temp_data in enumerate(temp_data_list):
                    temp_data = temp_data[np.where(
                        (temp_data[:, 0] > x_min) & (temp_data[:, 0] < x_max) &
                        (temp_data[:, 1] > y_min) & (temp_data[:, 1] < y_max) &
                        (temp_data[:, 2] > z_min) & (temp_data[:, 2] < z_max))]
                    temp_data_list[i] = temp_data
                    
                dict_item[temp_key] = temp_data_list
        
        return dict_item

    def __len__(self):
        return len(self.list_dict_item)
    
    def __getitem__(self, idx):
        dict_item = copy.deepcopy(self.list_dict_item[idx])
        dict_item = self.get_label(dict_item) if not self.load_label_in_advance else dict_item
        
        dict_item = self.get_ldr64(dict_item) if self.item['ldr64'] else dict_item
        dict_item = self.get_rdr_sparse(dict_item) if self.item['rdr_sparse'] else dict_item
        dict_item = self.filter_roi(dict_item) if self.roi.filter else dict_item

        if self.item['rdr_sparse']:
            if 'sample_points' in self.cfg.rdr_sparse.keys():
                cur_idx = dict_item['rdr_sparse_rel_time'].index(0)
                cur_rdr = dict_item['rdr_sparse'][cur_idx]
                for i, rdr_sparse in enumerate(dict_item['rdr_sparse']):
                    if rdr_sparse.shape[0] == 0:
                        rdr_sparse = cur_rdr
                    dict_item['rdr_sparse'][i] = self.sample_points(rdr_sparse)

        dict_item['ldr64'] = np.concatenate(dict_item['ldr64'], axis=0)
        dict_item['rdr_sparse'] = np.concatenate(dict_item['rdr_sparse'], axis=0)
                
        dict_item = self.get_description(dict_item)
    
        return dict_item
    
    ### Vis ###
    def create_cylinder_mesh(self, radius, p0, p1, color=[1, 0, 0]):
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=np.linalg.norm(np.array(p1)-np.array(p0)))
        cylinder.paint_uniform_color(color)
        frame = np.array(p1) - np.array(p0)
        frame /= np.linalg.norm(frame)
        R = o3d.geometry.get_rotation_matrix_from_xyz((np.arccos(frame[2]), np.arctan2(-frame[0], frame[1]), 0))
        cylinder.rotate(R, center=[0, 0, 0])
        cylinder.translate((np.array(p0) + np.array(p1)) / 2)
        return cylinder
    
    def draw_3d_box_in_cylinder(self, vis, center, theta, l, w, h, color=[1, 0, 0], radius=0.1, in_cylinder=True):
        R = np.array([[np.cos(theta), -np.sin(theta), 0],
                    [np.sin(theta),  np.cos(theta), 0],
                    [0,              0,             1]])
        corners = np.array([[l/2, w/2, h/2], [l/2, w/2, -h/2], [l/2, -w/2, h/2], [l/2, -w/2, -h/2],
                            [-l/2, w/2, h/2], [-l/2, w/2, -h/2], [-l/2, -w/2, h/2], [-l/2, -w/2, -h/2]])
        corners_rotated = np.dot(corners, R.T) + center
        lines = [[0, 1], [0, 2], [1, 3], [2, 3], [4, 5], [4, 6], [5, 7], [6, 7],
                [0, 4], [1, 5], [2, 6], [3, 7]]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(corners_rotated)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector([color for i in range(len(lines))])
        if in_cylinder:
            for line in lines:
                cylinder = self.create_cylinder_mesh(radius, corners_rotated[line[0]], corners_rotated[line[1]], color)
                vis.add_geometry(cylinder)
        else:
            vis.add_geometry(line_set)

    def create_sphere(self, radius=0.2, resolution=30, rgb=[0., 0., 0.], center=[0., 0., 0.]):
        mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(radius, resolution)
        color = np.array(rgb)
        mesh_sphere.vertex_colors = o3d.utility.Vector3dVector([color for _ in range(len(mesh_sphere.vertices))])
        x, y, z = center
        transform = np.identity(4)
        transform[0, 3] = x
        transform[1, 3] = y
        transform[2, 3] = z
        mesh_sphere.transform(transform)
        return mesh_sphere
    
    def vis_in_open3d(self, dict_item, vis_list=['rdr_sparse', 'ldr64', 'label']):
        vis = o3d.visualization.Visualizer()
        vis.create_window()
        
        if 'ldr64' in vis_list:
            pc_lidar = dict_item['ldr64']
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pc_lidar[:,:3])
            vis.add_geometry(pcd)

        if 'rdr_sparse' in vis_list:
            rdr_sparse = dict_item['rdr_sparse']
            pcd_rdr = o3d.geometry.PointCloud()
            pcd_rdr.points = o3d.utility.Vector3dVector(rdr_sparse[:,:3])
            pcd_rdr.paint_uniform_color([0.,0.,0.])
            vis.add_geometry(pcd_rdr)
        
        if 'label' in vis_list:
            label = dict_item['meta']['label']
            for obj in label:
                cls_name, (x, y, z, th, l, w, h), trk, avail = obj
                consider, logit_idx, rgb, bgr = self.label[cls_name]
                if consider:
                    self.draw_3d_box_in_cylinder(vis, (x, y, z), th, l, w, h, color=rgb, radius=0.05)
            vis.run()
            vis.destroy_window()
    ### Vis ###

    ### Distribution ###
    def get_distribution_of_label(self, consider_avail=True):
        dict_label = self.label.copy()
        dict_label.pop('calib')
        dict_label.pop('onlyR')
        dict_label.pop('Label')
        dict_label.pop('consider_cls')
        dict_label.pop('consider_roi')
        dict_label.pop('remove_0_obj')
        
        dict_for_dist = dict()
        dict_for_value = dict()
        for obj_name in dict_label.keys():
            dict_for_dist[obj_name] = 0
            dict_for_value[obj_name] = [0., 0., 0.]
        
        if consider_avail:
            dict_avail = dict()
            list_avails = ['R', 'L', 'L1']
            for avail in list_avails:
                dict_temp = dict()
                for obj_name in dict_label.keys():
                    dict_temp[obj_name] = 0
                dict_avail[avail] = dict_temp

        for dict_item in tqdm(self.list_dict_item):
            dict_item = self.get_label(dict_item)
            for obj in dict_item['meta']['label']:
                cls_name, (x, y, z, th, l, w, h), trk, avail = obj
                dict_for_dist[cls_name] += 1
                dict_for_value[cls_name][0] += l
                dict_for_value[cls_name][1] += w
                dict_for_value[cls_name][2] += h
                try:
                    if consider_avail:
                        dict_avail[avail][cls_name] += 1
                except:
                    print(dict_item['meta']['label_v2_1'])

        for obj_name in dict_for_dist.keys():
            n_obj = dict_for_dist[obj_name]
            l, w, h = dict_for_value[obj_name]
            print('* # of ', obj_name, ': ', n_obj)
            divider = np.maximum(n_obj, 1)
            print('* lwh of ', obj_name, ': ', l/divider, ', ', w/divider, ', ', h/divider)
        
        if consider_avail:
            for avail in list_avails:
                print('-'*30, avail, '-'*30)
                for obj_name in dict_avail[avail].keys():
                    print('* # of ', obj_name, ': ', dict_avail[avail][obj_name])
    ### Distribution ###

    def collate_fn(self, list_batch):
        if None in list_batch:
            print('* Exception error (Dataset): collate fn 0')
            return None
        
        if self.collate_ver == 'v1_0':
            dict_batch = dict()
            
            list_keys = list_batch[0].keys()
            for k in list_keys:
                dict_batch[k] = []
            dict_batch['label'] = []
            dict_batch['num_objs'] = []

            for batch_idx, dict_item in enumerate(list_batch):
                for k, v in dict_item.items():
                    if k == 'meta':
                        dict_batch['meta'].append(v)
                        list_objs = []

                        for tuple_obj in dict_item['meta']['label']:
                            cls_name, vals, trk_id, _ = tuple_obj
                            _, logit_idx, _, _ = self.label[cls_name]
                            list_objs.append((cls_name, logit_idx, vals, trk_id))
                        dict_batch['label'].append(list_objs)
                        dict_batch['num_objs'].append(dict_item['meta']['num_obj'])
                    elif k in ['rdr_sparse', 'ldr64']:
                        dict_batch[k].append(torch.from_numpy(dict_item[k]).float())
                    elif k in ['seq_meta', 'seq_rel_time', 'ldr64_rel_time', 'rdr_sparse_rel_time']:
                        dict_batch[k].append(v)
            dict_batch['batch_size'] = batch_idx+1

            for k in list_keys:
                if k in ['rdr_sparse', 'ldr64']:
                    batch_indices = []
                    for batch_idx, pc in enumerate(dict_batch[k]):
                        batch_indices.append(torch.full((len(pc),), batch_idx))
                    
                    dict_batch[k] = torch.cat(dict_batch[k], dim=0)
                    dict_batch['batch_indices_'+k] = torch.cat(batch_indices)
        
        elif self.collate_ver == 'v2_0':
            dict_batch = dict()
            
            list_keys = list_batch[0].keys()
            for k in list_keys:
                dict_batch[k] = []
            dict_batch['label'] = []
            dict_batch['num_objs'] = []
            dict_batch['gt_boxes'] = []

            max_objs = 0
            for batch_idx, dict_item in enumerate(list_batch):
                for k, v in dict_item.items():
                    if k == 'meta':
                        dict_batch['meta'].append(v)
                        list_objs = []
                        list_gt_boxes = []
                        for tuple_obj in dict_item['meta']['label']:
                            cls_name, vals, trk_id, _ = tuple_obj
                            _, logit_idx, _, _ = self.label[cls_name]
                            list_objs.append((cls_name, logit_idx, vals, trk_id))
                            x, y, z, th, l, w, h = vals
                            list_gt_boxes.append([x, y, z, l, w, h, th, logit_idx])
                        dict_batch['label'].append(list_objs)
                        dict_batch['num_objs'].append(dict_item['meta']['num_obj'])
                        dict_batch['gt_boxes'].append(list_gt_boxes)
                        max_objs = max(max_objs, dict_item['meta']['num_obj'])
                    elif k in ['rdr_sparse', 'ldr64', 'de_ldr64']:
                        dict_batch[k].append(torch.from_numpy(dict_item[k]).float())
                    elif k in ['seq_meta', 'seq_rel_time', 'ldr64_rel_time', 'rdr_sparse_rel_time']:
                        dict_batch[k].append(v)
            dict_batch['batch_size'] = batch_idx+1

            batch_size = dict_batch['batch_size']
            gt_boxes = np.zeros((batch_size, max_objs, 8))
            for batch_idx in range(batch_size):
                gt_box = np.array(dict_batch['gt_boxes'][batch_idx])
                gt_boxes[batch_idx,:dict_batch['num_objs'][batch_idx],:] = gt_box
            dict_batch['gt_boxes'] = torch.tensor(gt_boxes, dtype=torch.float32)

            for k in list_keys:
                if k in ['rdr_sparse', 'ldr64', 'de_ldr64']:
                    batch_indices = []
                    for batch_idx, pc in enumerate(dict_batch[k]):
                        batch_indices.append(torch.full((len(pc),), batch_idx))
                    
                    dict_batch[k] = torch.cat(dict_batch[k], dim=0)
                    dict_batch['batch_indices_'+k] = torch.cat(batch_indices)

        return dict_batch


if __name__ == '__main__':
    kradar_detection = KRadarDetection_v2_0_seq(split='train')
    print(len(kradar_detection))
    sample = kradar_detection[0]

    print('num groups =', len(np.unique(kradar_detection.flag)))

    for i in range(len(kradar_detection)):
        m = kradar_detection.list_dict_item[i]['meta']
        print(
            i,
            'seq=', m['seq'],
            'frame_idx=', m['frame_idx'],
            'label=', m['label_file'],
            'split=', m['split'],
            'group=', m['sequence_group_idx'],
            'start=', m['start_of_sequence'],
            'rel_time=', m['seq_rel_time'],
        )