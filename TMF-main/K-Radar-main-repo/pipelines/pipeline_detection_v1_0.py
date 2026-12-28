'''
* Copyright (c) AVELab, KAIST. All rights reserved.
* author: Donghee Paek, AVELab, KAIST
* e-mail: donghee.paek@kaist.ac.kr
'''

import torch
import numpy as np
import open3d as o3d
import os
import csv
import json
from datetime import datetime
from tqdm import tqdm
import shutil
from torch.utils.data import Subset
import pickle
# Ingnore numba warning
from numba.core.errors import NumbaWarning
import warnings
import logging
warnings.simplefilter('ignore', category=NumbaWarning)
warnings.filterwarnings("ignore")
import os
import torch
from .vis import save_frame_vis



from torch.utils.tensorboard import SummaryWriter

from utils.util_pipeline import *
from utils.util_point_cloud import *
from utils.util_config import cfg, cfg_from_yaml_file

from utils.util_point_cloud import Object3D
import utils.kitti_eval.kitti_common as kitti
from utils.kitti_eval.eval import get_official_eval_result
from utils.kitti_eval.eval_revised import get_official_eval_result_revised
from utils.util_optim import clip_grad_norm_
from utils.util_lidar_bev_stats import stats_config, write_lidar_bev_report

from torch.utils.data import Sampler
import random
import copy


class KRadarSequenceBatchSampler(Sampler):

    def __init__(
        self,
        dataset,
        batch_size,
        world_size=1,
        rank=0,
        seed=0,
    ):
        self.dataset = dataset
        self.flag = dataset.flag

        self.batch_size = batch_size
        self.world_size = world_size
        self.rank = rank
        self.seed = seed

        self.global_batch_size = batch_size * world_size

        self.group_ids = sorted(np.unique(self.flag).tolist())
        self.groups_num = len(self.group_ids)

        assert self.groups_num >= self.global_batch_size, (
            f"groups_num={self.groups_num} must >= "
            f"global_batch_size={self.global_batch_size}"
        )

        self.group_to_indices = {
            gid: np.where(self.flag == gid)[0].tolist()
            for gid in self.group_ids
        }

        self.epoch = 0

        # 这里仍然按原逻辑定义一个epoch长度，等价于drop_last。
        self.num_batches = len(dataset) // self.global_batch_size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        group_queue = self.group_ids.copy()
        rng.shuffle(group_queue)

        buffers = [[] for _ in range(self.global_batch_size)]
        buffer_gids = [None for _ in range(self.global_batch_size)]
        active_gids = set()

        def pop_new_group():
            nonlocal group_queue

            # 只从非active group中选择，避免一个group同时进入多个slot
            while True:
                if len(group_queue) == 0:
                    group_queue = [
                        gid for gid in self.group_ids
                        if gid not in active_gids
                    ]
                    rng.shuffle(group_queue)

                if len(group_queue) == 0:
                    # 理论上只会在所有group都active时发生。
                    # 这种情况说明groups_num太接近global_batch_size且group长度极不均衡。
                    raise RuntimeError(
                        "No available inactive group to sample. "
                        "Please reduce global batch size or increase number of groups."
                    )

                gid = group_queue.pop(0)

                if gid not in active_gids:
                    return gid

        for _ in range(self.num_batches):
            global_batch = []

            for slot in range(self.global_batch_size):
                if len(buffers[slot]) == 0:
                    # 当前slot旧group结束，释放active状态
                    old_gid = buffer_gids[slot]
                    if old_gid is not None and old_gid in active_gids:
                        active_gids.remove(old_gid)

                    gid = pop_new_group()

                    buffers[slot] = copy.deepcopy(self.group_to_indices[gid])
                    buffer_gids[slot] = gid
                    active_gids.add(gid)

                global_batch.append(buffers[slot].pop(0))

            start = self.rank * self.batch_size
            end = start + self.batch_size

            yield global_batch[start:end]

    def __len__(self):
        return self.num_batches


class KRadarSequenceEvalSampler(Sampler):

    def __init__(
        self,
        dataset,
        world_size=1,
        rank=0,
    ):
        self.dataset = dataset
        self.flag = dataset.flag
        self.world_size = world_size
        self.rank = rank

        self.group_ids = sorted(np.unique(self.flag).tolist())

        self.group_to_indices = {
            gid: np.where(self.flag == gid)[0].tolist()
            for gid in self.group_ids
        }

        # 每个rank拿完整group，不能把一个group拆给多个rank
        self.rank_group_ids = self.group_ids[rank::world_size]

        self.indices = []
        for gid in self.rank_group_ids:
            self.indices.extend(self.group_to_indices[gid])

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)




class PipelineDetection_v1_0():
    def __init__(self, path_cfg=None, mode='train', rank = 0, tag = 'default'):
        '''
        * mode in ['train', 'test', 'vis']
        *   'train' denotes both train & test
        *   'test'  denotes mode for inference
        '''
        self.cfg = cfg_from_yaml_file(path_cfg, cfg)
        self.mode = mode
        self.tag = tag
        self.is_logging = False
        self.update_cfg_regarding_mode()
        self.rank = rank
        self.dist = rank != -1
        if not self.dist:
            self.rank = 0
        if self.cfg.GENERAL.SEED is not None:
            try:
                set_random_seed(cfg.GENERAL.SEED, cfg.GENERAL.IS_CUDA_SEED, cfg.GENERAL.IS_DETERMINISTIC)
            except:
                print('* Exception error: check cfg.GENERAL for seed')
                set_random_seed(cfg.GENERAL.SEED)
        if self.rank == 0:
            print('* K-Radar dataset is being loaded.')
        self.dataset_train = build_dataset(self, split='train') if self.mode == 'train' else None
        self.dataset_test = build_dataset(self, split='test')
        
        if self.dist:
            if mode == 'train':
                self.train_sampler = None
                self.test_sampler = None
            else:
                self.test_sampler = None
        else:
            if mode == 'train':
                self.train_sampler = None
            self.test_sampler = None

        if self.rank == 0:
            print('* The dataset is loaded.')
        if mode == 'train': # for setting scheduler
            self.cfg.DATASET.NUM = len(self.dataset_train)
        elif mode in ['test', 'vis']:
            self.cfg.DATASET.NUM = len(self.dataset_test)
        
        if self.rank == 0:
            print('* NUM done.')
        self.network = build_network(self).cuda()
        if self.rank == 0:
            print('* network done.')
        self.optimizer = build_optimizer(self, self.network)
        if self.rank == 0:
            print('* optimizer done.')
        self.scheduler = build_scheduler(self, self.optimizer)
        if self.rank == 0:
            print('* scheduler done.')
        self.epoch_start = 0

        str_exp = self.mode + '_' + self.tag
        self.path_log = os.path.join(
            self.cfg.GENERAL.LOGGING.PATH_LOGGING,
            self.cfg.GENERAL.NAME,
            str_exp
        )

        if self.cfg.GENERAL.LOGGING.IS_LOGGING and self.rank == 0:
            self.set_logging(path_cfg)

        if self.dist and torch.distributed.is_available() and torch.distributed.is_initialized():
            obj_list = [self.path_log]
            torch.distributed.broadcast_object_list(obj_list, src=0)
            self.path_log = obj_list[0]

        # Validation
        if self.cfg.VAL.IS_VALIDATE or mode != 'train':
            self.set_validate()
        else:
            self.is_validate = False
        
        if self.cfg.GENERAL.RESUME.IS_RESUME:
            self.resume_network()

        self.cfg_dataset_ver2 = self.cfg.get('cfg_dataset_ver2', False)
        self.get_loss_from = self.cfg.get('get_loss_from', 'head')
        self.optim_fastai = True \
            if self.cfg.OPTIMIZER.NAME in ['adam_onecycle', 'adam_cosineanneal'] else False
        self.grad_norm_clip = self.cfg.OPTIMIZER.get('GRAD_NORM_CLIP', -1)

    def update_cfg_regarding_mode(self):
        '''
        * You don't have to update values in cfg changed in dataset
        * They are related in pointer
        * e.g., check print(self.cfg.DATASET.CLASS_INFO.NUM_CLS) after dataset initialization
        '''
        if self.mode == 'train':
            pass
        elif self.mode == 'test':
            pass
        elif self.mode == 'vis':
            self.cfg.GET_ITEM = {
                'rdr_sparse_cube'   : True,
                'rdr_tesseract'     : False,
                'rdr_cube'          : True,
                'rdr_cube_doppler'  : False,
                'ldr_pc_64'         : True,
                'cam_front_img'     : True,
            }
        else:
            print('* Exception error (Pipeline): check modify_cfg')
        return

    def set_validate(self):
        self.is_validate = True
        self.is_consider_subset = self.cfg.VAL.IS_CONSIDER_VAL_SUBSET
        self.val_per_epoch_subset = self.cfg.VAL.VAL_PER_EPOCH_SUBSET
        self.val_num_subset = self.cfg.VAL.NUM_SUBSET
        self.val_per_epoch_full = self.cfg.VAL.VAL_PER_EPOCH_FULL

        self.val_keyword = self.cfg.VAL.CLASS_VAL_KEYWORD # for kitti_eval
        list_val_keyword_keys = list(self.val_keyword.keys()) # same order as VAL.CLASS_VAL_KEYWORD.keys()
        self.list_val_care_idx = []

        for cls_name in self.cfg.VAL.LIST_CARE_VAL:
            idx_val_cls = list_val_keyword_keys.index(cls_name)
            self.list_val_care_idx.append(idx_val_cls)
        # print(self.list_val_care_idx)

        if self.cfg.VAL.REGARDING == 'anchor':
            self.val_regarding = 0 # anchor
            self.list_val_conf_thr = self.cfg.VAL.LIST_VAL_CONF_THR
        else:
            print('* Exception error: check VAL.REGARDING')


    def set_vis(self):
        if self.cfg_dataset_ver2:
            pass # TODO
        else:
            self.dict_cls_name_to_id = self.cfg.DATASET.CLASS_INFO.CLASS_ID
            self.dict_cls_id_to_name = dict()
            for k, v in self.dict_cls_name_to_id.items():
                if v != -1:
                    self.dict_cls_id_to_name[v] = k
            self.dict_cls_name_to_bgr = self.cfg.VIS.CLASS_BGR
            self.dict_cls_name_to_rgb = self.cfg.VIS.CLASS_RGB
    
    def show_pline_description(self):
        print('* newtork (description start) -------')
        print(self.network)
        print('* newtork (description end) ---------')
        print('* optimizer (description start) -----')
        print(self.optimizer)
        print('* optimizer (description end) -------')
        print(f'* mode = {self.mode}')
        len_data = self.cfg.DATASET.NUM
        print(f'* dataset length = {len_data}')

    def backup_test_code(self, path_cfg):
        if self.rank != 0 or self.mode != 'test':
            return

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        save_root = os.path.join(self.path_log, 'models', 'code_snapshot')
        os.makedirs(save_root, exist_ok=True)

        ignore = shutil.ignore_patterns(
            '__pycache__',
            '*.pyc',
            '*.pyo',
            '.git',
            'logs',
            'figures',
            '*.pt',
            '*.pth',
            '*.bin',
            '*.npy',
            '*.npz',
            '*.so',
            '*.o',
            'build',
            '.ninja*',
        )

        copied_files = []
        for file_name in ['main_cond_0.py', 'main_train_0.py', 'main_test_0.py']:
            src = os.path.join(repo_root, file_name)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(save_root, file_name))
                copied_files.append(file_name)

        if path_cfg is not None and os.path.exists(path_cfg):
            cfg_name = os.path.basename(path_cfg)
            shutil.copy2(path_cfg, os.path.join(save_root, cfg_name))
            copied_files.append(cfg_name)

        copied_dirs = []
        for dir_name in ['configs', 'models', 'pipelines', 'utils']:
            src = os.path.join(repo_root, dir_name)
            dst = os.path.join(save_root, dir_name)
            if not os.path.exists(src):
                continue
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst, ignore=ignore)
            copied_dirs.append(dir_name)

        info_path = os.path.join(save_root, 'snapshot_info.txt')
        with open(info_path, 'w') as f:
            f.write(f'mode: {self.mode}\n')
            f.write(f'tag: {self.tag}\n')
            f.write(f'path_log: {self.path_log}\n')
            f.write(f'path_cfg: {path_cfg}\n')
            f.write(f'repo_root: {repo_root}\n')
            f.write('copied_files: ' + ', '.join(copied_files) + '\n')
            f.write('copied_dirs: ' + ', '.join(copied_dirs) + '\n')

        print(f'* Test code snapshot saved to {save_root}')
    
    def set_logging(self, path_cfg, is_print_where=True):
        self.is_logging = True
        str_local_time = get_local_time_str()
        str_exp = self.mode +'_'+ self.tag
        self.path_log = os.path.join(self.cfg.GENERAL.LOGGING.PATH_LOGGING, self.cfg.GENERAL.NAME, str_exp)
        if is_print_where:
            print(f'* Start logging in {str_exp}')
        if not (os.path.exists(self.path_log)):
            os.makedirs(self.path_log)
        else:
            str_exp = self.mode +'_'+ self.tag + str_local_time
            self.path_log = os.path.join(self.cfg.GENERAL.LOGGING.PATH_LOGGING, self.cfg.GENERAL.NAME, str_exp)
            os.makedirs(self.path_log)

        self.log_train_iter = SummaryWriter(os.path.join(self.path_log, 'train_iter'), comment='iteration')
        self.log_train_epoch = SummaryWriter(os.path.join(self.path_log, 'train_epoch'), comment='epoch')
        self.log_test = SummaryWriter(os.path.join(self.path_log, 'test'), comment='test')
        self.log_iter_start = None

        self.is_save_model = self.cfg.GENERAL.LOGGING.IS_SAVE_MODEL
        try:
            self.interval_epoch_model = self.cfg.GENERAL.LOGGING.INTERVAL_EPOCH_MODEL
            self.interval_epoch_util = self.cfg.GENERAL.LOGGING.INTERVAL_EPOCH_UTIL
        except:
            self.interval_epoch_model = 1
            self.interval_epoch_util = 5
            print('* Exception error (Pipeline): check LOGGING.INTERVAL_EPOCH_MODEL/UTIL')
        if self.is_save_model:
            os.makedirs(os.path.join(self.path_log, 'models'))
            os.makedirs(os.path.join(self.path_log, 'utils'))

        # cfg backup (same files, just for identification)
        name_file_origin = path_cfg.split('/')[-1] # original cfg file name
        name_file_cfg = 'config.yml'
        shutil.copy2(path_cfg, os.path.join(self.path_log, name_file_origin))
        shutil.copy2(path_cfg, os.path.join(self.path_log, name_file_cfg))

        self.backup_test_code(path_cfg)

    def resume_network(self):
        path_exp = self.cfg.GENERAL.RESUME.PATH_EXP
        path_state_dict = os.path.join(path_exp, 'utils')
        epoch = self.cfg.GENERAL.RESUME.START_EP
        list_epochs = sorted(list(map(lambda x: int(x.split('.')[0].split('_')[1]), os.listdir(path_state_dict))))
        epoch = list_epochs[-1] if epoch is None else epoch

        path_state_dict = os.path.join(path_state_dict, f'util_{epoch}.pt')
        print('* Start resume, path_state_dict =  ', path_state_dict)
        state_dict = torch.load(path_state_dict, map_location='cpu')

        try:
            self.epoch_start = epoch + 1
            self.network.load_state_dict(state_dict['model_state_dict'])
            self.optimizer.load_state_dict(state_dict['optimizer_state_dict'])
            self.log_iter_start = state_dict['idx_log_iter']
            print(f'* Network & Optimizer are loaded / Resume epoch is {epoch} / Start from {self.epoch_start} ...')
        except:
            print('* Exception error (Pipeline): check resume network')
            exit()

        if ('scheduler_state_dict' in state_dict.keys()) and (not (self.scheduler is None)):
            self.scheduler.load_state_dict(state_dict['scheduler_state_dict'])
            print('* Scheduler is loaded')
        else:
            print('* Scheduler is started from vanilla')

        list_copy_dirs = ['train_epoch', 'train_iter', 'test', 'test_kitti']
        if (self.cfg.GENERAL.RESUME.IS_COPY_LOGS) and (self.is_logging):
            for copy_dir in list_copy_dirs:
                shutil.copytree(os.path.join(path_exp, copy_dir), \
                    os.path.join(self.path_log, copy_dir), dirs_exist_ok=True)

        return

    def _write_weather_lidar_occ_epoch_stats(self, epoch, rows):
        if self.dist:
            gathered_rows = [None for _ in range(torch.distributed.get_world_size())]
            torch.distributed.all_gather_object(gathered_rows, rows)
            if self.rank != 0:
                return
            rows = []
            for rank_rows in gathered_rows:
                if rank_rows:
                    rows.extend(rank_rows)

        if self.rank != 0 or not rows:
            return

        out_dir = os.path.join(self.path_log, 'weather_lidar_occupancy')
        os.makedirs(out_dir, exist_ok=True)

        for row in rows:
            row['epoch'] = epoch

        id_keys = ['epoch', 'sample_index', 'seq', 'frame_idx', 'label_file', 'weather']
        metric_keys = sorted({
            key
            for row in rows
            for key in row.keys()
            if key.startswith('raw_')
        })
        fieldnames = id_keys + metric_keys
        raw_path = os.path.join(out_dir, f'epoch_{epoch}_frame_stats.csv')
        with open(raw_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, '') for key in fieldnames})

        summary = {}

        def add_summary(weather, row):
            item = summary.setdefault(weather, {'sample_count': 0, '_sum': {}})
            item['sample_count'] += 1
            for key in metric_keys:
                value = row.get(key, None)
                if value == '' or value is None:
                    continue
                item['_sum'][key] = item['_sum'].get(key, 0.0) + float(value)

        for row in rows:
            weather = row.get('weather', 'unknown') or 'unknown'
            add_summary('all', row)
            add_summary(weather, row)
            if weather != 'normal':
                add_summary('unnormal', row)

        final_summary = {}
        for weather, item in summary.items():
            count = max(int(item['sample_count']), 1)
            final_summary[weather] = {'sample_count': int(item['sample_count'])}
            for key, value in item['_sum'].items():
                final_summary[weather][key] = value / count

        summary_keys = ['weather', 'sample_count'] + metric_keys
        summary_csv_path = os.path.join(out_dir, f'epoch_{epoch}_summary_by_weather.csv')
        with open(summary_csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=summary_keys)
            writer.writeheader()
            for weather in sorted(final_summary.keys()):
                item = final_summary[weather]
                row = {'weather': weather, 'sample_count': item['sample_count']}
                for key in metric_keys:
                    row[key] = item.get(key, '')
                writer.writerow(row)

        summary_json_path = os.path.join(out_dir, f'epoch_{epoch}_summary_by_weather.json')
        with open(summary_json_path, 'w') as f:
            json.dump(final_summary, f, indent=2, sort_keys=True)

        print(f'* Weather LiDAR/Radar occupancy frame stats saved: {raw_path}')
        print(f'* Weather LiDAR/Radar occupancy summary saved: {summary_csv_path}')

    def train_network(self, is_shuffle=True):

        self.network.train()
        if self.dist:
            self.network=torch.nn.parallel.DistributedDataParallel(self.network, device_ids=[self.rank % torch.cuda.device_count()])

            world_size = torch.distributed.get_world_size()
            total_batch_size = self.cfg.OPTIMIZER.BATCH_SIZE
            assert total_batch_size % world_size == 0, \
                f"Total batch size {total_batch_size} must be divisible by world_size {world_size}"
            batch_size_per_gpu = total_batch_size // world_size

            train_batch_sampler = KRadarSequenceBatchSampler(
                dataset=self.dataset_train,
                batch_size=batch_size_per_gpu,
                world_size=world_size,
                rank=self.rank,
                seed=self.cfg.GENERAL.SEED if self.cfg.GENERAL.SEED is not None else 0,
            )

            data_loader_train = torch.utils.data.DataLoader(
                self.dataset_train,
                batch_sampler=train_batch_sampler,
                collate_fn=self.dataset_train.collate_fn,
                num_workers=self.cfg.OPTIMIZER.NUM_WORKERS,
            )
        else:
            train_batch_sampler = KRadarSequenceBatchSampler(
                dataset=self.dataset_train,
                batch_size=self.cfg.OPTIMIZER.BATCH_SIZE,
                world_size=1,
                rank=0,
                seed=self.cfg.GENERAL.SEED if self.cfg.GENERAL.SEED is not None else 0,
            )

            data_loader_train = torch.utils.data.DataLoader(
                self.dataset_train,
                batch_sampler=train_batch_sampler,
                collate_fn=self.dataset_train.collate_fn,
                num_workers=self.cfg.OPTIMIZER.NUM_WORKERS,
            )

        epoch_start = self.epoch_start
        epoch_end = self.cfg.OPTIMIZER.MAX_EPOCH

        if self.is_logging:
            idx_log_iter = 0 if self.log_iter_start is None else self.log_iter_start

        if self.optim_fastai:
            accumulated_iter = 0
            cfg_optim = self.cfg.OPTIMIZER
            use_amp = cfg_optim.get('USE_AMP', False)
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp, init_scale=cfg_optim.get('LOSS_SCALE_FP16', 2.0**16))

        for epoch in range(epoch_start, epoch_end):
            torch.cuda.empty_cache()

            # sequence sampler每个epoch只打乱group顺序，不打乱group内部帧顺序
            if hasattr(train_batch_sampler, 'set_epoch'):
                train_batch_sampler.set_epoch(epoch + 10086)

            net_for_reset = self.network.module if self.dist else self.network
            if hasattr(net_for_reset, 'reset_history'):
                net_for_reset.reset_history()

            if self.rank==0:
                print(f'* Training epoch = {epoch}/{epoch_end-1}')
            if self.rank==0 and self.is_logging :
                print(f'* Logging path = {self.path_log}')
            
            self.network.train()
            self.network.training = True
            
            avg_loss = []
            collect_weather_lidar_occ = (epoch == epoch_start)
            weather_lidar_occ_rows = []

            pbar = tqdm(data_loader_train, disable=(self.rank != 0))

            for idx_iter, dict_datum in enumerate(pbar):
                # # 可选debug：先看前几个iter是否连续
                # if idx_iter < 20 and self.rank == 0:
                #     print(f'\n===== train iter {idx_iter} =====')
                #     for b, meta in enumerate(dict_datum['meta']):
                #         print(
                #             'batch_pos=', b,
                #             'seq=', meta.get('seq', None),
                #             'frame_idx=', meta.get('frame_idx', None),
                #             'label=', meta.get('label_file', None),
                #             'group=', meta.get('sequence_group_idx', None),
                #             'start=', meta.get('start_of_sequence', None),
                #             'rel_time=', meta.get('seq_rel_time', None),
                #         )
                        
                if self.optim_fastai:
                    self.scheduler.step(accumulated_iter, epoch)
                torch.cuda.empty_cache()
                dict_datum['collect_weather_lidar_occ'] = collect_weather_lidar_occ
                dict_net = self.network(dict_datum)
                if collect_weather_lidar_occ:
                    weather_lidar_occ_rows.extend(
                        dict_net.get('weather_lidar_occ_frame_stats', [])
                    )
                dict_net['epoch'] = epoch+1
                str_exp = self.mode +'_'+ self.tag
                self.path_log = os.path.join(self.cfg.GENERAL.LOGGING.PATH_LOGGING, self.cfg.GENERAL.NAME, str_exp)
                dict_net['path'] = os.path.join(self.path_log,'train_loss.txt')
                if self.dist:
                    if self.get_loss_from == 'head':
                        loss = self.network.module.head.loss(dict_net)
                    elif self.get_loss_from == 'detector':
                        loss = self.network.module.loss(dict_net)
                else:
                    
                    if self.get_loss_from == 'head':
                        loss = self.network.head.loss(dict_net)
                    elif self.get_loss_from == 'detector':
                        loss = self.network.loss(dict_net)
                try:
                    log_avg_loss = loss.cpu().detach().item()
                except:
                    log_avg_loss = loss
                avg_loss.append(log_avg_loss)

                if self.optim_fastai:
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    clip_grad_norm_(self.network.parameters(), cfg_optim.GRAD_NORM_CLIP)
                    scaler.step(self.optimizer)
                    scaler.update()
                    accumulated_iter += 1
                else:
                    if loss == 0.:
                        pass
                        # print('loss is 0.') # No objs for all samples
                    elif torch.isfinite(loss):
                        loss.backward()
                    else:
                        print('* Exception error (pipeline): nan or inf loss happend')
                        print('* Meta: ', dict_datum['meta'])

                    self.optimizer.step()
                    if not (self.scheduler is None):
                        self.scheduler.step()
                
                self.optimizer.zero_grad()

                if self.is_logging:
                    dict_logging = dict_net['logging']
                    idx_log_iter +=1
                    for k, v in dict_logging.items():
                        self.log_train_iter.add_scalar(f'train/{k}', v, idx_log_iter)
                    if not (self.scheduler is None):
                        if self.optim_fastai:
                            lr = float(self.optimizer.lr)
                            self.log_train_iter.add_scalar(f'train/learning_rate', lr, idx_log_iter)
                        else:
                            lr = self.scheduler.get_last_lr()
                            self.log_train_iter.add_scalar(f'train/learning_rate', lr[0], idx_log_iter)

                if 'pointer' in dict_datum.keys():
                    for dict_item in dict_datum['pointer']:
                        for k in dict_item.keys():
                            if k != 'meta':
                                dict_item[k] = None
                for temp_key in dict_datum.keys():
                    dict_datum[temp_key] = None

            if self.rank==0 and self.is_save_model:
                # epoch: indexing from 0
                path_dict_model = os.path.join(self.path_log, 'models', f'model_{epoch}.pt')
                path_dict_util = os.path.join(self.path_log, 'utils', f'util_{epoch}.pt')
                if self.dist:
                    if (epoch+1) % self.interval_epoch_model == 0:
                        torch.save(self.network.module.state_dict(), path_dict_model)
                    if (epoch+1) % self.interval_epoch_util == 0:
                        dict_util = {
                            'epoch': epoch,
                            'model_state_dict': self.network.module.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'idx_log_iter': idx_log_iter, 
                        }
                        if self.optim_fastai:
                            dict_util.update({'it': accumulated_iter})
                        else:
                            if not (self.scheduler is None):
                                dict_util.update({'scheduler_state_dict': self.scheduler.state_dict()})
                        torch.save(dict_util, path_dict_util)
                else:
                    if (epoch+1) % self.interval_epoch_model == 0:
                        torch.save(self.network.state_dict(), path_dict_model)
                    if (epoch+1) % self.interval_epoch_util == 0:
                        dict_util = {
                            'epoch': epoch,
                            'model_state_dict': self.network.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'idx_log_iter': idx_log_iter, 
                        }
                        if self.optim_fastai:
                            dict_util.update({'it': accumulated_iter})
                        else:
                            if not (self.scheduler is None):
                                dict_util.update({'scheduler_state_dict': self.scheduler.state_dict()})
                        torch.save(dict_util, path_dict_util)

            if self.is_logging:
                self.log_train_epoch.add_scalar(f'train/avg_loss', np.mean(avg_loss), epoch)

            if collect_weather_lidar_occ:
                self._write_weather_lidar_occ_epoch_stats(epoch, weather_lidar_occ_rows)

            if self.is_validate:
                if self.is_consider_subset:
                    if ((epoch + 1) % self.val_per_epoch_subset) == 0:
                        self.validate_kitti(epoch, list_conf_thr=self.list_val_conf_thr, is_subset=True)
                if ((epoch + 1) % self.val_per_epoch_full) == 0:
                    self.validate_kitti(epoch, list_conf_thr=self.list_val_conf_thr)

    def load_dict_model(self, path_dict_model, is_strict=False):
        x = torch.load(path_dict_model, map_location='cpu')
        if 'model_state_dict' in x:
            x = x['model_state_dict']
        elif 'state_dict' in x:
            x = x['state_dict']
        if x and all(key.startswith('module.') for key in x):
            x = {key[len('module.'):]: value for key, value in x.items()}
        net = self.network.module if hasattr(self.network, 'module') else self.network
        incompatible = net.load_state_dict(x, strict=is_strict)
        self._loaded_checkpoint = os.path.abspath(path_dict_model)
        self._checkpoint_missing_keys = list(incompatible.missing_keys)

    def _write_lidar_bev_stats(self, epoch, rows, errors, expected_frames, output_dir=None):
        payload = {'rows': rows, 'errors': errors, 'expected_frames': expected_frames}
        if self.dist:
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, payload)
        else:
            gathered = [payload]
        if self.rank != 0:
            return None
        rows = [row for part in gathered for row in part['rows']]
        errors = [error for part in gathered for error in part['errors']]
        expected_frames = sum(part['expected_frames'] for part in gathered)
        actual_frames = len({(row['seq'], row['frame_idx'], row['label_file']) for row in rows})
        if not rows:
            raise RuntimeError('No BEV statistics collected. Inference errors: %r' % errors[:3])
        if output_dir is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            output_dir = os.path.join(
                self.path_log, 'lidar_bev_before_after', 'epoch_%s_%s' % (epoch, timestamp))
        metadata = {
            'checkpoint': getattr(self, '_loaded_checkpoint', None),
            'epoch': epoch, 'split': 'test',
            'status': 'complete' if actual_frames == expected_frames and not errors else 'partial',
            'expected_frames': expected_frames, 'inference_errors': errors,
            'dataset_frame_count': len(self.dataset_test),
            'scope': 'full_test' if expected_frames == len(self.dataset_test) else 'test_subset',
            'roi_xyz': list(self.cfg.DATASET.roi.xyz),
            'voxel_size': list(self.cfg.DATASET.roi.voxel_size),
            'dataset_temporal': dict(self.cfg.DATASET.temporal),
            'remove_0_obj': bool(self.cfg.DATASET.label.remove_0_obj),
            'stats_config': stats_config(self.cfg.get('LIDAR_BEV_STATS', {})),
        }
        report = write_lidar_bev_report(output_dir, rows, metadata)
        print('* LiDAR BEV before/after stats: %s (%s/%s frames, %s)' % (
            report['output_dir'], actual_frames, expected_frames, metadata['status']))
        if not report['excel_saved']:
            print('* CSV/JSON saved. Install openpyxl to also export the Excel workbook.')
        return report

    def collect_lidar_bev_stats(self, epoch=None, max_frames=None, output_dir=None):
        """Ordered test inference, stopping immediately after LiDAR compensation."""
        if not getattr(self, '_loaded_checkpoint', None):
            raise RuntimeError('Load a trained checkpoint before collecting BEV statistics')
        if getattr(self, '_checkpoint_missing_keys', []):
            raise RuntimeError('Checkpoint has missing parameters; use matching model code for BEV statistics')
        if max_frames is not None and max_frames <= 0:
            raise ValueError('max_frames must be positive')
        net = self.network.module if hasattr(self.network, 'module') else self.network
        net.eval()
        if hasattr(net, 'reset_history'):
            net.reset_history()
        world_size = torch.distributed.get_world_size() if self.dist else 1
        sampler = KRadarSequenceEvalSampler(self.dataset_test, world_size=world_size, rank=self.rank)
        indices = list(sampler)
        if max_frames is not None:
            indices = [index for index in indices if index < max_frames]
        loader = torch.utils.data.DataLoader(
            self.dataset_test, batch_size=1, sampler=indices,
            collate_fn=self.dataset_test.collate_fn,
            num_workers=self.cfg.OPTIMIZER.NUM_WORKERS, pin_memory=False,
        )
        rows, errors = [], []
        with torch.no_grad():
            for datum in tqdm(loader, desc='LiDAR BEV statistics', disable=self.rank != 0):
                datum['lidar_bev_stats_config'] = self.cfg.get('LIDAR_BEV_STATS', {})
                datum['lidar_bev_stats_only'] = True
                try:
                    output = net(datum)
                    rows.extend(output.pop('lidar_bev_stats_rows'))
                    del output
                except Exception as exc:
                    meta = datum['meta'][0]
                    errors.append({'seq': str(meta['seq']), 'frame_idx': int(meta['frame_idx']),
                                   'error': str(exc)})
                    # A failed frame invalidates subsequent history. Stop this rank.
                    break
        report = self._write_lidar_bev_stats(epoch, rows, errors, len(indices), output_dir)
        if errors:
            raise RuntimeError('BEV inference failed: %r' % errors)
        return report

    # V2
    def vis_infer(self, sample_indices, conf_thr=0.7, is_nms=True, vis_mode=['lpc', 'spcube', 'cube'], is_train=False):
        '''
        * sample_indices: e.g. [0, 1, 2, 3, 4]
        * assume batch_size = 1 for convenience
        * vis_mode (TBD)
        '''
        
        self.network.eval()
        
        if is_train:
            dataset_loaded = self.dataset_train
        else:
            dataset_loaded = self.dataset_test
        subset = Subset(dataset_loaded, sample_indices)
        if self.dist:
            data_loader = torch.utils.data.DataLoader(subset,
                    batch_size = 1, shuffle = False,
                    collate_fn = self.dataset_test.collate_fn,
                    num_workers = self.cfg.OPTIMIZER.NUM_WORKERS, sampler=self.test_sampler)
        else:
            data_loader = torch.utils.data.DataLoader(subset,
                    batch_size = 1, shuffle = False,
                    collate_fn = self.dataset_test.collate_fn,
                    num_workers = self.cfg.OPTIMIZER.NUM_WORKERS)
        for dict_datum in data_loader:
            dict_out = self.network(dict_datum)
            dict_out = self.network.list_modules[-1].get_nms_pred_boxes_for_single_sample(dict_out, conf_thr, is_nms)

            ### Vis data ###
            pc_lidar = dict_datum['ldr64']
            # rdr_spcube = dict_datum['rdr_sparse_cube']
            # rdr_cube = dict_datum['rdr_cube']
            ### Vis data ###

            ### Labels ###
            labels = dict_out['label'][0]
            list_obj_label = []
            for label_obj in labels:
                cls_name, cls_id, (xc, yc, zc, rot, xl, yl, zl), obj_idx = label_obj
                obj = Object3D(xc, yc, zc, xl, yl, zl, rot)
                list_obj_label.append(obj)
            ### Labels ###

            ### Preds: post processing bbox ###
            list_obj_pred = []
            list_cls_pred = []
            if dict_datum['pp_num_bbox'] == 0:
                pass
            else:
                pp_cls = dict_datum['pp_cls']
                for idx_pred, pred_obj in enumerate(dict_datum['pp_bbox']):
                    conf_score, xc, yc, zc, xl, yl, zl, rot = pred_obj
                    obj = Object3D(xc, yc, zc, xl, yl, zl, rot)
                    list_obj_pred.append(obj)
                    list_cls_pred.append('Sedan')
                    # list_cls_pred.append(self.dict_cls_id_to_name[pp_cls[idx_pred]])
            ### Preds: post processing bbox ###

            ### Vis for open3d ###
            lines = [[0, 1], [1, 2], [2, 3], [0, 3],
                    [4, 5], [6, 7], #[5, 6],[4, 7],
                    [0, 4], [1, 5], [2, 6], [3, 7],
                    [0, 2], [1, 3], [4, 6], [5, 7]]
            colors_label = [[0, 0, 0] for _ in range(len(lines))]
            list_line_set_label = []
            list_line_set_pred = []
            for label_obj in list_obj_label:
                line_set = o3d.geometry.LineSet()
                line_set.points = o3d.utility.Vector3dVector(label_obj.corners)
                line_set.lines = o3d.utility.Vector2iVector(lines)
                line_set.colors = o3d.utility.Vector3dVector(colors_label)
                list_line_set_label.append(line_set)
            
            for idx_pred, pred_obj in enumerate(list_obj_pred):
                line_set = o3d.geometry.LineSet()
                line_set.points = o3d.utility.Vector3dVector(pred_obj.corners)
                line_set.lines = o3d.utility.Vector2iVector(lines)
                # colors_pred = [self.dict_cls_name_to_rgb[list_cls_pred[idx_pred]] for _ in range(len(lines))]
                colors_pred = [[1.,0.,0.] for _ in range(len(lines))]
                line_set.colors = o3d.utility.Vector3dVector(colors_pred)
                list_line_set_pred.append(line_set)
            
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pc_lidar[:, :3])
            o3d.visualization.draw_geometries([pcd] + list_line_set_label + list_line_set_pred)
            ### Vis for open3d ###

        return list_obj_label, list_obj_pred

    # V2
    def validate_kitti(self, epoch=None, list_conf_thr=None, is_subset=False):

        # =========================
        # [MOD] 0. unwrap DDP model
        # =========================
        net = self.network.module if self.dist and hasattr(self.network, "module") else self.network

        net.training = False
        net.eval()

        if hasattr(net, "reset_history"):
            net.reset_history()

        if list_conf_thr is None:
            list_conf_thr = self.list_val_conf_thr

        if self.dist:
            world_size = torch.distributed.get_world_size()
            rank = self.rank
        else:
            world_size = 1
            rank = 0

        eval_ver2 = self.cfg.get('cfg_eval_ver2', False)
        if eval_ver2:
            class_names = []
            dict_label = self.dataset_test.label.copy()
            list_for_pop = ['calib', 'onlyR', 'Label', 'consider_cls', 'consider_roi', 'remove_0_obj']
            for temp_key in list_for_pop:
                dict_label.pop(temp_key)
            for k, v in dict_label.items():
                _, logit_idx, _, _ = v
                if logit_idx > 0:
                    class_names.append(k)

            self.dict_cls_id_to_name = dict()
            for idx_cls, cls_name in enumerate(class_names):
                self.dict_cls_id_to_name[(idx_cls + 1)] = cls_name

        if is_subset:
            log_header = 'val_sub'
        else:
            log_header = 'val_tot'

        if self.dist:
            eval_sampler = KRadarSequenceEvalSampler(
                dataset=self.dataset_test,
                world_size=world_size,
                rank=rank,
            )

            data_loader = torch.utils.data.DataLoader(
                self.dataset_test,
                batch_size=1,
                shuffle=False,
                sampler=eval_sampler,  # [MOD] 不再使用 self.test_sampler
                collate_fn=self.dataset_test.collate_fn,
                num_workers=self.cfg.OPTIMIZER.NUM_WORKERS,
                pin_memory=True,
            )
        else:
            data_loader = torch.utils.data.DataLoader(
                self.dataset_test,
                batch_size=1,
                shuffle=False,
                collate_fn=self.dataset_test.collate_fn,
                num_workers=self.cfg.OPTIMIZER.NUM_WORKERS,
                pin_memory=True,
            )

        if epoch is None:
            dir_epoch = 'none'
        else:
            dir_epoch = f'epoch_{epoch}_subset' if is_subset else f'epoch_{epoch}_total'

        path_dir = os.path.join(self.path_log, 'test_kitti', dir_epoch)

        if rank == 0:
            for conf_thr in list_conf_thr:
                base_dir = os.path.join(path_dir, f'{conf_thr}')
                preds_dir = os.path.join(base_dir, 'pred')
                labels_dir = os.path.join(base_dir, 'gt')
                desc_dir = os.path.join(base_dir, 'desc')

                for temp_dir in [preds_dir, labels_dir, desc_dir]:
                    if os.path.exists(temp_dir):
                        shutil.rmtree(temp_dir)
                    os.makedirs(temp_dir, exist_ok=True)

                for r in range(world_size):
                    with open(os.path.join(base_dir, f'val_rank{r}.txt'), 'w') as f:
                        f.write('')

                # 最终合并后的val.txt
                with open(os.path.join(base_dir, 'val.txt'), 'w') as f:
                    f.write('')

        # 等rank0创建目录完成
        if self.dist:
            torch.distributed.barrier()

        if is_subset:
            tqdm_total = min(self.val_num_subset, len(data_loader))
            tqdm_bar = tqdm(total=tqdm_total, desc=f'* Test Subset Rank {rank}: ', disable=(rank != 0))
        else:
            tqdm_bar = tqdm(total=len(data_loader), desc=f'* Test Total Rank {rank}: ', disable=(rank != 0))

        with torch.no_grad():
            for idx_datum, dict_datum in enumerate(data_loader):
                if is_subset and idx_datum >= self.val_num_subset:
                    break

                try:
                    dict_out = net(dict_datum)
                    is_feature_inferenced = True
                except Exception as e:
                    print('* Exception error (Pipeline): error during inferencing a sample -> empty prediction')
                    print('* Error:', e)
                    print('* Meta info: ', dict_datum.get('meta', None))
                    dict_out = None
                    is_feature_inferenced = False

                meta0 = dict_datum['meta'][0]
                if 'sample_index' in meta0:
                    idx_name = str(int(meta0['sample_index'])).zfill(6)
                else:
                    seq_id = int(meta0.get('seq', 0))
                    frame_idx = int(meta0.get('frame_idx', idx_datum))
                    idx_name = f'{seq_id:02d}_{frame_idx:06d}'

                for conf_thr in list_conf_thr:
                    base_dir = os.path.join(path_dir, f'{conf_thr}')
                    preds_dir = os.path.join(base_dir, 'pred')
                    labels_dir = os.path.join(base_dir, 'gt')
                    desc_dir = os.path.join(base_dir, 'desc')
                    split_path_rank = os.path.join(base_dir, f'val_rank{rank}.txt')

                    if is_feature_inferenced:
                        if eval_ver2:
                            pred_dicts = dict_out['pred_dicts'][0]
                            pred_boxes = pred_dicts['pred_boxes'].detach().cpu().numpy()
                            pred_scores = pred_dicts['pred_scores'].detach().cpu().numpy()
                            pred_labels = pred_dicts['pred_labels'].detach().cpu().numpy()

                            list_pp_bbox = []
                            list_pp_cls = []

                            for idx_pred in range(len(pred_labels)):
                                x, y, z, l, w, h, th = pred_boxes[idx_pred]
                                score = pred_scores[idx_pred]

                                if score > conf_thr:
                                    cls_idx = int(np.round(pred_labels[idx_pred]))
                                    cls_name = class_names[cls_idx - 1]
                                    list_pp_bbox.append([score, x, y, z, l, w, h, th])
                                    list_pp_cls.append(cls_idx)

                            pp_num_bbox = len(list_pp_cls)
                            dict_out_current = dict_out
                            dict_out_current.update({
                                'pp_bbox': list_pp_bbox,
                                'pp_cls': list_pp_cls,
                                'pp_num_bbox': pp_num_bbox,
                                'pp_desc': dict_out['meta'][0]['desc'],
                            })
                        else:
                            dict_out_current = net.list_modules[-1].get_nms_pred_boxes_for_single_sample(
                                dict_out,
                                conf_thr,
                                is_nms=True,
                            )
                    else:
                        dict_out_current = update_dict_feat_not_inferenced(dict_out)

                    if dict_out_current is None:
                        print('* Exception error (Pipeline): dict_item is None in validation')
                        continue

                    dict_out_current = dict_datum_to_kitti(self, dict_out_current)

                    if len(dict_out_current['kitti_gt']) == 0:
                        continue

                    for idx_label, label in enumerate(dict_out_current['kitti_gt']):
                        open_mode = 'w' if idx_label == 0 else 'a'
                        with open(os.path.join(labels_dir, idx_name + '.txt'), open_mode) as f:
                            f.write(label + '\n')

                    with open(os.path.join(desc_dir, idx_name + '.txt'), 'w') as f:
                        f.write(dict_out_current['kitti_desc'])

                    if len(dict_out_current['kitti_pred']) == 0:
                        with open(os.path.join(preds_dir, idx_name + '.txt'), 'w') as f:
                            f.write('\n')
                    else:
                        for idx_pred, pred in enumerate(dict_out_current['kitti_pred']):
                            open_mode = 'w' if idx_pred == 0 else 'a'
                            with open(os.path.join(preds_dir, idx_name + '.txt'), open_mode) as f:
                                f.write(pred + '\n')

                    with open(split_path_rank, 'a') as f:
                        f.write(idx_name + '\n')

                # free memory
                if 'pointer' in dict_datum.keys():
                    for dict_item in dict_datum['pointer']:
                        for k in dict_item.keys():
                            if k != 'meta':
                                dict_item[k] = None
                for temp_key in dict_datum.keys():
                    dict_datum[temp_key] = None

                tqdm_bar.update(1)

        tqdm_bar.close()

        if self.dist:
            torch.distributed.barrier()

        if rank == 0:
            for conf_thr in list_conf_thr:
                base_dir = os.path.join(path_dir, f'{conf_thr}')
                preds_dir = os.path.join(base_dir, 'pred')
                labels_dir = os.path.join(base_dir, 'gt')
                split_path = os.path.join(base_dir, 'val.txt')

                # [MOD] 合并val_rank*.txt
                with open(split_path, 'w') as fout:
                    seen = set()
                    for r in range(world_size):
                        rank_file = os.path.join(base_dir, f'val_rank{r}.txt')
                        if not os.path.exists(rank_file):
                            continue
                        with open(rank_file, 'r') as fin:
                            for line in fin:
                                line = line.strip()
                                if line and line not in seen:
                                    fout.write(line + '\n')
                                    seen.add(line)

                val_ids = read_imageset_file(split_path, as_int=False)
                if len(val_ids) == 0:
                    print(f'[Skip] conf={conf_thr}: no validation samples.')
                    continue

                dt_annos = kitti.get_label_annos(preds_dir, val_ids)
                gt_annos = kitti.get_label_annos(labels_dir, val_ids)

                list_metrics = []
                for idx_cls_val in self.list_val_care_idx:
                    dict_metrics, result_log = get_official_eval_result(
                        gt_annos,
                        dt_annos,
                        idx_cls_val,
                        is_return_with_dict=True
                    )
                    print(f'-----conf{conf_thr}-----')
                    print(result_log)
                    list_metrics.append(dict_metrics)

                if self.is_logging:
                    for dict_metrics in list_metrics:
                        cls_name = dict_metrics['cls']
                        ious = dict_metrics['iou']
                        bevs = dict_metrics['bev']
                        ap3ds = dict_metrics['3d']

                        self.log_test.add_scalars(f'{log_header}/BEV_conf_thr_{conf_thr}', {
                            f'iou_{ious[0]}_{cls_name}': bevs[0],
                            f'iou_{ious[1]}_{cls_name}': bevs[1],
                            f'iou_{ious[2]}_{cls_name}': bevs[2],
                        }, epoch)

                        self.log_test.add_scalars(f'{log_header}/3D_conf_thr_{conf_thr}', {
                            f'iou_{ious[0]}_{cls_name}': ap3ds[0],
                            f'iou_{ious[1]}_{cls_name}': ap3ds[1],
                            f'iou_{ious[2]}_{cls_name}': ap3ds[2],
                        }, epoch)

        if self.dist:
            torch.distributed.barrier()

    def validate_kitti_conditional(
        self,
        epoch=None,
        list_conf_thr=None,
        is_subset=False,
        is_print_memory=False,
        savevis=False
    ):

        net = self.network.module if self.dist and hasattr(self.network, "module") else self.network

        bev_stats_cfg = self.cfg.get('LIDAR_BEV_STATS', {})
        collect_bev_stats = bool(bev_stats_cfg.get('ENABLED', False))
        bev_stats_rows, bev_stats_errors = [], []
        if collect_bev_stats and (not getattr(self, '_loaded_checkpoint', None)
                                  or getattr(self, '_checkpoint_missing_keys', [])):
            raise RuntimeError('BEV statistics require a complete trained checkpoint')

        net.eval()
        net.training = False

        if hasattr(net, "reset_history"):
            net.reset_history()

        if list_conf_thr is None:
            list_conf_thr = self.list_val_conf_thr

        if self.dist:
            world_size = torch.distributed.get_world_size()
            rank = self.rank
        else:
            world_size = 1
            rank = 0

        eval_ver2 = self.cfg.get('cfg_eval_ver2', False)
        if eval_ver2:
            class_names = []
            dict_label = self.dataset_test.label.copy()
            list_for_pop = ['calib', 'onlyR', 'Label', 'consider_cls', 'consider_roi', 'remove_0_obj']
            for temp_key in list_for_pop:
                dict_label.pop(temp_key)
            for k, v in dict_label.items():
                _, logit_idx, _, _ = v
                if logit_idx > 0:
                    class_names.append(k)

            self.dict_cls_id_to_name = dict()
            for idx_cls, cls_name in enumerate(class_names):
                self.dict_cls_id_to_name[(idx_cls + 1)] = cls_name

        road_cond_list = []
        time_cond_list = []
        weather_cond_list = ['normal', 'overcast', 'fog', 'rain', 'sleet', 'lightsnow', 'heavysnow', 'unnormal']

        all_condition_list = ['all'] + road_cond_list + time_cond_list + weather_cond_list
        all_condition_list = list(dict.fromkeys(all_condition_list))

        if self.dist:
            eval_sampler = KRadarSequenceEvalSampler(
                dataset=self.dataset_test,
                world_size=world_size,
                rank=rank,
            )

            data_loader = torch.utils.data.DataLoader(
                self.dataset_test,
                batch_size=1,
                shuffle=False,
                sampler=eval_sampler,  # [MOD] 不再使用self.test_sampler
                collate_fn=self.dataset_test.collate_fn,
                num_workers=self.cfg.OPTIMIZER.NUM_WORKERS,
                pin_memory=False,
            )
        else:
            data_loader = torch.utils.data.DataLoader(
                self.dataset_test,
                batch_size=1,
                shuffle=False,
                collate_fn=self.dataset_test.collate_fn,
                num_workers=self.cfg.OPTIMIZER.NUM_WORKERS,
                pin_memory=False,
            )

        if epoch is None:
            dir_epoch = 'none'
        else:
            dir_epoch = f'epoch_{epoch}_subset' if is_subset else f'epoch_{epoch}_total'

        path_dir = os.path.join(self.path_log, 'test_kitti', dir_epoch)
        vis = []

        if rank == 0:
            for conf_thr in list_conf_thr:
                for condition in all_condition_list:
                    base_dir = os.path.join(path_dir, f'{conf_thr}', condition)

                    preds_dir = os.path.join(base_dir, 'preds')
                    labels_dir = os.path.join(base_dir, 'gts')
                    desc_dir = os.path.join(base_dir, 'desc')

                    for temp_dir in [preds_dir, labels_dir, desc_dir]:
                        if os.path.exists(temp_dir):
                            shutil.rmtree(temp_dir)
                        os.makedirs(temp_dir, exist_ok=True)

                    # 最终val.txt
                    with open(os.path.join(base_dir, 'val.txt'), 'w') as f:
                        f.write('')

                    # 每个rank的临时val文件
                    for r in range(world_size):
                        with open(os.path.join(base_dir, f'val_rank{r}.txt'), 'w') as f:
                            f.write('')

                result_file = os.path.join(path_dir, f'{conf_thr}', 'complete_results.txt')
                os.makedirs(os.path.dirname(result_file), exist_ok=True)
                with open(result_file, 'w') as f:
                    f.write('')

        if self.dist:
            torch.distributed.barrier()

        if is_subset:
            tqdm_total = min(self.val_num_subset, len(data_loader))
            tqdm_bar = tqdm(total=tqdm_total, desc=f'Test Subset Rank {rank}: ', disable=(rank != 0))
        else:
            tqdm_bar = tqdm(total=len(data_loader), desc=f'Test Total Rank {rank}: ', disable=(rank != 0))

        with torch.no_grad():
            for idx_datum, dict_datum in enumerate(data_loader):
                if is_subset and idx_datum >= self.val_num_subset:
                    break

                try:
                    if collect_bev_stats:
                        dict_datum['lidar_bev_stats_config'] = bev_stats_cfg
                    dict_out = net(dict_datum)
                    if collect_bev_stats:
                        bev_stats_rows.extend(dict_out.pop('lidar_bev_stats_rows'))

                    if savevis and rank == 0:
                        vis.append(save_frame_vis(dict_out['pred_dicts'][0], dict_datum))

                    is_feature_inferenced = True

                except Exception as e:
                    print('* Exception error (Pipeline): error during inferencing a sample -> empty prediction')
                    print('* Error:', e)
                    print('* Meta info:', dict_datum.get('meta', None))
                    if collect_bev_stats:
                        meta = dict_datum['meta'][0]
                        bev_stats_errors.append({'seq': str(meta['seq']),
                                                 'frame_idx': int(meta['frame_idx']), 'error': str(e)})
                        if hasattr(net, 'reset_history'):
                            net.reset_history()
                    dict_out = None
                    is_feature_inferenced = False

                if is_print_memory:
                    print('rank:', rank, 'max_memory:', torch.cuda.max_memory_allocated(device='cuda'))

                # [MOD] 使用全局唯一idx_name
                meta0 = dict_datum['meta'][0]
                if 'sample_index' in meta0:
                    idx_name = str(int(meta0['sample_index'])).zfill(6)
                else:
                    seq_id = int(meta0.get('seq', 0))
                    frame_idx = int(meta0.get('frame_idx', idx_datum))
                    idx_name = f'{seq_id:02d}_{frame_idx:06d}'

                desc = meta0.get('desc', {})
                road_cond_tag = desc.get('road_type', None)
                time_cond_tag = desc.get('capture_time', None)
                weather_cond_tag = desc.get('climate', 'unnormal')

                conds_for_this_sample = ['all']

                if road_cond_tag in road_cond_list:
                    conds_for_this_sample.append(road_cond_tag)

                if time_cond_tag in time_cond_list:
                    conds_for_this_sample.append(time_cond_tag)

                if weather_cond_tag in weather_cond_list:
                    conds_for_this_sample.append(weather_cond_tag)
                else:
                    conds_for_this_sample.append('unnormal')

                if weather_cond_tag != 'normal':
                    conds_for_this_sample.append('unnormal')

                conds_for_this_sample = list(dict.fromkeys(conds_for_this_sample))

                for conf_thr in list_conf_thr:
                    if is_feature_inferenced:
                        if eval_ver2:
                            pred_dicts = dict_out['pred_dicts'][0]
                            pred_boxes = pred_dicts['pred_boxes'].detach().cpu().numpy()
                            pred_scores = pred_dicts['pred_scores'].detach().cpu().numpy()
                            pred_labels = pred_dicts['pred_labels'].detach().cpu().numpy()

                            list_pp_bbox = []
                            list_pp_cls = []

                            for idx_pred in range(len(pred_labels)):
                                x, y, z, l, w, h, th = pred_boxes[idx_pred]
                                score = pred_scores[idx_pred]

                                if score > conf_thr:
                                    cls_idx = int(np.round(pred_labels[idx_pred]))
                                    cls_name = class_names[cls_idx - 1]
                                    list_pp_bbox.append([score, x, y, z, l, w, h, th])
                                    list_pp_cls.append(cls_idx)

                            pp_num_bbox = len(list_pp_cls)
                            dict_out_current = dict_out
                            dict_out_current.update({
                                'pp_bbox': list_pp_bbox,
                                'pp_cls': list_pp_cls,
                                'pp_num_bbox': pp_num_bbox,
                                'pp_desc': dict_out['meta'][0]['desc'],
                            })
                        else:
                            # [MOD] 用net.list_modules
                            dict_out_current = net.list_modules[-1].get_nms_pred_boxes_for_single_sample(
                                dict_out,
                                conf_thr,
                                is_nms=True,
                            )
                    else:
                        dict_out_current = update_dict_feat_not_inferenced(dict_out)

                    if dict_out_current is None:
                        print('* Exception error (Pipeline): dict_item is None in conditional validation')
                        continue

                    dict_out_current = dict_datum_to_kitti(self, dict_out_current)

                    if len(dict_out_current['kitti_gt']) == 0:
                        continue

                    for condition in conds_for_this_sample:
                        base_dir = os.path.join(path_dir, f'{conf_thr}', condition)

                        preds_dir = os.path.join(base_dir, 'preds')
                        labels_dir = os.path.join(base_dir, 'gts')
                        desc_dir = os.path.join(base_dir, 'desc')
                        split_path_rank = os.path.join(base_dir, f'val_rank{rank}.txt')

                        os.makedirs(preds_dir, exist_ok=True)
                        os.makedirs(labels_dir, exist_ok=True)
                        os.makedirs(desc_dir, exist_ok=True)

                        # ===== GT =====
                        for idx_label, label in enumerate(dict_out_current['kitti_gt']):
                            open_mode = 'w' if idx_label == 0 else 'a'
                            with open(os.path.join(labels_dir, idx_name + '.txt'), open_mode) as f:
                                f.write(label + '\n')

                        # ===== DESC =====
                        with open(os.path.join(desc_dir, idx_name + '.txt'), 'w') as f:
                            f.write(dict_out_current['kitti_desc'])

                        # ===== PRED =====
                        if len(dict_out_current['kitti_pred']) == 0:
                            with open(os.path.join(preds_dir, idx_name + '.txt'), 'w') as f:
                                f.write('\n')
                        else:
                            for idx_pred, pred in enumerate(dict_out_current['kitti_pred']):
                                open_mode = 'w' if idx_pred == 0 else 'a'
                                with open(os.path.join(preds_dir, idx_name + '.txt'), open_mode) as f:
                                    f.write(pred + '\n')

                        # [MOD] 每个rank写自己的val文件
                        with open(split_path_rank, 'a') as f:
                            f.write(idx_name + '\n')

                # free memory
                if 'pointer' in dict_datum.keys():
                    for dict_item in dict_datum['pointer']:
                        for k in dict_item.keys():
                            if k != 'meta':
                                dict_item[k] = None

                for temp_key in dict_datum.keys():
                    dict_datum[temp_key] = None

                tqdm_bar.update(1)

        tqdm_bar.close()

        if collect_bev_stats:
            expected = min(self.val_num_subset, len(data_loader)) if is_subset else len(data_loader)
            self._write_lidar_bev_stats(epoch, bev_stats_rows, bev_stats_errors, expected)
        if savevis and rank == 0:
            os.makedirs(path_dir, exist_ok=True)
            with open(os.path.join(path_dir, 'lr_vis.pkl'), 'wb') as f:
                pickle.dump(vis, f)
            print('vis save in', os.path.join(path_dir, 'lr_vis.pkl'))

        if self.dist:
            torch.distributed.barrier()

        if rank == 0:
            for conf_thr in list_conf_thr:
                result_file = os.path.join(path_dir, f'{conf_thr}', 'complete_results.txt')

                for condition in all_condition_list:
                    base_dir = os.path.join(path_dir, f'{conf_thr}', condition)

                    preds_dir = os.path.join(base_dir, 'preds')
                    labels_dir = os.path.join(base_dir, 'gts')
                    split_path = os.path.join(base_dir, 'val.txt')

                    # [MOD] 合并val_rank*.txt
                    with open(split_path, 'w') as fout:
                        seen = set()
                        for r in range(world_size):
                            rank_val_path = os.path.join(base_dir, f'val_rank{r}.txt')
                            if not os.path.exists(rank_val_path):
                                continue
                            with open(rank_val_path, 'r') as fin:
                                for line in fin:
                                    line = line.strip()
                                    if line and line not in seen:
                                        fout.write(line + '\n')
                                        seen.add(line)

                    val_ids = read_imageset_file(split_path, as_int=False)
                    if len(val_ids) == 0:
                        print(f'[Skip] Conf {conf_thr}, Condition {condition}: no samples.')
                        continue

                    dt_annos = kitti.get_label_annos(preds_dir, val_ids)
                    gt_annos = kitti.get_label_annos(labels_dir, val_ids)

                    list_metrics = []
                    for idx_cls_val in self.list_val_care_idx:
                        dict_metrics, result = get_official_eval_result(
                            gt_annos,
                            dt_annos,
                            idx_cls_val,
                            is_return_with_dict=True,
                        )
                        list_metrics.append(dict_metrics)

                    print('Conf thr: ', str(conf_thr), ', Condition: ', condition)

                    with open(result_file, 'a') as f:
                        f.write('Conf thr: ' + str(conf_thr) + ', Condition: ' + condition + '\n')

                        for dic_metric in list_metrics:
                            print('=' * 50)
                            print('Cls: ', dic_metric['cls'])
                            print('IoU:', dic_metric['iou'])
                            print('BEV: ', dic_metric['bev'])
                            print('3D: ', dic_metric['3d'])
                            print('-' * 50)

                            f.write('cls: ' + dic_metric['cls'] + '\n')

                            f.write('iou: ')
                            for iou in dic_metric['iou']:
                                f.write(str(iou) + ' ')
                            f.write('\n')

                            f.write('bev: ')
                            for bev in dic_metric['bev']:
                                f.write(str(bev) + ' ')
                            f.write('\n')

                            f.write('3d  : ')
                            for det3d in dic_metric['3d']:
                                f.write(str(det3d) + ' ')
                            f.write('\n\n')

                    print('\n')

            path_check = os.path.join(path_dir, str(list_conf_thr[0]), 'complete_results.txt')
            print(f'* Check {path_check}')

        if self.dist:
            torch.distributed.barrier()


    def debug_check_sequence_samplers(
        self,
        world_size=2,
        per_gpu_batch_size=4,
        num_train_iters=8,
        num_eval_print=20,
    ):

        print("\n" + "=" * 80)
        print("[DEBUG] Check dataset basic information")
        print("=" * 80)

        if self.dataset_train is not None:
            print("[Train] num_samples =", len(self.dataset_train))
            print("[Train] num_groups  =", len(np.unique(self.dataset_train.flag)))

        print("[Test ] num_samples =", len(self.dataset_test))
        print("[Test ] num_groups  =", len(np.unique(self.dataset_test.flag)))

        print("\n" + "=" * 80)
        print("[DEBUG] Check first samples in train dataset")
        print("=" * 80)

        if self.dataset_train is not None:
            for i in range(min(num_eval_print, len(self.dataset_train))):
                meta = self.dataset_train.list_dict_item[i]["meta"]
                print(
                    f"[train idx={i:06d}] "
                    f"seq={meta.get('seq')} "
                    f"frame_idx={meta.get('frame_idx')} "
                    f"label={meta.get('label_file')} "
                    f"group={meta.get('sequence_group_idx')} "
                    f"start={meta.get('start_of_sequence')} "
                    f"rel_time={meta.get('seq_rel_time')}"
                )

        print("\n" + "=" * 80)
        print("[DEBUG] Check first samples in test dataset")
        print("=" * 80)

        for i in range(min(num_eval_print, len(self.dataset_test))):
            meta = self.dataset_test.list_dict_item[i]["meta"]
            print(
                f"[test idx={i:06d}] "
                f"seq={meta.get('seq')} "
                f"frame_idx={meta.get('frame_idx')} "
                f"label={meta.get('label_file')} "
                f"group={meta.get('sequence_group_idx')} "
                f"start={meta.get('start_of_sequence')} "
                f"rel_time={meta.get('seq_rel_time')}"
            )

        if self.dataset_train is not None:
            print("\n" + "=" * 80)
            print("[DEBUG] Check training sampler order")
            print("=" * 80)

            batch_size_per_gpu = per_gpu_batch_size
            total_batch_size = batch_size_per_gpu * world_size
            assert total_batch_size % world_size == 0, (
                f"total_batch_size={total_batch_size} must be divisible by world_size={world_size}"
            )
            batch_size_per_gpu = total_batch_size // world_size

            train_samplers = [
                KRadarSequenceBatchSampler(
                    dataset=self.dataset_train,
                    batch_size=batch_size_per_gpu,
                    world_size=world_size,
                    rank=rank,
                    seed=self.cfg.GENERAL.SEED if self.cfg.GENERAL.SEED is not None else 0,
                )
                for rank in range(world_size)
            ]

            for sampler in train_samplers:
                sampler.set_epoch(10086)

            train_iters = [iter(sampler) for sampler in train_samplers]

            last_state = {}
            train_ok = True

            for iter_idx in range(num_train_iters):
                print(f"\n----- train iter {iter_idx} -----")

                for rank in range(world_size):
                    batch_indices = next(train_iters[rank])

                    for local_pos, sample_idx in enumerate(batch_indices):
                        global_slot = rank * batch_size_per_gpu + local_pos
                        meta = self.dataset_train.list_dict_item[sample_idx]["meta"]

                        group_id = int(meta["sequence_group_idx"])
                        frame_idx = int(meta["frame_idx"])
                        start_flag = bool(meta["start_of_sequence"])

                        print(
                            f"rank={rank} "
                            f"local_pos={local_pos} "
                            f"global_slot={global_slot} "
                            f"sample_idx={sample_idx} "
                            f"seq={meta.get('seq')} "
                            f"frame_idx={frame_idx} "
                            f"group={group_id} "
                            f"start={start_flag} "
                            f"rel_time={meta.get('seq_rel_time')}"
                        )

                        if global_slot in last_state:
                            prev_group, prev_frame = last_state[global_slot]

                            if group_id == prev_group:
                                if frame_idx != prev_frame + 1:
                                    print(
                                        f"[ERROR] global_slot={global_slot} same group but frame not continuous: "
                                        f"prev_frame={prev_frame}, cur_frame={frame_idx}"
                                    )
                                    train_ok = False
                            else:
                                if not start_flag:
                                    print(
                                        f"[ERROR] global_slot={global_slot} changed group but start_of_sequence=False: "
                                        f"prev_group={prev_group}, cur_group={group_id}, frame={frame_idx}"
                                    )
                                    train_ok = False

                        last_state[global_slot] = (group_id, frame_idx)

            print("\n[TRAIN SAMPLER CHECK]", "PASS" if train_ok else "FAILED")

        def _check_eval_sampler(dataset, name):
            print("\n" + "=" * 80)
            print(f"[DEBUG] Check {name} sampler order")
            print("=" * 80)

            all_seen = []
            eval_ok = True

            for rank in range(world_size):
                sampler = KRadarSequenceEvalSampler(
                    dataset=dataset,
                    world_size=world_size,
                    rank=rank,
                )
                indices = list(iter(sampler))
                all_seen.extend(indices)

                print(f"\n----- {name} rank {rank} -----")
                print(f"rank={rank}, num_indices={len(indices)}, first_print={min(num_eval_print, len(indices))}")

                last_group = None
                last_frame = None

                for print_i, sample_idx in enumerate(indices[:num_eval_print]):
                    meta = dataset.list_dict_item[sample_idx]["meta"]
                    group_id = int(meta["sequence_group_idx"])
                    frame_idx = int(meta["frame_idx"])
                    start_flag = bool(meta["start_of_sequence"])

                    print(
                        f"rank={rank} "
                        f"order={print_i} "
                        f"sample_idx={sample_idx} "
                        f"seq={meta.get('seq')} "
                        f"frame_idx={frame_idx} "
                        f"group={group_id} "
                        f"start={start_flag} "
                        f"rel_time={meta.get('seq_rel_time')}"
                    )

                    if last_group is not None:
                        if group_id == last_group:
                            if frame_idx != last_frame + 1:
                                print(
                                    f"[ERROR] {name} rank={rank}: same group but frame not continuous: "
                                    f"prev_frame={last_frame}, cur_frame={frame_idx}"
                                )
                                eval_ok = False
                        else:
                            if not start_flag:
                                print(
                                    f"[ERROR] {name} rank={rank}: changed group but start_of_sequence=False: "
                                    f"prev_group={last_group}, cur_group={group_id}, frame={frame_idx}"
                                )
                                eval_ok = False

                    last_group = group_id
                    last_frame = frame_idx

            unique_seen = set(all_seen)
            if len(unique_seen) != len(all_seen):
                print(f"[ERROR] {name}: duplicated sample indices across ranks.")
                eval_ok = False

            if len(unique_seen) != len(dataset):
                print(
                    f"[ERROR] {name}: not all samples are covered. "
                    f"covered={len(unique_seen)}, dataset={len(dataset)}"
                )
                eval_ok = False

            print(f"\n[{name.upper()} SAMPLER CHECK]", "PASS" if eval_ok else "FAILED")

        _check_eval_sampler(self.dataset_test, "validate/test")



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, required=True, help="Path to cfg yaml")
    parser.add_argument("--world_size", type=int, default=2, help="Simulated GPU number")
    parser.add_argument("--per_gpu_batch_size", type=int, default=4, help="Simulated batch size per GPU")
    parser.add_argument("--num_train_iters", type=int, default=8)
    parser.add_argument("--num_eval_print", type=int, default=20)
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("[MAIN DEBUG] Build pipeline in single-process debug mode")
    print("=" * 80)

    pipeline = PipelineDetection_v1_0(
        path_cfg=args.cfg,
        mode="train",
        rank=-1,
        tag="debug_sequence_sampler"
    )

    pipeline.debug_check_sequence_samplers(
        world_size=args.world_size,
        num_train_iters=args.num_train_iters,
        num_eval_print=args.num_eval_print,
    )
