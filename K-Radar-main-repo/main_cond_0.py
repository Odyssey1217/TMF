'''
* Copyright (c) AVELab, KAIST. All rights reserved.
* author: Donghee Paek & Kevin Tirta Wijaya, AVELab, KAIST
* e-mail: donghee.paek@kaist.ac.kr, kevin.tirta@kaist.ac.kr
'''
import warnings
warnings.filterwarnings("ignore")
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.optim as optim
import torch.nn as nn
import torch.distributed as dist
from datetime import timedelta

import argparse
from pathlib import Path

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'


def init_dist_pytorch():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',default = 0 , type=int)
    parser.add_argument('--nproc_per_node',default = 0 , type=int)
    parser.add_argument('--nnode',default = 0 , type=int)
    parser.add_argument('--local_rank', default = -1 ,type=int)
    parser.add_argument('--tag', default = 'tmf',type=str)
    parser.add_argument('--cfg_file', default = '/home/gwk/TMF-main/K-Radar-main-repo/configs/cfg_PP_TMF_v1.0.yml',type=str)
    parser.add_argument('--lidar-bev-stats-only', action='store_true',
                        help='Export paired LiDAR BEV statistics without running the detection head/AP evaluation.')
    parser.add_argument('--checkpoint', default=None, help='Trained .pt/.pth checkpoint path.')
    parser.add_argument('--epoch', type=int, default=None,
                        help='One checkpoint epoch; BEV-only mode defaults to 32 when no checkpoint path is given.')
    parser.add_argument('--bev-max-frames', type=int, default=None,
                        help='Optional test prefix for a smoke run; omit for the full test set.')
    parser.add_argument('--bev-output-dir', default=None,
                        help='New output directory for BEV-only mode; existing directories are not overwritten.')
    args = parser.parse_args()
    if args.local_rank == -1:
        return -1, args
    else:
        
        num_gpus = torch.cuda.device_count()
        torch.cuda.set_device(args.local_rank % num_gpus)
        torch.cuda.empty_cache()
        dist.init_process_group(
            backend="nccl",
            rank=args.local_rank,
            world_size=num_gpus
        )
        rank = dist.get_rank()
        return rank, args

if __name__ == '__main__':
    rank, args = init_dist_pytorch()
    PATH_CONFIG, tag = args.cfg_file, args.tag
    if args.checkpoint:
        epoch = args.epoch
        stem = Path(args.checkpoint).stem
        if epoch is None and stem.startswith('model_') and stem[6:].isdigit():
            epoch = int(stem[6:])
        checkpoints = [(epoch, Path(args.checkpoint))]
    else:
        epochs = [args.epoch] if args.epoch is not None else (
            [32] if args.lidar_bev_stats_only else range(26, 35))
        model_dir = Path(__file__).resolve().parent / 'logs' / Path(PATH_CONFIG).stem / ('train_' + tag) / 'models'
        checkpoints = [(epoch, model_dir / ('model_%s.pt' % epoch)) for epoch in epochs]
    missing = [str(path) for _, path in checkpoints if not path.is_file()]
    if missing:
        raise FileNotFoundError('Trained checkpoint not found: %s. Supply --checkpoint with its actual path.' % missing[0])
    if args.bev_output_dir and Path(args.bev_output_dir).exists():
        raise FileExistsError('BEV output directory already exists: %s' % args.bev_output_dir)
    from pipelines.pipeline_detection_v1_0 import PipelineDetection_v1_0
    pline = PipelineDetection_v1_0(path_cfg=PATH_CONFIG, mode='test', rank = rank, tag = tag)
    for epoch, path_model in checkpoints:
        PATH_MODEL = str(path_model)
        print(PATH_MODEL)
        collect_with_ap = pline.cfg.get('LIDAR_BEV_STATS', {}).get('ENABLED', False)
        pline.load_dict_model(PATH_MODEL, is_strict=args.lidar_bev_stats_only or collect_with_ap)
        print('* Start resume, path_state_dict =  ', PATH_MODEL)
        pline.network.eval()
        if args.lidar_bev_stats_only:
            pline.collect_lidar_bev_stats(epoch, args.bev_max_frames, args.bev_output_dir)
        else:
            pline.validate_kitti_conditional(epoch = epoch, list_conf_thr=[0.1,0.2,0.3], is_subset=False, is_print_memory=False)
