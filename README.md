# [ICLR 2027]: Reliability-Aware Temporal Multimodal Fusion of LiDAR and 4D Radar for Adverse-Weather 3D Object Detection
🎈🎈🎈[![arXiv Paper](https://img.shields.io/badge/arXiv-Paper-brightgreen)](https://arxiv.org/abs/2612.41717) Congratulations to our TMF paper was accepted by **the Fifteenth International Conference on Learning Representations (ICLR 2027)**.
<p align="center">
  <img src="./assets/overview.png" alt="Overview of the TMF framework" width="63%">
  <img src="./assets/video.gif" alt="ICLR 2027" width="35.5%">
</p>


# Introduction
👋 This is the official repository for **ICLR2027** - **TMF**.

This repo is also a codebase for LiDAR-4D radar fusion based 3D object detection on the K-Radar dataset!

# Based on K-Radar dataset

## Installion

This code is primarily based on [K-Radar](https://github.com/kaist-avelab/K-Radar).

### 1. Clone (or download) the source code

```bash
git clone https://github.com/Odyssey1217/TMF.git 
cd TMF
```

### 2. Create conda environment and set up the base dependencies

```bash
conda create --name tmf python=3.8.20 pip
conda activate tmf
python -m pip install "torch==1.10.1+cu111" "torchvision==0.11.2+cu111" "torchaudio==0.10.1+cu111" --extra-index-url https://download.pytorch.org/whl/cu111
python -m pip install "spconv-cu111==2.1.25" "cumm-cu111==0.2.9"
```

### 3. Install pcdet

```bash
python setup.py develop
```

### 4. Install required environment

```bash
pip install -r requirements.txt
```

## Getting Started

The dataset and model configurations are available for [V1.0, single-class detection](https://github.com/Odyssey1217/TMF/blob/main/K-Radar-main-repo/configs/cfg_PP_TMF_v1.0.yml) and [V2.0, two-class detection](https://github.com/Odyssey1217/TMF/blob/main/K-Radar-main-repo/configs/cfg_PP_TMF_v2.0.yml).

## K-Radar Dataset Preparation

TMF reads K-Radar data by sequence. The layout below follows the dataset and project directories used in our training setup.

### 1. K-Radar Dataset Preparation

1. Download the required sequence data from the [official K-Radar dataset](https://drive.google.com/drive/folders/1IfKu-jKB1InBXmfacjMKQ4qTm8jiHrG_). See the [K-Radar dataset documentation](https://github.com/kaist-avelab/K-Radar/blob/main/docs/dataset.md) for the directory structure.

2. Download the preprocessed sparse radar data required by your configuration:
   - [Sparse radar point clouds generated from polar radar tensors](https://drive.google.com/drive/folders/1NvAcq2nnIUWXSOdY5sWOHXv2NvSfGLnZ)
   - [Wide-range sparse radar data generated from Cartesian radar cubes](https://drive.google.com/drive/folders/1r0Q8XPcQuc2AXSIOmSZUQsHezcrKc46R)

3. Download the **K-Radar V2.1 annotations** (`kradar_revised_label_v2_1.zip`)
   from the `tools/revise_label` directory of the official K-Radar repository.
   Both TMF configurations use the same V2.1 annotations.
   See the [official K-Radar label documentation](https://github.com/kaist-avelab/K-Radar/blob/main/docs/dataset.md#revising-k-radar-label).

4. Extract the archives and update the dataset and annotation paths in
   the configuration for your detection setting:
   - [TMF V1.0](https://github.com/Odyssey1217/TMF/blob/main/K-Radar-main-repo/configs/cfg_PP_TMF_v1.0.yml) — single-class detection (Sedan).
   - [TMF V2.0](https://github.com/Odyssey1217/TMF/blob/main/K-Radar-main-repo/configs/cfg_PP_TMF_v2.0.yml) — two-class detection (Sedan and Bus or Truck).

### 2. Dataset structure

#### Dataset root

The K-Radar dataset root contains 58 sequence directories and a separate directory for preprocessed sparse 4D radar point clouds.

```text
./data/K-Radar-dataset/
├── 1/
├── 2/
├── ...
├── 58/
├── sparse_radar_tensor_wide_range/
├── gt_database_v1_1/
├── gt_database_v2_0/
├── kradar_dbinfos_v1_1.pkl
├── kradar_dbinfos_v2_0.pkl
├── lidar_for_v/
├── lidar_for_v_all/
└── radar_for_v_all/
```

#### Sequence structure

Sequence `1` is shown below. TMF reads the 64-beam LiDAR point clouds from `os2-64/`, the Radar–LiDAR calibration from `info_calib/`, and the sequence conditions from `description.txt`. The original filenames in `info_label/` are used to look up the split and the corresponding revised annotations.

```text
./data/K-Radar-dataset/1/
├── cam-front/
│   ├── cam-front_00002.png
│   └── ...
├── cam-left/
├── cam-rear/
├── cam-right/
├── info_calib/
│   └── calib_radar_lidar.txt
├── info_label/
│   ├── 00033_00001.txt
│   └── ...
├── os1-128/
│   ├── os1-128_00001.pcd
│   └── ...
├── os2-64/
│   ├── os2-64_00001.pcd
│   └── ...
├── time_info/
│   ├── os2-64.txt
│   ├── cam-front.txt
│   └── ...
└── description.txt
```

#### Sparse 4D radar point clouds

The `rtnh_wider_1p_1/` directory contains one `.npy` file per radar frame. The data loader uses the sequence poses to align historical radar frames to the current frame and appends a relative time feature during loading.

```text
./data/K-Radar-dataset/sparse_radar_tensor_wide_range/
└── rtnh_wider_1p_1/
    ├── 1/
    │   ├── sprdr_00033.npy
    │   └── ...
    ├── 2/
    ├── ...
    └── 58/
```

#### Splits, revised annotations, and poses

Training and testing share the same sequence directories. Each line in `train.txt` or `test.txt` records a sample as `sequence_id,label_filename`. Both TMF configurations use the K-Radar **v2.1** annotations.

```text
/home/gwk/
├── TMF-main/
│   └── K-Radar-main-repo/
│       ├── resources/
│       │   └── split/
│       │       ├── train.txt
│       │       └── test.txt
│       └── tools/
│           └── revise_label/
│               ├── kradar_revised_label_v1_1/
│               │   ├── 1_info_label_revised/
│               │   └── ...
│               └── kradar_revised_label_v2_1/
│                   └── KRadar_revised_visibility/
│                       ├── 1/
│                       │   ├── 00033_00001.txt
│                       │   └── ...
│                       ├── 2/
│                       ├── ...
│                       └── 58/
└── odometry/
    └── gt/
        ├── gt_01.txt
        ├── gt_02.txt
        ├── ...
        └── gt_58.txt
```

For example, the split entry `1,00033_00001.txt` refers to these files:

| Input | Path relative to its data directory |
| --- | --- |
| LiDAR point cloud | `1/os2-64/os2-64_00001.pcd` |
| Sparse radar point cloud | `1/sprdr_00033.npy` |
| Revised v2.1 annotation | `1/00033_00001.txt` |
| Sequence poses | `gt_01.txt` |


## Training & Testing

### 1. Pretrained model weight

The pretrained model weight can be found in [v1.0](https://huggingface.co/weikanggu/TMF/blob/main/v1.0.pt) and [v2.0](https://huggingface.co/weikanggu/TMF/blob/main/v2.0.pt).

### 2. Train a model

Train with a single GPU:

```bash
python main_train_0.py
```

Train with multiple GPUs:

```bash
CUDA_VISIBLE_DEVICES=1,2 python -m torch.distributed.launch --nproc_per_node=2 --master_port=29502 main_train_0.py
```

### 3. Test and evaluate a model

Test with a single GPU:

```bash
python main_cond_0.py
```

Test with multiple GPUs:

```bash
CUDA_VISIBLE_DEVICES=1,2 python -m torch.distributed.launch --nproc_per_node=2 --master_port=29502 main_cond_0.py
```

<p align="center">
  <img src="./assets/visual.png" alt="Overview of the TMF framework" width="800">
</p>

# Citation

If you are using our project for your research, please cite the following paper:

```bash
@misc{tmf,
      title={Reliability-Aware Temporal Multimodal Fusion of LiDAR and 4D Radar for Adverse-Weather 3D Object Detection}, 
      author={Weikang Gu, Hongwei Lin, Xiaolu Chen, Xun Huang, Zhihong Liu, Chenglu Wen, and Cheng Wang},
      year={2026},
      eprint={2612.41717},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.41717}, 
}
```

# Acknowledgements

Thank for the excellent 3D object detection codebases [OpenPCDet](https://github.com/open-mmlab/OpenPCDet).

Thank for the excellent 4D radar dataset [K-Radar](https://github.com/kaist-avelab/K-Radar) Dataset to download dataset.

