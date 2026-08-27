# UGLF

**UGLF: Towards A Unified Generative Framework for Light Field Reconstruction** (ECCV Workshop 2026)

A unified diffusion-based framework for three light field (LF) tasks — Spatial Super-Resolution, Angular Super-Resolution, and Reflection Removal — trained through a two-stage adapter pipeline with DPO fine-tuning.

## Environment

CUDA 11.3+

```bash
pip install torch torchvision
pip install opencv-python scikit-image h5py matplotlib einops xlwt tensorboard \
            diffusers accelerate timm==0.6.12 transformers lpips pyiqa
```

`lpips` / `pyiqa` are only needed by the DPO scorer in Stage 2; Stage 1 runs without them.

## Data Preparation

Download processed training data ([Link](https://pan.baidu.com/s/1LSmRowQE3fG4NW7CCJdiPw), pwd: cbix), or generate it:

### 1. Download datasets
- [BasicLFSR](https://github.com/ZhengyuLiang24/BasicLFSR)
- [HCInew](https://lightfield-analysis.uni-konstanz.de/)
- [UrbanLF-syn](https://github.com/HAWKEYE-Group/UrbanLF)
- [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

### 2. Obtain monocular disparities (MiDaS)
Put MiDaS checkpoint into `/MidaS/weights`, input images into `/MidaS/input`, run `MidaS/run.py`, then rescale disparities to the GT range of the target dataset.

### 3. Preprocess
```bash
python DataProcessing/Generate_Data_for_Training_rgbd.py
```

## Architecture

The model (`UnifiedDistgUNet`) consists of:
- **Backbone**: Frozen pre-trained diffusion U-Net (DistgUNet)
- **DA** (Degradation Adapter): Task-specific lightweight ResNets (ResNet_SSR / ResNet_ASR / ResNet_RR) that encode the LR condition
- **GDA** (Geometry-aware Downsampling Adapter): Task-specific MoE modules injected into the U-Net encoder path, providing geometry-aware features via EPI-based routing
- **TUA** (Task-collaborative Upsampling Adapter): Task-shared MoE modules injected into the U-Net decoder path, with CLIP-initialized task embeddings for routing

## Training Pipeline

Training is split into two stages:

### Stage 1: Train TUA + DA (GDA frozen at zero)

| Component | Status |
|-----------|--------|
| Backbone | Frozen |
| DA | **Trainable** |
| TUA | **Trainable** |
| GDA | Zeroed, Frozen |

The model first learns task-specific degradation encoding (DA) and task-collaborative upsampling (TUA) without geometry guidance. GDA parameters are initialized to zero so GDA has no effect during this stage.

```bash
bash run_stage1.sh
```

Config: [`config_stage1.yaml`](config_stage1.yaml)

### Stage 2: Jointly train DA + TUA + GDA with DPO

| Component | Status |
|-----------|--------|
| Backbone | Frozen |
| DA | **Trainable** |
| TUA | **Trainable** |
| GDA | **Trainable** |

Starting from the Stage 1 checkpoint, all three adapter modules are jointly optimized. Additionally, DPO (Direct Preference Optimization) is applied using a frozen disparity estimator to score geometry consistency of generated samples.

The DPO scorer uses a frozen `disp_estimator` to compare candidates' disparity maps against GT — the candidate with lowest disparity L1 error is the winner.

```bash
bash run_stage2.sh
```

Config: [`config_stage2.yaml`](config_stage2.yaml)

DPO can be disabled by setting `use_dpo: false` in the config.

## Inference

Download pretrained checkpoints ([Link](https://pan.baidu.com/s/1LSmRowQE3fG4NW7CCJdiPw), pwd: cbix).

Prepare test data and run:
```bash
python MainCondition.py config_eval.yaml
```

The `state` field in the eval config should be one of: `eval_SR`, `eval_AR`, `eval_RR`.

## Repository Layout

```
.
├── MainCondition.py                     # Entry point (dispatches by config state)
├── config_stage1.yaml                   # Stage 1 config
├── config_stage2.yaml                   # Stage 2 config (with DPO)
├── run_stage1.sh                        # Launch Stage 1
├── run_stage2.sh                        # Launch Stage 2
├── DiffusionFreeGuidance/
│   ├── TrainCondition_unified.py        # Two-stage training (Stage 1 & Stage 2 + DPO)
│   ├── LFModelCondition.py              # DistgUNet backbone
│   ├── DiffusionCondition.py            # Gaussian diffusion trainer
│   ├── EvalCondition.py                 # Inference
│   ├── adapter_DA.py                    # DA modules (ResNet_SSR / ASR / RR)
│   ├── gda_moe.py                       # GDA (Geometry-aware Downsampling Adapter)
│   ├── tua_moe.py                       # TUA (Task-collaborative Upsampling Adapter)
│   ├── SR_module.py                     # Spatial SR components
│   ├── utils.py                         # Metrics and helpers
│   └── utils_datasets.py               # Dataset classes
└── DataProcessing/                      # H5 dataset generators
```

## Acknowledgements

This repository builds upon [BasicLFSR](https://github.com/ZhengyuLiang24/BasicLFSR) and [DDPM](https://github.com/zoubohao/DenoisingDiffusionProbabilityModel-ddpm-). Thanks for their data and open source code.
