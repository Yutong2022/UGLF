#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1

# Stage 2: Jointly train DA + TUA + GDA
accelerate launch --multi_gpu --main_process_port 29560 MainCondition.py config_stage2.yaml
