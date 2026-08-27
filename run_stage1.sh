#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1

# Stage 1: Train TUA + DA, GDA zeroed and frozen
accelerate launch --multi_gpu --main_process_port 29560 MainCondition.py config_stage1.yaml
