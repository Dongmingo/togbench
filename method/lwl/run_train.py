#!/usr/bin/env python
"""Launch an OminiControl training module with the cuDNN SDPA backend disabled.

torch 2.11's cuDNN attention backend failed in the backward pass of this trainer
(illegal memory access); the flash / memory-efficient backends work.

  cd <OminiControl checkout> && OMINI_CONFIG=configs/lwl_w3.yaml \
      python run_train.py omini.train_flux.train_aitod_roiw
"""
import runpy, sys
import torch

torch.backends.cuda.enable_cudnn_sdp(False)
runpy.run_module(sys.argv[1], run_name="__main__")
