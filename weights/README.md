# Weights

No weights are stored in this repository. `bash weights/download.sh` fetches them from the
Hugging Face Hub ([`Dongmingo/togbench`](https://huggingface.co/Dongmingo/togbench)) into `weights/files/`
and checks them against `SHA256SUMS`.

| File | What | Used for | Size | Terms |
|---|---|---|---|---|
| `TOGBENCH_baseline_omini_step9000.safetensors` | OminiControl LoRA (r=4, alpha=4) on FLUX.1-dev, baseline loss, step 9000 | Table 1 default and CLAG rows, Table 2 left grid | 29.1 MB | FLUX.1-dev Non-Commercial (derivative) |
| `TOGBENCH_lwl_w3_omini_step9000.safetensors` | same, Layout-Weighted Loss W=3, step 9000 | Table 1 LWL and CLAG+LWL rows, Table 2 right grid | 29.1 MB | FLUX.1-dev Non-Commercial (derivative) |
| `aitod_yolo26x_best.pt` | YOLO26x fine-tuned on AI-TOD-v2 (wo_xview) | Det4 detector 1 | 118.4 MB | AGPL-3.0 (Ultralytics) |
| `aitod_dome_last.pth` | Dome-DETR (Dome-S) fine-tuned on AI-TOD-v2 (wo_xview) | Det4 detector 2 | 213.2 MB | Apache-2.0 (upstream code) |
| `aitod_dqdetr_checkpoint.pth` | DQ-DETR (5-scale) fine-tuned on AI-TOD-v2 (wo_xview) | Det4 detector 3 | 706.3 MB | upstream repo has no license file; shared for research reproduction only, attribution and takedown note on the model card |

The detectors predict 8 classes (the 7 TOGBench classes plus wind-mill, id 7, which has no layout boxes; a wind-mill detection matched to a box counts against the class axis).
Load a generator LoRA with `FluxPipeline.load_lora_weights(<file>)` (see `method/generate.py`).
