"""Layout-Weighted Loss (TOGBench, Sec. 5.2): OminiControl LoRA training on AI-TOD-v2.

Identical to train_aitod_bbox.py except for ONE thing: the loss is a ROI-weighted mean instead of
a flat mean, with weight W on the tokens covered by a GT box and 1 on background tokens:

    L = sum_i w_i * ||pred_i - target_i||^2 / sum_i w_i ,   w_i = W (box token) or 1 (background)

The weighted MEAN (not sum) keeps the gradient scale comparable to the baseline, which matters
because Prodigy adapts the learning rate from that scale.

The paper uses W=3 (train.roi_weight) on the 16 px token grid with no dilation
(train.dataset.roi_dilate: 0), which covers about 1.5% of the grid on AI-TOD.

Run (see method/README.md):
    CUDA_VISIBLE_DEVICES=0 OMINI_CONFIG=configs/lwl_w3.yaml \
        python run_train.py omini.train_flux.train_aitod_roiw
"""

import json
import math
import os
from collections import defaultdict

import numpy as np
import torch

from .trainer import OminiModel, get_config, train
from .train_aitod_bbox import AitodBBoxDataset, test_function
from ..pipeline.flux_omini import transformer_forward, encode_images


GRID = 48  # 48 * 16px = 768px condition canvas -> 2304 tokens


# ============================================================
# ROI mask: GT boxes (800px coords) -> [GRID, GRID] token grid
# ============================================================

def coarse_roi_mask(bxs_800, grid=GRID, dilate=1):
    px = grid * 16                      # 768
    sc = px / 800.0                     # 800px GT -> 768px canvas
    m = torch.zeros(grid, grid, dtype=torch.bool)
    for (x, y, w, h) in bxs_800:
        x, y, w, h = x * sc, y * sc, w * sc, h * sc
        r0 = max(int(y // 16) - dilate, 0)
        r1 = min(int(math.ceil((y + h) / 16)) + dilate, grid)
        c0 = max(int(x // 16) - dilate, 0)
        c1 = min(int(math.ceil((x + w) / 16)) + dilate, grid)
        m[r0:r1, c0:c1] = True
    return m


def load_boxes(ann_path):
    d = json.load(open(ann_path))
    id2n = {im["id"]: os.path.splitext(im["file_name"])[0] for im in d["images"]}
    boxes = defaultdict(list)
    for a in d["annotations"]:
        boxes[id2n[a["image_id"]]].append(a["bbox"])     # [x, y, w, h] in 800px coords
    return boxes


class AitodBBoxROIDataset(AitodBBoxDataset):
    """baseline dataset + one extra field: roi2d [GRID, GRID] bool."""

    def __init__(self, *args, train_ann=None, dilate=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.boxes = load_boxes(train_ann)
        self.dilate = dilate

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        stem = self.samples[idx][0]
        out["roi2d"] = coarse_roi_mask(self.boxes.get(stem, []), GRID, self.dilate)
        return out


# ============================================================
# Model: baseline training_step with the loss swapped
# ============================================================

class ROIWModel(OminiModel):
    def __init__(self, *args, roi_weight=10.0, **kwargs):
        self.roi_weight = float(roi_weight)
        super().__init__(*args, **kwargs)

    def training_step(self, batch, batch_idx):
        imgs, prompts = batch["image"], batch["description"]
        image_latent_mask = batch.get("image_latent_mask", None)

        conditions, position_deltas, position_scales, latent_masks = [], [], [], []
        for i in range(1000):
            if f"condition_{i}" not in batch:
                break
            conditions.append(batch[f"condition_{i}"])
            position_deltas.append(batch.get(f"position_delta_{i}", [[0, 0]]))
            position_scales.append(batch.get(f"position_scale_{i}", [1.0])[0])
            latent_masks.append(batch.get(f"condition_latent_mask_{i}", None))

        with torch.no_grad():
            x_0, img_ids = encode_images(self.flux_pipe, imgs)

            (
                prompt_embeds,
                pooled_prompt_embeds,
                text_ids,
            ) = self.flux_pipe.encode_prompt(
                prompt=prompts,
                prompt_2=None,
                prompt_embeds=None,
                pooled_prompt_embeds=None,
                device=self.flux_pipe.device,
                num_images_per_prompt=1,
                max_sequence_length=self.model_config.get("max_sequence_length", 512),
                lora_scale=None,
            )

            t = torch.sigmoid(torch.randn((imgs.shape[0],), device=self.device))
            x_1 = torch.randn_like(x_0).to(self.device)
            t_ = t.unsqueeze(1).unsqueeze(1)
            x_t = ((1 - t_) * x_0 + t_ * x_1).to(self.dtype)
            if image_latent_mask is not None:
                x_0 = x_0[:, image_latent_mask[0]]
                x_1 = x_1[:, image_latent_mask[0]]
                x_t = x_t[:, image_latent_mask[0]]
                img_ids = img_ids[image_latent_mask[0]]

            condition_latents, condition_ids = [], []
            for cond, p_delta, p_scale, latent_mask in zip(
                conditions, position_deltas, position_scales, latent_masks
            ):
                c_latents, c_ids = encode_images(self.flux_pipe, cond)
                if p_scale != 1.0:
                    scale_bias = (p_scale - 1.0) / 2
                    c_ids[:, 1:] *= p_scale
                    c_ids[:, 1:] += scale_bias
                c_ids[:, 1] += p_delta[0][0]
                c_ids[:, 2] += p_delta[0][1]
                if len(p_delta) > 1:
                    print("Warning: only the first position delta is used.")
                if latent_mask is not None:
                    c_latents, c_ids = c_latents[latent_mask], c_ids[latent_mask[0]]
                condition_latents.append(c_latents)
                condition_ids.append(c_ids)

            guidance = (
                torch.ones_like(t).to(self.device)
                if self.transformer.config.guidance_embeds
                else None
            )

        branch_n = 2 + len(conditions)
        group_mask = torch.ones([branch_n, branch_n], dtype=torch.bool).to(self.device)
        group_mask[2:, 2:] = torch.diag(torch.tensor([1] * len(conditions)))
        if self.model_config.get("independent_condition", False):
            group_mask[2:, :2] = False

        transformer_out = transformer_forward(
            self.transformer,
            image_features=[x_t, *(condition_latents)],
            text_features=[prompt_embeds],
            img_ids=[img_ids, *(condition_ids)],
            txt_ids=[text_ids],
            timesteps=[t, t] + [torch.zeros_like(t)] * len(conditions),
            pooled_projections=[pooled_prompt_embeds] * branch_n,
            guidances=[guidance] * branch_n,
            adapters=self.adapter_names,
            return_dict=False,
            group_mask=group_mask,
        )
        pred = transformer_out[0]

        # ---- the only difference from the baseline: ROI-weighted mean instead of flat mean ----
        target = x_1 - x_0                                              # [B, 2304, 64]
        err = (pred.float() - target.float()).pow(2).mean(dim=-1)       # [B, 2304] per-token MSE
        roi = batch["roi2d"].reshape(imgs.shape[0], -1).to(err.device)  # [B, 2304] bool
        w = torch.where(roi, self.roi_weight, 1.0).to(err.dtype)
        step_loss = (w * err).sum() / w.sum()                           # baseline: err.mean()
        # ---------------------------------------------------------------------------------------

        self.last_t = t.mean().item()
        self.log_loss = (
            step_loss.item()
            if not hasattr(self, "log_loss")
            else self.log_loss * 0.95 + step_loss.item() * 0.05
        )
        return step_loss


# ============================================================
# Main
# ============================================================

def main():
    config = get_config()
    training_config = config["train"]
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))

    ds_cfg = training_config["dataset"]
    dataset = AitodBBoxROIDataset(
        image_dir=ds_cfg["image_dir"],
        condition_dir=ds_cfg["condition_dir"],
        caption_dir=ds_cfg["caption_dir"],
        condition_size=ds_cfg.get("condition_size", (512, 512)),
        target_size=ds_cfg.get("target_size", (512, 512)),
        condition_type=training_config.get("condition_type", "bbox"),
        drop_text_prob=ds_cfg.get("drop_text_prob", 0.1),
        drop_image_prob=ds_cfg.get("drop_image_prob", 0.1),
        position_scale=ds_cfg.get("position_scale", 1.0),
        limit=ds_cfg.get("limit", 0),
        train_ann=ds_cfg["train_ann"],
        dilate=ds_cfg.get("roi_dilate", 1),
    )

    # Diagnostic: did the weighting actually land where we think it did?
    W = training_config.get("roi_weight", 10.0)
    # Diagnostic only (estimated on the first 400 samples); training uses dataset.dilate.
    frac = float(np.mean([coarse_roi_mask(dataset.boxes.get(s[0], []), GRID,
                                          dataset.dilate).float().mean()
                          for s in dataset.samples[:400]]))
    share = W * frac / (W * frac + (1 - frac))
    print(f"Dataset: {len(dataset)} samples | dilate={dataset.dilate} | "
          f"ROI token fraction {frac:.1%} (first 400 samples) "
          f"({frac * GRID * GRID:.0f} of {GRID * GRID}) | W={W:g} -> ROI loss share {share:.1%}",
          flush=True)
    print(f"Condition: {ds_cfg['condition_dir']}", flush=True)

    trainable_model = ROIWModel(
        flux_pipe_id=config["flux_path"],
        lora_config=training_config["lora_config"],
        device="cuda",
        dtype=getattr(torch, config["dtype"]),
        optimizer_config=training_config["optimizer"],
        model_config=config.get("model", {}),
        gradient_checkpointing=training_config.get("gradient_checkpointing", False),
        roi_weight=W,
    )

    train(dataset, trainable_model, config, test_function)


if __name__ == "__main__":
    main()
