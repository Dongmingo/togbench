"""
OminiControl LoRA training for AI-TOD-v2: bbox-mask -> aerial image.

Condition  : precomputed bbox mask image  (white or class-colored)
Target     : original aerial image
Prompt     : class-grounded caption (generate_prompt.py output)

Spatially aligned condition (position_delta = [0,0], position_scale = 1.0):
the bbox at location X drives object generation at location X.

Run (TOGBench baseline; see method/README.md):
    CUDA_VISIBLE_DEVICES=0 OMINI_CONFIG=configs/baseline.yaml \
        python run_train.py omini.train_flux.train_aitod_bbox
"""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from .trainer import OminiModel, get_config, train
from ..pipeline.flux_omini import Condition, generate


# ============================================================
# Dataset
# ============================================================

class AitodBBoxDataset(Dataset):
    """(target image, bbox-mask condition, caption) triples from local disk."""

    def __init__(
        self,
        image_dir,
        condition_dir,
        caption_dir,
        condition_size=(512, 512),
        target_size=(512, 512),
        condition_type: str = "bbox",
        drop_text_prob: float = 0.1,
        drop_image_prob: float = 0.1,
        position_scale: float = 1.0,
        limit: int = 0,
    ):
        self.image_dir = Path(image_dir)
        self.condition_dir = Path(condition_dir)
        self.caption_dir = Path(caption_dir)
        self.condition_size = tuple(condition_size)
        self.target_size = tuple(target_size)
        self.condition_type = condition_type
        self.drop_text_prob = drop_text_prob
        self.drop_image_prob = drop_image_prob
        self.position_scale = position_scale
        self.to_tensor = T.ToTensor()

        # samples = caption stems that have a matching image and condition file
        self.samples = []
        for cap_path in sorted(self.caption_dir.glob("*.json")):
            stem = cap_path.stem
            img_path = self.image_dir / f"{stem}.png"
            cond_path = self.condition_dir / f"{stem}.png"
            if img_path.exists() and cond_path.exists():
                self.samples.append((stem, img_path, cond_path, cap_path))
        if limit:
            self.samples = self.samples[:limit]
        if not self.samples:
            raise RuntimeError(
                f"No samples found. caption_dir={caption_dir}, "
                f"image_dir={image_dir}, condition_dir={condition_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        stem, img_path, cond_path, cap_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB").resize(self.target_size)
        condition_img = Image.open(cond_path).convert("RGB").resize(
            self.condition_size)
        description = json.load(open(cap_path)).get("prompt", "")

        position_delta = np.array([0, 0])

        if random.random() < self.drop_text_prob:
            description = ""
        if random.random() < self.drop_image_prob:
            condition_img = Image.new("RGB", self.condition_size, (0, 0, 0))

        out = {
            "image": self.to_tensor(image),
            "condition_0": self.to_tensor(condition_img),
            "condition_type_0": self.condition_type,
            "position_delta_0": position_delta,
            "description": description,
        }
        if self.position_scale != 1.0:
            out["position_scale_0"] = self.position_scale
        return out


# ============================================================
# Validation sample generation
# ============================================================

def _pick_val_samples(ds_cfg):
    """Pick N validation stems with a fixed seed."""
    cap_dir = Path(ds_cfg["val_caption_dir"])
    stems = sorted(p.stem for p in cap_dir.glob("*.json"))
    n = ds_cfg.get("val_num_samples", 2)
    rng = random.Random(ds_cfg.get("val_seed", 42))
    if len(stems) <= n:
        return stems
    return rng.sample(stems, n)


@torch.no_grad()
def test_function(model, save_path, file_name):
    cfg = model.training_config
    ds_cfg = cfg["dataset"]
    condition_size = tuple(ds_cfg["condition_size"])
    target_size = tuple(ds_cfg["target_size"])
    position_scale = ds_cfg.get("position_scale", 1.0)
    position_delta = ds_cfg.get("position_delta", [0, 0])
    adapter = model.adapter_names[2]  # condition-branch LoRA ("default")

    # pick the validation samples once and reuse them (comparable across steps)
    if not hasattr(model, "_val_samples"):
        model._val_samples = _pick_val_samples(ds_cfg)
        print(f"[val] samples: {model._val_samples}")

    img_dir = Path(ds_cfg["val_image_dir"])
    cond_dir = Path(ds_cfg["val_condition_dir"])
    cap_dir = Path(ds_cfg["val_caption_dir"])

    os.makedirs(save_path, exist_ok=True)

    # record the validation prompts next to the samples
    val_prompts = {}
    for stem in model._val_samples:
        rec = json.load(open(cap_dir / f"{stem}.json"))
        val_prompts[stem] = {"prompt": rec.get("prompt", ""),
                             "classes": rec.get("classes", {})}
    with open(os.path.join(save_path, "val_prompts.json"), "w") as f:
        json.dump(val_prompts, f, ensure_ascii=False, indent=2)

    for k, stem in enumerate(model._val_samples):
        cond_img = Image.open(cond_dir / f"{stem}.png").convert("RGB").resize(
            condition_size)
        prompt = val_prompts[stem]["prompt"]

        condition = Condition(cond_img, adapter, position_delta, position_scale)
        generator = torch.Generator(device=model.device).manual_seed(42)
        res = generate(
            model.flux_pipe,
            prompt=prompt,
            conditions=[condition],
            height=target_size[1],
            width=target_size[0],
            num_inference_steps=ds_cfg.get("val_steps", 28),
            generator=generator,
        )
        gen_img = res.images[0]

        # composite: [condition | generated | ground-truth]
        gt_img = Image.open(img_dir / f"{stem}.png").convert("RGB").resize(
            target_size)
        W, H = target_size
        canvas = Image.new("RGB", (W * 3, H), (255, 255, 255))
        canvas.paste(cond_img.resize(target_size), (0, 0))
        canvas.paste(gen_img, (W, 0))
        canvas.paste(gt_img, (W * 2, 0))
        canvas.save(os.path.join(save_path, f"{file_name}_val{k}_{stem}.png"))


# ============================================================
# Main
# ============================================================

def main():
    config = get_config()
    training_config = config["train"]
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))

    ds_cfg = training_config["dataset"]
    dataset = AitodBBoxDataset(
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
    )
    print(f"Dataset: {len(dataset)} samples from {ds_cfg['caption_dir']}")
    print(f"Condition: {ds_cfg['condition_dir']}")

    trainable_model = OminiModel(
        flux_pipe_id=config["flux_path"],
        lora_config=training_config["lora_config"],
        device="cuda",
        dtype=getattr(torch, config["dtype"]),
        optimizer_config=training_config["optimizer"],
        model_config=config.get("model", {}),
        gradient_checkpointing=training_config.get("gradient_checkpointing", False),
    )

    train(dataset, trainable_model, config, test_function)


if __name__ == "__main__":
    main()
