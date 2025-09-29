from functools import partial
import os
import argparse
import yaml
import copy
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torchvision.utils as vutils

from guided_diffusion.condition_methods import get_conditioning_method_with_contra
from guided_diffusion.measurements import get_noise, get_operator
from guided_diffusion.unet import create_model
from guided_diffusion.gaussian_diffusion import create_sampler
from util.logger import get_logger
from PIL import Image
from torch.utils.data import DataLoader
from contrastive.models.encoders import ViTEncoder64 
# NEW: use the 20-overlays eval dataset
from contrastive.data.dataset import FloorplanTrajectoryDataset_SupCon_Eval

def load_yaml(file_path: str) -> dict:
    with open(file_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config

def compare_model_weights(model, frozen_state):
    for name, param in model.named_parameters():
        if name in frozen_state:
            ref_param = frozen_state[name].to(param.device)  # ensure same device
            if not torch.allclose(param.data, ref_param.data, atol=1e-6):
                print(f"{name} has changed!")
            else:
                print(f"{name} is unchanged.")
        else:
            print(f"{name} not found in reference state.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_config', type=str)
    parser.add_argument('--diffusion_config', type=str)
    parser.add_argument('--task_config', type=str)
    parser.add_argument('--gpu', type=int, default=7)
    parser.add_argument('--save_dir', type=str, default='./results')
    parser.add_argument('--inference_ckpt', type=str, help='Path to checkpoint for inference', default='')
    # optional: batch size for H5 files
    parser.add_argument('--batch_size', type=int, default=1)
    args = parser.parse_args()

    # logger
    logger = get_logger()

    # Device
    device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device set to {device_str}.")
    device = torch.device(device_str)
    print(device)

    # Load configurations
    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)
    task_config = load_yaml(args.task_config)

    # Load diffusion model
    model = create_model(**model_config)
    frozen_state = copy.deepcopy(dict(model.named_parameters()))
    model = model.to(device)
    model.eval()

    # Prepare Operator and noise (if used inside cond fn)
    measure_config = task_config['measurement']

    # Load contrastive encoders
    embed_dim = 256
    ckpt_path = "contrastive/logs_sch_losses/contrastive_bs_496_emb_256_lalign_1.0_luni_0.0_lsupcon_1.0_lt2f_0.5_alpha_1.0_wtasone_True_tau_0.08_taulr_0.0001_learnTau_True_tauMin_0.01_tauMax_0.15_20250913_234312/checkpoints/best.pth"  # SupCon -> Align
    model_f = ViTEncoder64(in_channels=1, embed_dim=embed_dim).to(device)
    model_t = ViTEncoder64(in_channels=1, embed_dim=embed_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model_f.load_state_dict(ckpt["model_floor_state_dict"])
    model_t.load_state_dict(ckpt["model_traj_state_dict"])
    model_f.eval()
    model_t.eval()
    for param in model_t.parameters():
        param.requires_grad = False

    noiser = get_noise(**measure_config['noise'])
    logger.info(f"Operation: {measure_config['operator']['name']} / Noise: {measure_config['noise']['name']}")

    # Conditioning method (with contra encoders)
    cond_config = task_config['conditioning']
    cond_method = get_conditioning_method_with_contra(
        cond_config['method'], noiser, model_t, model_f, **cond_config['params']
    )
    measurement_cond_fn = cond_method.conditioning
    logger.info(f"Conditioning method : {task_config['conditioning']['method']}")

    # Diffusion sampler
    sampler = create_sampler(**diffusion_config)
    sample_fn = partial(sampler.p_sample_loop, model=model, measurement_cond_fn=measurement_cond_fn)

    # Working directory
    out_path = os.path.join(args.save_dir, measure_config['operator']['name'])
    os.makedirs(out_path, exist_ok=True)
    for img_dir in ['input', 'recon', 'progress', 'label']:
        os.makedirs(os.path.join(out_path, img_dir), exist_ok=True)

    # NEW: dataset with 20 overlays per H5
    dataset = FloorplanTrajectoryDataset_SupCon_Eval(
        h5_dir="contrastive/datasets/final_test_set_h5_with_fp",   # where your __samples.h5 live
        enforce_size=(64, 64),
        k_values= (10, 20, 30, 40),
        sets_per_k=5,
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Inference
    for batch_idx, (floorplan_b, traj20_b, meta_b) in enumerate(dataloader):
        # floorplan_b: (B, 1, 64, 64)
        # traj20_b:    (B, 20, 1, 64, 64)
        cond_method.reset_state()

        floorplan_b = floorplan_b.to(device)
        traj20_b    = traj20_b.to(device)

        B, S, C, H, W = traj20_b.shape  # S should be 20

        # Flatten the 20 overlays into batch and replicate the floorplans to match
        y = traj20_b.view(B * S, C, H, W)                          # (B*S, 1, 64, 64)
        img_rep = floorplan_b.unsqueeze(1).repeat(1, S, 1, 1, 1)   # (B, S, 1, 64, 64)
        img_rep = img_rep.view(B * S, C, H, W)                     # (B*S, 1, 64, 64)

        # Optional: add noise to the measurement maps if your pipeline expects it
        # y_n = noiser(y)
        y_n = y

        # Sample (run all 20 per file in one call)
        logger.info("Starting Conditioning with DPS....")
        x_start = torch.randn_like(img_rep).requires_grad_()       # (B*S, 1, 64, 64)
        # breakpoint()
        sample, full_image_grid = sample_fn(
                    x_start=x_start,
                    start_maps=None,
                    goal_maps=None,
                    measurement=y_n,
                    record=True,
                    save_root=out_path,
                    true_x=img_rep,
                )
        # breakpoint()
        # Save a 5x4 grid (20 tiles) for each H5 in the batch
        # meta_b is a list of dicts (len=B) from the dataset collate
        # Save a 5x4 grid (20 tiles) for each H5 in the batch, using the PNG name in the filename
        save_dir = "contrastive/evaluation_sep24/ddim_sgd_final_tune_sep24_lr0p007_iw0p0007_cdend0p9/"
        os.makedirs(save_dir, exist_ok=True)

        # -------- helper to extract a clean stem name from meta --------
        def _extract_stem(md: dict):
            # Try likely keys first
            for k in ("png_name", "png", "png_file", "image_name", "filename", "base_png"):
                if k in md and md[k]:
                    return os.path.splitext(os.path.basename(str(md[k])))[0]
            # Fallbacks
            for k in ("h5_path", "h5", "h5_name", "id", "sample_id"):
                if k in md and md[k]:
                    return os.path.splitext(os.path.basename(str(md[k])))[0]
            return None

        # meta_b is a list of length B (default collate)
        if isinstance(meta_b, (list, tuple)) and len(meta_b) == B:
            stems = [(_extract_stem(m) or f"batch{batch_idx:05d}_idx{i:02d}") for i, m in enumerate(meta_b)]
        else:
            stems = [f"batch{batch_idx:05d}_idx{i:02d}" for i in range(B)]

        img = full_image_grid

        def _prep_img(t: torch.Tensor) -> torch.Tensor:
            t = t.detach().cpu().float()
            # If in [-1, 1], map to [0, 1]
            if t.numel() > 0 and t.min() < 0:
                t = (t + 1) / 2.0
            t = t.clamp(0, 1)
            # Ensure CHW
            if t.ndim == 3:
                if t.shape[0] not in (1, 3):  # probably HWC
                    t = t.permute(2, 0, 1)
            elif t.ndim == 2:
                t = t.unsqueeze(0)  # gray -> (1,H,W)
            return t

        # Handle single grid (3D) vs batched grids (4D)
        if isinstance(img, torch.Tensor) and img.ndim == 4 and img.shape[0] == B:
            # One grid per item in the batch
            for i in range(B):
                img_i = _prep_img(img[i])
                save_path_i = os.path.join(save_dir, f"{stems[i]}_full_image_grid.png")
                vutils.save_image(img_i, save_path_i)
                print(f"Saved {save_path_i} with shape {tuple(img_i.shape)}")
        else:
            # Single grid for the whole batch (common when B==1)
            img = _prep_img(img if isinstance(img, torch.Tensor) else torch.as_tensor(img))
            stem0 = stems[0] if stems else f"batch{batch_idx:05d}"
            save_path = os.path.join(save_dir, f"{stem0}_full_image_grid.png")
            vutils.save_image(img, save_path)
            print(f"Saved {save_path} with shape {tuple(img.shape)}")

        print(f"Saved {save_path} with shape {tuple(img.shape)}")

if __name__ == '__main__':
    main()
