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
from contrastive.data.dataset import FloorplanTrajectoryDataset_SupCon_Eval, FloorplanTrajectoryDataset_SupCon 

# fix all random seeds
# import random
# import numpy as np
# seed_ = 43
# random.seed(seed_)
# np.random.seed(seed_)
# torch.manual_seed(seed_)
# torch.cuda.manual_seed(seed_)
# torch.cuda.manual_seed_all(seed_)
# torch.use_deterministic_algorithms(True)
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False
# torch.backends.cudnn.enabled = True  # keep this True unless debugging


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
    parser.add_argument('--gpu', type=int, default=5)
    parser.add_argument('--save_dir', type=str, default='./results')
    parser.add_argument('--inference_ckpt', type=str, help='Path to checkpoint for inference', default='')
    args = parser.parse_args()
   
    # logger
    logger = get_logger()
    
    # Device setting
    device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device set to {device_str}.")
    device = torch.device(device_str)  
    print(device)
    
    # Load configurations
    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)
    task_config = load_yaml(args.task_config)
    
    # Load model
    model = create_model(**model_config)
    frozen_state = copy.deepcopy(dict(model.named_parameters()))
    model = model.to(device)
    model.eval()
    # for param in model.parameters():
    #     param.requires_grad = False
    # print(model)
    
    # Prepare Operator and noise
    measure_config = task_config['measurement']
    
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embed_dim = 256
    ckpt_path = "contrastive/logs_sch_losses/contrastive_bs_496_emb_256_lalign_1.0_luni_0.0_lsupcon_1.0_lt2f_0.5_alpha_1.0_wtasone_True_tau_0.08_taulr_0.0001_learnTau_True_tauMin_0.01_tauMax_0.15_20250913_234312/checkpoints/best.pth" # SupCon -> Align
    # ckpt_path = "contrastive/best_model/checkpoints/best.pth" # This model is also good
    
    model_f = ViTEncoder64(in_channels=1, embed_dim=embed_dim).to(device)
    model_t = ViTEncoder64(in_channels=1, embed_dim=embed_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model_f.load_state_dict(ckpt["model_floor_state_dict"])
    model_t.load_state_dict(ckpt["model_traj_state_dict"])
    model_f.eval()
    model_t.eval()
    
    # for param in model_f.parameters():
    #     param.requires_grad = False
    for param in model_t.parameters():
        param.requires_grad = False
        
    noiser = get_noise(**measure_config['noise'])
    logger.info(f"Operation: {measure_config['operator']['name']} / Noise: {measure_config['noise']['name']}")

    # Prepare conditioning method
    cond_config = task_config['conditioning']
    # breakpoint()
    cond_method = get_conditioning_method_with_contra(cond_config['method'], noiser, model_t, model_f, **cond_config['params'])
    measurement_cond_fn = cond_method.conditioning #Function inside PosteriorSampling class 'ps'
    logger.info(f"Conditioning method : {task_config['conditioning']['method']}")
   
    # Load diffusion sampler
    sampler = create_sampler(**diffusion_config) 
    sample_fn = partial(sampler.p_sample_loop, model=model, measurement_cond_fn=measurement_cond_fn)
   
    # Working directory
    out_path = os.path.join(args.save_dir, measure_config['operator']['name'])
    os.makedirs(out_path, exist_ok=True)
    for img_dir in ['input', 'recon', 'progress', 'label']:
        os.makedirs(os.path.join(out_path, img_dir), exist_ok=True)

    # # Prepare dataloader
    dataset = FloorplanTrajectoryDataset_SupCon(
                h5_dir="contrastive/datasets/Full_HouseExpo_Data/val", #", #  Full_HouseExpo_Data/val
                num_pos_per_floor = 1,  
            )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    
    # Do Inference
    for batch_idx, (map_designs, path_maps, h5_path) in enumerate(dataloader):
        cond_method.reset_state()
        img = map_designs.to(device)
        y   = path_maps.to(device)
        # y_n = noiser(y)     # commenting noise for debugging
        y_n = y
        # breakpoint()
        B, K = y_n.shape[0], y_n.shape[1]
        y_n  = y_n.view(B*K, *y_n.shape[2:])  # (B*K, 1, H, W)
        
        print("Starting Conditioning with DPS....")
        x_start = torch.randn(img.shape, device=device).requires_grad_()
        # breakpoint()
        sample, full_image  = sample_fn(x_start=x_start, 
                                        start_maps=None, 
                                        goal_maps=None, 
                                        measurement=y_n, 
                                        record=True, 
                                        save_root=out_path, 
                                        true_x=img)
        
        stem = os.path.splitext(os.path.basename(h5_path[0] if isinstance(h5_path, (list, tuple)) else h5_path))[0]
        save_dir = "contrastive/analysis/ddim_vs_ddpm/ddim_adam_final_tune_sep24"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{stem}.png")
        vutils.save_image(full_image, save_path)
        print(f"Saved {save_path}")
    
    
if __name__ == '__main__':
    main()
