import os
import sys
import yaml
import torch
import matplotlib.pyplot as plt
from functools import partial
from torchvision.utils import make_grid

# Adjust this path to point to the parent of guided_diffusion
project_root = os.path.abspath(os.path.join(os.getcwd(), "/home/exx/Documents/SSD/Samsung8TB_2/diffusion/diffusion-posterior-sampling/"))
sys.path.append(project_root)
from guided_diffusion.gaussian_diffusion import create_sampler as create_diffusion

from guided_diffusion.unet import create_model
from guided_diffusion.gaussian_diffusion import create_sampler
from util.img_utils import clear_color
from util.logger import get_logger


def load_yaml(file_path: str) -> dict:
    with open(file_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config

def binarize(img):
    return (img >= 0.5).float()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_config', type=str)
    parser.add_argument('--diffusion_config', type=str)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--save_dir', type=str, default='./samples')
    parser.add_argument('--num_samples', type=int, default=8)
    args = parser.parse_args()

    logger = get_logger()
    device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    logger.info(f"Using device: {device_str}")

    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)

    model = create_model(**model_config).to(device)
    model.eval()

    diffusion = create_sampler(**diffusion_config)

    os.makedirs(args.save_dir, exist_ok=True)

    logger.info(f"Sampling {args.num_samples} images...")
    for i in range(args.num_samples):
        logger.info(f"Sampling image {i+1}/{args.num_samples}")
        noise = torch.randn(1, 1, model_config['image_size'], model_config['image_size']).to(device)
        sample = diffusion.p_sample_loop_unconditional(
                    model, 
                    noise, 
                    record=True, 
                    save_root=args.save_dir, 
                    global_step=i, 
                    save_interval=10
                )
        sample = sample.clamp(0.0, 1.0)
        binary_sample = binarize(sample)

        # Combine original and binarized for visualization
        fig, axs = plt.subplots(1, 2, figsize=(6, 3))
        axs[0].imshow(sample[0, 0].cpu(), cmap='gray', vmin=0, vmax=1)
        axs[0].set_title("Sample")
        axs[0].axis('off')
        axs[1].imshow(binary_sample[0, 0].cpu(), cmap='gray', vmin=0, vmax=1)
        axs[1].set_title("Binarized")
        axs[1].axis('off')
        plt.tight_layout()

        fname = f"sample_{str(i).zfill(4)}.png"
        plt.savefig(os.path.join(args.save_dir, fname), bbox_inches='tight')
        plt.close()

    logger.info("Sampling complete.")

if __name__ == '__main__':
    main()
