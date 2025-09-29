from abc import ABC, abstractmethod
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import math
import time
import torchvision.utils as vutils
from PIL import Image
import re
import torch.nn.functional as F


def to_numpy(img):
    return img.detach().cpu().numpy()

__CONDITIONING_METHOD__ = {}

def register_conditioning_method(name: str):
    def wrapper(cls):
        if __CONDITIONING_METHOD__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __CONDITIONING_METHOD__[name] = cls
        return cls
    return wrapper

def get_conditioning_method(name: str, operator, noiser, **kwargs):
    if __CONDITIONING_METHOD__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __CONDITIONING_METHOD__[name](operator=operator, noiser=noiser, **kwargs)

def get_conditioning_method_with_contra(name: str, noiser, model_t, model_f, **kwargs):
    # breakpoint()
    if __CONDITIONING_METHOD__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __CONDITIONING_METHOD__[name](noiser=noiser, traj_enc=model_t, floorplan_enc=model_f, **kwargs)

import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F

def apply_gaussian_blur(image: torch.Tensor, kernel_size: int = 15, sigma: float = 5.0) -> torch.Tensor:
    """
    Apply a 2D Gaussian blur on the last two dimensions (H, W) of a tensor.

    Args:
        image (torch.Tensor): Input tensor of shape (B, C, H, W)
        kernel_size (int): Size of the Gaussian kernel (must be odd)
        sigma (float): Standard deviation of the Gaussian

    Returns:
        torch.Tensor: Blurred tensor of same shape
    """
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd")

    # Create 2D Gaussian kernel
    ax = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    xx, yy = torch.meshgrid(ax, ax, indexing='ij')
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    # Reshape to (1, 1, kernel_size, kernel_size)
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # shape (1, 1, H, W)

    # Move kernel to the same device as the image
    device = image.device
    kernel = kernel.to(device)

    # Get number of channels
    B, C, H, W = image.shape

    # Apply depthwise convolution (same kernel per channel)
    blurred = F.conv2d(image, kernel.expand(C, 1, -1, -1), padding=kernel_size // 2, groups=C)
    
    return blurred


    
class ConditioningMethod(ABC):
    def __init__(self, operator, noiser, **kwargs):
        self.operator = operator
        self.noiser = noiser
    
    def project(self, data, noisy_measurement, **kwargs):
        return self.operator.project(data=data, measurement=noisy_measurement, **kwargs)
    
    def grad_and_value(self, x_prev, x_0_hat, measurement, **kwargs):
        if self.noiser.__name__ == 'gaussian':
            difference = measurement - self.operator.forward(x_0_hat, **kwargs)
            norm = torch.linalg.norm(difference)
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
        
        elif self.noiser.__name__ == 'poisson':
            Ax = self.operator.forward(x_0_hat, **kwargs)
            difference = measurement-Ax
            norm = torch.linalg.norm(difference) / measurement.abs()
            norm = norm.mean()
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]

        else:
            raise NotImplementedError
             
        return norm_grad, norm
   
    @abstractmethod
    def conditioning(self, x_t, measurement, noisy_measurement=None, **kwargs):
        pass
    

class ConditioningMethodMapDiffusion(ABC):
    def __init__(self, operator, noiser, **kwargs):
        self.operator = operator
        self.noiser = noiser
    
    def project(self, data, noisy_measurement, **kwargs):
        return self.operator.project(data=data, measurement=noisy_measurement, **kwargs)
    
    def chamfer_loss(self, histories, measurements):
        B, _, H, W = histories.shape
        device = histories.device

        # Flatten
        histories_flat = histories.view(B, -1)  # (B, H*W)
        measurements_flat = measurements.view(B, -1)  # (B, H*W)

        # Make grids
        y = torch.linspace(0, H-1, H, device=device)
        x = torch.linspace(0, W-1, W, device=device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        coords = torch.stack([grid_y, grid_x], dim=0).view(2, -1)  # (2, H*W)
        coords = coords.unsqueeze(0).expand(B, -1, -1)  # (B, 2, H*W)

        # *** Instead of masking points, we use weights ***
        hist_weights = histories_flat  # (B, H*W)
        meas_weights = measurements_flat  # (B, H*W)

        # add 1 to coords to avoid missing 0 weight for (0,0)
        coords = coords + 1.0
        coords_hist = coords.permute(0,2,1)  # (B, H*W, 2)
        coords_meas = coords.permute(0,2,1)  # (B, H*W, 2)

        # Now weight the coordinate points:
        coords_hist = coords_hist * hist_weights.unsqueeze(-1)  # (B, H*W, 2)
        coords_meas = coords_meas * meas_weights.unsqueeze(-1)  # (B, H*W, 2)

        # compute all pairwise distances
        coords_hist_exp = coords_hist.unsqueeze(2)  # (B, H*W, 1, 2)
        coords_meas_exp = coords_meas.unsqueeze(1)  # (B, 1, H*W, 2)

        dists = ((coords_hist_exp - coords_meas_exp)**2).sum(dim=-1)  # (B, H*W, H*W)

        # this step is to make sure that only the white pxiels are considered for computing the min later
        dists = dists + (1 - hist_weights.unsqueeze(2)) * 1e6
        dists = dists + (1 - meas_weights.unsqueeze(1)) * 1e6

        forward_min = dists.min(dim=2)[0]  # (B, H*W)
        backward_min = dists.min(dim=1)[0]  # (B, H*W)

        # Only sum over valid pixels
        forward_loss = (forward_min * hist_weights).sum(dim=1) #/ (hist_nonzero.sum(dim=1) + 1e-8)
        backward_loss = (backward_min * meas_weights).sum(dim=1) #/ (meas_nonzero.sum(dim=1) + 1e-8)

        forward_loss = forward_loss / (H * W)
        backward_loss = backward_loss / (H * W)

        loss = (forward_loss + backward_loss) * 0.9 #.mean()

        return loss
            
    def grad_and_value(self, x_prev, x_0_hat, start, stop, measurement, true_x, curr_time_step, **kwargs):
        if self.noiser.__name__ == 'gaussian':
            # ! REMOVE THIS WHERE WE GIVE THE GROUND TRUTH
            # x_0_hat = x_0_hat + (true_x - x_0_hat).detach()

            x_0_hat_2 = x_0_hat.clone()
            # Scale x_0_hat
            # print(f"before: x_0_hat min: {x_0_hat.min()}, x_0_hat max: {x_0_hat.max()}")
            # print(f"start: {x_0_hat.min()}, start max: {x_0_hat.max()}")
            # x_0_hat = x_0_hat * 0.5 + 0.5
            # sacle x_0_hat to [0,1]
            x_0_hat = (x_0_hat - x_0_hat.min()) / (x_0_hat.max() - x_0_hat.min())
            # print(f"after: x_0_hat min: {x_0_hat.min()}, x_0_hat max: {x_0_hat.max()}")
            # print(f"after: x_0_hat min: {x_0_hat.min()}, x_0_hat max: {x_0_hat.max()}")

            # smooth x_0_hat using differential gaussian filter 
            # from torchvision.transforms.functional  import gaussian_blur
            # x_0_hat = gaussian_blur(x_0_hat, kernel_size=3, sigma=1.0)
            # x_0_hat = torch.clamp(x_0_hat, 0, 1)
            
            # x_0_hat_quantized = (x_0_hat >= 0.5).float()
            # print(f"after: x_0_hat_quantized: {x_0_hat_quantized.min()}, x_0_hat max: {x_0_hat_quantized.max()}")

            x_0_hat_ = x_0_hat #+ (x_0_hat_quantized - x_0_hat).detach() # STE grad

            # * multi trajectory *
            B, _, H, W = x_0_hat_.shape  # B × 1 × 64 × 64
            _, N, _, _ = start.shape     # B × C × 64 × 64

            # Ensure start and stop positions remain walkable when giving to neural astar
            res   = torch.clamp(x_0_hat_ + start + stop, 0, 1).view(B*N, 1, H, W)  # B*N × 1 × 64 × 64
            start = start.view(B*N, 1, H, W)  # B*N × 1 × 64 × 64
            stop  = stop.view(B*N, 1, H, W)    # B*N × 1 × 64 × 64
            
            # print(f"after: res: {res.min()}, res max: {res.max()}")
            # for idx in range(res.shape[1]):
            # breakpoint()
            neuralAstarOutput = self.operator.forward(res, start, stop)
            histories = neuralAstarOutput.histories #.view(B, N, H, W)  # (B, N, H, W)
            cost_maps = neuralAstarOutput.cost_maps

            # ^ only for MiniNeuralAstar
            # histories = torch.sigmoid(histories)

            output_dir = 'neural_astar/Analysis'
            os.makedirs(output_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            base_id = f"{timestamp}_{int(time.time() * 1000) % 100000}"

            meas = torch.clamp(measurement, 0, 1)
            x_prev_np = to_numpy(x_prev)[:, 0, ...]
            x0_np = to_numpy(x_0_hat)[:, 0, ...]
            res_np = to_numpy(res).reshape(B, N, H, W)[:, 0, ...]
            meas_np = to_numpy(meas.sum(dim=1, keepdim=False))
            hist_np = to_numpy(histories.reshape(B, N, H, W).sum(dim=1, keepdim=False))
            cost_maps_np = to_numpy(cost_maps.reshape(B, N, H, W).sum(dim=1, keepdim=False))
            
            if curr_time_step == 0:
                images = [Image.open(f'{output_dir}/analysis_{i}.png') for i in range(990, -1, -10)]
                output_gif_path = os.path.join(output_dir, 'analysis.gif')
                images[0].save(output_gif_path,
                            save_all=True,
                            append_images=images[1:],
                            duration=1,  # milliseconds per frame
                            loop=0)

            print(histories.max(), histories.min())
            print(measurement.max(), measurement.min())
            
            # ! island penalty
            kernel = torch.tensor([[1,1,1],
                       [1,0,1],
                       [1,1,1]], dtype=torch.float32, device=x_0_hat_.device).view(1,1,3,3)
            inv_map = 1 - x_0_hat  # (B,1,H,W)
            inv_map = inv_map.repeat(1, N, 1, 1)  # (B*N,1,H,W)
            inv_map = inv_map.view(B*N, 1, H, W)  # (B*N,1,H,W)
            start_blackness = F.conv2d(inv_map * start, kernel, padding=1)
            stop_blackness  = F.conv2d(inv_map * stop,  kernel, padding=1)
            start_blackness = start_blackness.view(B, N, H, W)
            stop_blackness  = stop_blackness.view(B, N, H, W)
            island_penalty  = (start_blackness + stop_blackness).sum(dim=(-1, -2, -3))  # shape: [B]

            # ^ grads for start and end points
            epsilon = 1e-6
            free_space_sum = x_0_hat_.sum(dim=[2,3])  # (B,1)
            # log likelihood loss for start and stop
            loss_start = -torch.log(free_space_sum + epsilon)  # (B,1)
            loss_stop  = -torch.log(free_space_sum + epsilon)  # (B,1)  # same if start/stop are sampled uniformly
            # Total start-stop loss
            # loss_start_stop = (loss_start + loss_stop).mean()
            loss_start_stop = (loss_stop).mean()
            
            # L2 regularization on res
            lambda_reg = 0.0  # <-- tune this weight
            l2_reg = torch.sum(res**2)
            
            lambda_l1 = 0.0  # tune this as well
            l1_reg = torch.sum(torch.abs(res))

            # Sum along channel dimension
            measurement = measurement.sum(dim=1, keepdim=True)
            histories = histories.view(B, N, H, W).sum(dim=1, keepdim=True)
            
            # L2 Loss
            difference = measurement - histories #histories.view(B, N, H, W)  # (B*N, 1, H, W)
            norm = torch.linalg.norm(difference)**2 + lambda_reg * l2_reg + lambda_l1 * l1_reg #loss_start_stop * 0.0 + island_penalty.mean() * 0.0
            
            # breakpoint()
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
            norm_grad = torch.clamp(norm_grad, -1, 1)
            
            print(f"grad norm min: {norm_grad.min()}, max: {norm_grad.max()}")
            # print(norm_grad.shape)
            
            # Normalize norm_grad to [0, 1] for visualization
            grad_vis = norm_grad.detach().clone()
            # grad_vis = (grad_vis - grad_vis.min()) / (grad_vis.max() - grad_vis.min() + 1e-8)
            grad_vis = grad_vis.squeeze(1).cpu()  # shape: (B, H, W)

            # Now concatenate all as horizontal tiles
            # breakpoint()
            concat_per_batch = torch.cat([
                true_x.squeeze(1).detach().cpu(),
                torch.from_numpy(x_prev_np),
                torch.from_numpy(x0_np),
                torch.from_numpy(res_np),
                torch.from_numpy(meas_np),
                torch.from_numpy(hist_np),
                torch.from_numpy(cost_maps_np),
                grad_vis  # <- new tile for gradient visualization
            ], dim=-1)
            full_image = concat_per_batch.unsqueeze(0)
            # Convert numpy arrays to torch tensors and stack
            # Save using torchvision
            filepath_img = os.path.join(output_dir, f"analysis_concat.png")
            vutils.save_image(full_image, filepath_img)

            filepath_img_step = os.path.join(output_dir, f"analysis_{curr_time_step}.png")
            vutils.save_image(full_image, filepath_img_step)

            # # clamp norm_grad to [0,1]
            # norm_grad = torch.clamp(norm_grad, -1, 1)


        elif self.noiser.__name__ == 'poisson':
            Ax = self.operator.forward(x_0_hat, start, stop, **kwargs)
            difference = measurement - Ax
            norm = torch.linalg.norm(difference) / measurement.abs()
            norm = norm.mean()
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]

        else:
            raise NotImplementedError

        return norm_grad, norm, norm_grad.norm()


class ConditioningMethodMapDiffusionWithContra(ABC):
    def __init__(self, noiser, traj_enc, floorplan_enc, **kwargs):
        self.noiser = noiser
        self.traj_enc = traj_enc
        self.floorplan_enc = floorplan_enc
    
    # def project(self, data, noisy_measurement, **kwargs):
    #     return self.operator.project(data=data, measurement=noisy_measurement, **kwargs)
            
    def grad_and_value(self, x_prev, x_0_hat, measurement, true_x, curr_time_step, **kwargs):
        if self.noiser.__name__ == 'gaussian':

            x_0_hat_vis = (x_0_hat - x_0_hat.min()) / (x_0_hat.max() - x_0_hat.min() + 1e-8)
            
            output_dir = 'contrastive/analysis/dps'
            os.makedirs(output_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            base_id = f"{timestamp}_{int(time.time() * 1000) % 100000}"
            meas = torch.clamp(measurement, 0, 1)

            # Sum along channel dimension
            measurement = measurement.sum(dim=1, keepdim=True)  # (N,1,64,64)
            
            # --- Insert Contrastive Trained Encoders ----
            z_t = self.traj_enc(measurement)
            z_x = self.floorplan_enc(x_0_hat_vis)

            # # L2 Loss
            # norm = 0.5 * torch.sum((z_t - z_x) ** 2) #torch.linalg.norm(difference)**2
            diff = z_t - z_x                 # (B=20, D=256)
            per_sample_l2 = 0.5 * (diff**2).sum(dim=1)  # shape: (20,)
            norm = per_sample_l2.sum()       # sum of the 20 separate L2 losses
            # breakpoint()
            
            # Flatten the images if needed
            measurement_flat = measurement.squeeze(1)   # (N,64,64)
            x_0_hat_flat     = x_0_hat_vis.squeeze(1)   # (N,64,64)
            int_loss = (measurement_flat * (1 - x_0_hat_flat)).sum()

            lambda_int = 0.0007 #0.00075
            norm = norm + lambda_int * int_loss
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
            
            N = norm_grad.shape[0]
            per_sample_gn = norm_grad.flatten(1).norm(dim=1)  # (N,)
            grad_norm_value = per_sample_gn.mean() 
            
            # ---- normalize helpers (per-sample 0..1) ----
            def _norm01(x: torch.Tensor) -> torch.Tensor:
                x = x.detach()
                # per-sample min/max over spatial+channel dims
                mins = x.amin(dim=(1,2,3), keepdim=True)
                maxs = x.amax(dim=(1,2,3), keepdim=True)
                return (x - mins) / (maxs - mins + 1e-8)

            # Visual tensors, all (N, 1, H, W) in [0,1]
            true_vis   = torch.clamp(true_x.detach(), 0, 1)
            xprev_vis  = _norm01(x_prev)
            x0_vis     = _norm01(x_0_hat)                     # for viz
            meas_vis   = torch.clamp(measurement.detach(), 0, 1).sum(dim=1, keepdim=True)  # (N,1,H,W)
            grad_vis   = _norm01(norm_grad)

            # ----- build an overlay: meas on top of x0_vis in light blue -----
            # to RGB
            to_rgb = lambda t: t.repeat(1, 3, 1, 1)
            true_rgb  = to_rgb(true_vis)
            xprev_rgb = to_rgb(xprev_vis)
            x0_rgb    = to_rgb(x0_vis)
            meas_rgb  = to_rgb(meas_vis)   # optional tile to show mask alone
            grad_rgb  = to_rgb(grad_vis)

            # light blue color in [0,1]
            blue = torch.tensor([0.55, 0.82, 1.0], device=x0_vis.device, dtype=x0_vis.dtype).view(1, 3, 1, 1)
            mask = (meas_vis > 0.5)  # (N,1,H,W) boolean

            # overlay: set mask pixels to blue, leave others as x0
            overlay_rgb = torch.where(mask.expand(-1, 3, -1, -1), blue.expand_as(x0_rgb), x0_rgb)

            # Panel per sample: [GT | x_prev | x_0_hat | meas | |∇| | overlay]
            panel_rgb = torch.cat([true_rgb, xprev_rgb, x0_rgb, meas_rgb, grad_rgb, overlay_rgb], dim=-1)  # (N,3,H,6W)

            # 20 rows × 1 column grid
            full_image_grid = vutils.make_grid(panel_rgb, nrow=1, padding=0)

            # Save
            output_dir = 'contrastive/analysis/dps'
            os.makedirs(output_dir, exist_ok=True)
            filepath_img = os.path.join(output_dir, f"analysis_concat_{curr_time_step}.png")
            vutils.save_image(full_image_grid, filepath_img)

        elif self.noiser.__name__ == 'poisson':
            Ax = self.operator.forward(x_0_hat, start, stop, **kwargs)
            difference = measurement - Ax
            norm = torch.linalg.norm(difference) / measurement.abs()
            norm = norm.mean()
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]

        else:
            raise NotImplementedError

        return norm_grad, norm, grad_norm_value, full_image_grid

    @abstractmethod
    def conditioning(self, x_t, measurement, noisy_measurement=None, **kwargs):
        pass
    
# @register_conditioning_method(name='vanilla')
# class Identity(ConditioningMethod):
#     # just pass the input without conditioning
#     def conditioning(self, x_t):
#         return x_t
    
# @register_conditioning_method(name='projection')
# class Projection(ConditioningMethod):
#     def conditioning(self, x_t, noisy_measurement, **kwargs):
#         x_t = self.project(data=x_t, noisy_measurement=noisy_measurement)
#         return x_t


# @register_conditioning_method(name='mcg')
# class ManifoldConstraintGradient(ConditioningMethod):
#     def __init__(self, operator, noiser, **kwargs):
#         super().__init__(operator, noiser)
#         self.scale = kwargs.get('scale', 1.0)
        
#     def conditioning(self, x_prev, x_t, x_0_hat, measurement, noisy_measurement, **kwargs):
#         # posterior sampling
#         norm_grad, norm = self.grad_and_value(x_prev=x_prev, x_0_hat=x_0_hat, measurement=measurement, **kwargs)
#         x_t -= norm_grad * self.scale
        
#         # projection
#         x_t = self.project(data=x_t, noisy_measurement=noisy_measurement, **kwargs)
#         return x_t, norm
        
@register_conditioning_method(name='ps')
class PosteriorSampling(ConditioningMethod):
    def __init__(self, operator, noiser, **kwargs):
        super().__init__(operator, noiser)
        self.scale = kwargs.get('scale', 1.0)

    def conditioning(self, x_prev, x_t, x_0_hat, measurement, **kwargs):
        norm_grad, norm = self.grad_and_value(x_prev=x_prev, x_0_hat=x_0_hat, measurement=measurement, **kwargs)
        x_t -= norm_grad * self.scale
        return x_t, norm
        
        
@register_conditioning_method(name='ps_md')
class PosteriorSampling(ConditioningMethodMapDiffusion):
    def __init__(self, operator, noiser, **kwargs):
        super().__init__(operator, noiser)
        self.scale = kwargs.get('scale', 1.0)

    # This is known as measurement_cond_fn
    def conditioning(self, x_prev, x_t, x_0_hat, start, stop, measurement, true_x, curr_time_step, **kwargs):
        norm_grad, norm, grad_norm_val = self.grad_and_value(x_prev=x_prev, x_0_hat=x_0_hat, start=start, stop=stop, measurement=measurement, true_x=true_x, curr_time_step=curr_time_step, **kwargs)
        x_t -= norm_grad * self.scale
        return x_t, norm , grad_norm_val

    
@register_conditioning_method(name='ps_md_contra')
class PosteriorSampling(ConditioningMethodMapDiffusionWithContra):
    """
    Posterior sampling with optional measurement-guided updates (Adam/SGD).
    New features:
      - Early-stop gate for measurement guidance (fraction or absolute step).
      - Cooldown window specified by start/end as fraction or absolute step.
      - Backward compatible with existing keys (start_frac, cooldown_step/window).
    """

    def __init__(self, noiser, traj_enc, floorplan_enc, **kwargs):
        super().__init__(noiser, traj_enc, floorplan_enc)
        self.noiser = noiser  # needed for inferring total steps

        # ----- SGD base hyperparam -----
        self.scale = float(kwargs.get('scale', 1.0))

        # ----- Optimizer selection -----
        self.optimizer_type = str(kwargs.get('optimizer', 'sgd')).lower()  # 'adam' | 'sgd' | 'none'/'off'

        # ===== NEW: unified gates to turn OFF optimizer updates mid-run =====
        # Accept fractions (0<val<=1) OR absolute steps (val>1).
        self.opt_enabled   = bool(kwargs.get('opt_enabled', True))
        self.opt_stop_at   = kwargs.get('opt_stop_at', None)     # e.g., 0.7 or 700
        # Back-compat gates (still supported)
        self.opt_stop_frac = kwargs.get('opt_stop_frac', None)   # e.g., 0.7
        self.opt_stop_step = kwargs.get('opt_stop_step', None)   # e.g., 700
        self.opt_stop_t    = kwargs.get('opt_stop_t', None)      # stop when diffusion t <= value (optional)

        # ----- Adam base hyperparams -----
        self.adam_lr0   = float(kwargs.get('adam_lr', 0.01))  # immutable base LR
        self.adam_lr    = float(self.adam_lr0)                # current LR (for logging)
        self.adam_beta1 = float(kwargs.get('adam_beta1', 0.85))
        self.adam_beta2 = float(kwargs.get('adam_beta2', 0.95))
        self.adam_eps   = float(kwargs.get('adam_eps', 1e-5))

        # ----- Cooldown controls -----
        self.adam_cooldown      = bool(kwargs.get('adam_cooldown', True))
        self.adam_cooldown_type = str(kwargs.get('adam_cooldown_type', 'cosine'))  # 'cosine' | 'step'
        self.adam_eta_min_factor = float(kwargs.get('adam_eta_min_factor', 0.1))   # final LR factor * base

        # Preferred fractional/absolute start & end (NEW)
        self.adam_cooldown_start_at = kwargs.get('adam_cooldown_start_at', None)  # e.g., 0.5 or 500
        self.adam_cooldown_end_at   = kwargs.get('adam_cooldown_end_at', None)    # e.g., 0.7 or 700

        # Back-compat cooldown knobs
        self.adam_cooldown_start_frac = float(kwargs.get('adam_cooldown_start_frac', 0.8))
        self.adam_total_steps         = kwargs.get('adam_total_steps', None)       # int or None
        self.adam_cooldown_start_step = kwargs.get('adam_cooldown_start_step', None)
        self.adam_cooldown_window     = int(kwargs.get('adam_cooldown_window', 100))

        # Adam state
        self._adam_m = None
        self._adam_v = None
        self._adam_t = 0  # 1-based step counter for Adam schedule

        # Precompute a t->index map if available (common in diffusion)
        self._timesteps_seq = getattr(noiser, 'timesteps', None)
        self._t_to_idx = None
        if self._timesteps_seq is not None:
            try:
                self._t_to_idx = {int(t): i for i, t in enumerate(self._timesteps_seq)}
            except Exception:
                self._t_to_idx = None

    def reset_state(self):
        self._adam_m = None
        self._adam_v = None
        self._adam_t = 0
        self.adam_lr = float(self.adam_lr0)

    # ---------- helpers ----------
    def _infer_total_steps(self):
        # explicit override
        if self.adam_total_steps is not None:
            try:
                n = int(self.adam_total_steps)
                if n > 0:
                    return n
            except Exception:
                pass
        # common attributes on schedulers
        for attr in ('num_steps', 'num_timesteps', 'T'):
            n = getattr(self.noiser, attr, None)
            if isinstance(n, int) and n > 0:
                return n
        if self._timesteps_seq is not None:
            try:
                return len(self._timesteps_seq)
            except Exception:
                return None
        return None

    def _step_index_from_curr_t(self, curr_time_step):
        """
        Returns a 1-based step index if we can map curr_time_step to a position
        in the schedule; otherwise falls back to the Adam step counter.
        """
        if self._t_to_idx is not None and curr_time_step is not None:
            try:
                t_int = int(curr_time_step) if not isinstance(curr_time_step, (list, tuple)) else int(curr_time_step[0])
                if t_int in self._t_to_idx:
                    return self._t_to_idx[t_int] + 1  # 1-based
            except Exception:
                pass
        return max(1, int(self._adam_t))

    def _resolve_at_to_step(self, at, N):
        """
        Convert 'at' to absolute step in [1, N].
        If 0 < at <= 1: interpret as fraction of N.
        If at > 1: interpret as absolute step.
        If N is None and at <= 1: returns None (cannot resolve fraction).
        """
        if at is None:
            return None
        try:
            v = float(at)
        except Exception:
            return None
        if N is None:
            return int(round(v)) if v > 1.0 else None
        if v <= 1.0:
            idx = int(math.floor(v * N))
        else:
            idx = int(round(v))
        return max(1, min(idx, N))

    def _compute_adam_lr(self, curr_time_step):
        """
        Cosine or step cooldown from base LR to eta_min over a window.
        Window can be specified by start/end as fraction or absolute step.
        Falls back to legacy knobs if needed.
        """
        base = float(self.adam_lr0)
        if not self.adam_cooldown:
            return base

        N = self._infer_total_steps()
        eta_min = max(0.0, base * float(self.adam_eta_min_factor))

        if N is not None and N > 0:
            k = self._step_index_from_curr_t(curr_time_step)  # 1..N

            # Prefer new start_at/end_at; fallback to start_frac -> end=N
            start_idx = self._resolve_at_to_step(
                self.adam_cooldown_start_at if self.adam_cooldown_start_at is not None
                else self.adam_cooldown_start_frac,
                N
            )
            end_idx = self._resolve_at_to_step(self.adam_cooldown_end_at, N)
            if end_idx is None:
                end_idx = N

            # ensure valid ordering and bounds
            start_idx = max(1, min(start_idx if start_idx is not None else N - 1, N - 1))
            end_idx   = max(start_idx + 1, min(end_idx, N))

            if k <= start_idx:
                return base
            if k >= end_idx:
                return eta_min

            # progress within [start_idx, end_idx]
            frac = (k - start_idx) / max(1, end_idx - start_idx)
            if self.adam_cooldown_type.lower() == 'cosine':
                return eta_min + 0.5 * (base - eta_min) * (1.0 + math.cos(math.pi * frac))
            else:  # 'step'
                return eta_min

        # Fallback: unknown N, use legacy absolute-step cooldown window
        if self.adam_cooldown_start_step is None:
            return base
        k = max(1, int(self._adam_t))
        if k <= int(self.adam_cooldown_start_step):
            return base
        if self.adam_cooldown_type.lower() == 'cosine':
            frac = (k - int(self.adam_cooldown_start_step)) / max(1, int(self.adam_cooldown_window))
            frac = max(0.0, min(1.0, frac))
            return eta_min + 0.5 * (base - eta_min) * (1.0 + math.cos(math.pi * frac))
        else:
            return eta_min

    def _optimizer_active(self, curr_time_step) -> bool:
        """
        Decide whether to apply measurement-guided updates on this step.
        """
        if not self.opt_enabled or self.optimizer_type in ('none', 'off'):
            return False

        k = self._step_index_from_curr_t(curr_time_step)
        N = self._infer_total_steps()

        # NEW unified stop control (fraction or absolute), takes precedence
        stop_k = self._resolve_at_to_step(self.opt_stop_at, N)
        if stop_k is not None and k >= stop_k:
            return False

        # Back-compat gates
        if self.opt_stop_step is not None:
            try:
                if k >= int(self.opt_stop_step):
                    return False
            except Exception:
                pass
        if self.opt_stop_frac is not None:
            try:
                cutoff = self._resolve_at_to_step(float(self.opt_stop_frac), N)
                if cutoff is not None and k >= cutoff:
                    return False
            except Exception:
                pass
        if self.opt_stop_t is not None and curr_time_step is not None:
            try:
                t_int = int(curr_time_step) if not isinstance(curr_time_step, (list, tuple)) else int(curr_time_step[0])
                if t_int <= int(self.opt_stop_t):
                    return False
            except Exception:
                pass

        return True

    # This is measurement_cond_fn
    def conditioning(self, x_prev, x_t, x_0_hat, measurement, true_x, curr_time_step, **kwargs):
        norm_grad, norm, grad_norm_val, full_image_grid = self.grad_and_value(
            x_prev=x_prev, x_0_hat=x_0_hat, measurement=measurement,
            true_x=true_x, curr_time_step=curr_time_step, **kwargs
        )

        # always advance internal step index for scheduling/logging
        self._adam_t += 1
        active = self._optimizer_active(curr_time_step)

        if self.optimizer_type == 'adam':
            if not active:
                self.adam_lr = 0.0  # for logging
                return x_t, norm, grad_norm_val, full_image_grid

            # lazy init moments
            if self._adam_m is None:
                self._adam_m = torch.zeros_like(norm_grad)
                self._adam_v = torch.zeros_like(norm_grad)

            lr_now = float(self._compute_adam_lr(curr_time_step))
            beta1, beta2, eps = self.adam_beta1, self.adam_beta2, self.adam_eps

            # Adam moments
            self._adam_m = beta1 * self._adam_m + (1.0 - beta1) * norm_grad
            self._adam_v = beta2 * self._adam_v + (1.0 - beta2) * (norm_grad ** 2)

            # Bias correction
            m_hat = self._adam_m / (1.0 - (beta1 ** self._adam_t))
            v_hat = self._adam_v / (1.0 - (beta2 ** self._adam_t))

            # Update with cooled LR
            update = lr_now * m_hat / (torch.sqrt(v_hat) + eps)
            x_t = x_t - update
            self.adam_lr = lr_now

        elif self.optimizer_type == 'sgd':
            if active:
                x_t = x_t - self.scale * norm_grad
            # else: leave x_t unchanged (prior-only)

        else:
            # 'none' / unknown => disable measurement updates
            self.adam_lr = 0.0
            # x_t unchanged (prior-only)

        return x_t, norm, grad_norm_val, full_image_grid
