import os
import sys
import time
import torch
from torch.utils.data import DataLoader
from torch import optim
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid, save_image
import math
from torch import nn
from datetime import datetime

from models.encoders import ViTEncoder64, ResNetEncoder
from models.clip_loss import clip_loss, clip_loss_with_int_weight
from data.dataset import FloorplanTrajectoryDataset_H5

# -------- Config -------- #
batch_size = 1700
embed_dim = 512 #128
f_in_channels = 1
t_in_channels = 1
epochs = 3000
lr = 1e-3
temperature = 0.02 #0.2
lr_temperature = 5e-4
lambda_int = 0.0
b_save_images = False

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

run_root = f"logs/contrastive_bs_{batch_size}_intlosswt_{lambda_int}_emb_{embed_dim}_tau_{temperature}_taulr_{lr_temperature}_{timestamp}"
ckpt_dir = os.path.join(run_root, "checkpoints")
log_dir  = os.path.join(run_root, "runs")
os.makedirs(ckpt_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)
writer = SummaryWriter(log_dir=log_dir)

device = torch.device("cuda:6" if torch.cuda.is_available() else "cpu")
print("device: ", device)

# -------- Dataloaders -------- #
train_dataset = FloorplanTrajectoryDataset_H5(
                h5_dir="datasets/Full_HouseExpo_Data/train",
                enable_rotate_flip=True,
                enable_traj_dropout=True,                # turn pixel dropout on/off
                traj_dropout_range=(0.05, 0.10),         # 5–10% dropout

                enable_vp_floor_noise=False,              # add VP-style noise to some floors
                vp_noise_prob=0.20,                      # 15% of items get noised
                vp_T=1000, vp_T_max=300, vp_beta_start=1e-5, vp_beta_end=5e-4
            )
val_dataset = FloorplanTrajectoryDataset_H5(
              h5_dir="datasets/Full_HouseExpo_Data/val",    
              enable_rotate_flip=True,
              enable_traj_dropout=True,                # turn pixel dropout on/off
              traj_dropout_range=(0.05, 0.10),         # 5–10% dropout

              enable_vp_floor_noise=False,              # add VP-style noise to some floors
              vp_noise_prob=0.20,                      # 15% of items get noised
              vp_T=1000, vp_T_max=300, vp_beta_start=1e-5, vp_beta_end=5e-4
          )

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

# -------- Models -------- #
model_f = ViTEncoder64(in_channels=1, embed_dim=embed_dim).to(device)
model_t = ViTEncoder64(in_channels=1, embed_dim=embed_dim).to(device)
logit_scale = nn.Parameter(torch.tensor(math.log(1/temperature), device=device))

resume_path = None #"logs/contrastive_basic_batchsize_800_embed_128_20250811_164845/checkpoints/best.pth"


# -------- Optimizer -------- #
# CHANGED: use AdamW with a modest weight decay (works well for contrastive)
model_params = list(model_f.parameters()) + list(model_t.parameters())
optimizer = torch.optim.AdamW(
    [
      {"params": model_params, "lr": lr, "weight_decay": 0.05},
      {"params": [logit_scale], "lr": lr_temperature, "weight_decay": 0.0},  # smaller LR for temp
    ]
)

# -------------- Cosine schedule with linear warmup (per-step) --------------- #
steps_per_epoch = len(train_loader)
total_steps = epochs * steps_per_epoch
warmup_ratio = 0.01
warmup_steps = max(1, int(warmup_ratio * total_steps))

# Warmup from ~0 to base LR
warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer,
    start_factor=1e-6,   # tiny start to avoid LR=0 corner cases
    end_factor=1.0,
    total_iters=warmup_steps,
)

# Cosine anneal down to 0
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=10*total_steps, #max(1, total_steps - warmup_steps),
    eta_min=0.0,
)

scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[warmup, cosine],
    milestones=[warmup_steps],
)
global_step = 0  # NEW
start_epoch = 0
best_val = float("inf")   # <= initialize so it's always defined
resume_path = resume_path if "resume_path" in locals() else None

# ------------------------- Resume from ckpt ------------------------- #
if resume_path and os.path.isfile(resume_path):
    breakpoint()
    ckpt = torch.load(resume_path, map_location=device)
    model_f.load_state_dict(ckpt["model_floor_state_dict"])
    model_t.load_state_dict(ckpt["model_traj_state_dict"])

    # Restore logit_scale (saved as a tensor)
    if "logit_scale" in ckpt:
        logit_scale.data.copy_(ckpt["logit_scale"].to(device))

    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    global_step = ckpt.get("global_step", 0)
    start_epoch = ckpt.get("epoch", 0)  # saved as 1-based last-completed epoch; next loop starts at this index
    best_val = ckpt.get("best_val_loss", best_val)

    print(f"[Resume] Loaded {resume_path} | start_epoch={start_epoch}, global_step={global_step}, best_val={best_val:.4f}")
# --------------------------------------------------------------------- #

# -------- Training Loop -------- #
img_save_dir = "debug/contra_debug_images_full"
os.makedirs(img_save_dir, exist_ok=True)
print("Starting training...")
for epoch in range(epochs):
    model_f.train()
    model_t.train()
    running_loss = 0.0
    start_time = time.time()

    with tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}/{epochs}", unit="batch") as pbar:
        for batch_idx, (floorplan, traj) in enumerate(train_loader): # floorplan, traj: (B, 1, 64, 64) in [0,1]
            
            # breakpoint()
            floorplan = floorplan.to(device) #torch.cat([floor, start, goal], dim=1).to(device)
            traj = traj.to(device)

            if b_save_images:
                # breakpoint()
                # -------- Save tiled images for inspection --------
                # Move to CPU just for saving
                floor_vis = floorplan.cpu()  # (B,1,H,W)
                traj_vis  = traj.cpu()       # (B,1,H,W)

                # Make floorplan 3-channel grayscale
                floor_rgb = floor_vis.repeat(1, 3, 1, 1)  # (B,3,H,W)

                # Threshold trajectory to get a mask (tweak 0.5 if needed)
                traj_mask = (traj_vis > 0.5).float()      # (B,1,H,W)
                traj_mask3 = traj_mask.repeat(1, 3, 1, 1)      # (B,3,H,W)

                # Pure red color tensor
                blue = torch.tensor([(0.55, 0.82, 1.0)]).view(1, 3, 1, 1)

                # Overlay: where mask is 1, paint red; else keep floor
                overlay = torch.where(traj_mask3 > 0, blue, floor_rgb)  # (B,3,H,W)

                # Tile first 8 samples into a 4x2 grid (adjust as you like)
                overlay_grid = make_grid(overlay[:8], nrow=4, padding=0, normalize=False)

                # Save image
                save_path = os.path.join(img_save_dir, f"epoch{epoch+1:03d}_batch{batch_idx+1:05d}.png")
                save_image(overlay_grid, save_path)
                # ---------------------------------------------------
        
            # reset the gradients
            optimizer.zero_grad()
            
            # Call the ViTs!
            z_f = model_f(floorplan)
            z_t = model_t(traj)
            # breakpoint() 
            # Compute CLIP loss and back prop and update params
            # loss = clip_loss(z_f, z_t, logit_scale) # Original Loss
            loss = clip_loss_with_int_weight(z_f, z_t, logit_scale, floorplan, traj, lambda_int=lambda_int)
            
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model_params, max_norm=1.0)
            optimizer.step()
            with torch.no_grad():
                logit_scale.clamp_(max=math.log(100.0))  # keep ≤ 100
                
            # Log per-iteration
            curr_logit   = float(logit_scale.detach().cpu())
            curr_temp    = float(logit_scale.exp().detach().cpu())
            writer.add_scalar("logit_scale/log_iter", curr_logit, global_step)
            writer.add_scalar("logit_scale/exp_iter", curr_temp,  global_step)
            writer.add_scalar("grad_norm/iter", float(grad_norm), global_step)
            
            scheduler.step()     
            global_step += 1      
            batch_loss = loss.item()
            running_loss += batch_loss

            pbar.set_postfix({"Batch Loss": f"{batch_loss:.4f}"})
            pbar.update(1)

            if (batch_idx + 1) % 50 == 0:
                print(f"[Epoch {epoch+1}, Batch {batch_idx+1}] Loss: {batch_loss:.4f}")

    avg_loss = running_loss / len(train_loader)
    elapsed = time.time() - start_time
    print(f"Epoch {epoch+1} done | Avg Loss: {avg_loss:.4f} | Time: {elapsed:.2f}s")
    writer.add_scalar("Loss/Train", avg_loss, epoch)
    writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)
    writer.add_scalar("logit_scale/log_epoch", float(logit_scale.detach().cpu()), epoch)
    writer.add_scalar("logit_scale/exp_epoch", float(logit_scale.exp().detach().cpu()), epoch)


    # -------- Validation -------- #
    model_f.eval()
    model_t.eval()
    val_loss = 0.0
    with torch.no_grad():
        for floorplan, traj in val_loader:
            
            floorplan = floorplan.to(device) 
            traj = traj.to(device)
            
            z_f = model_f(floorplan)
            z_t = model_t(traj)
            val_loss += clip_loss(z_f, z_t, logit_scale).item()

    avg_val_loss = val_loss / len(val_loader)
    print(f"Validation Loss: {avg_val_loss:.4f}")
    writer.add_scalar("Loss/Val", avg_val_loss, epoch)

    # ----------------- (NEW) Save only last + best ----------------- #
    # always save "last.pth" (overwrite)
    last_path = os.path.join(ckpt_dir, "last.pth")
    state = {
        "epoch": epoch + 1,  # last completed epoch (1-based)
        "model_floor_state_dict": model_f.state_dict(),
        "model_traj_state_dict": model_t.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "global_step": global_step,
        "train_loss": avg_loss,
        "val_loss": avg_val_loss,
        "best_val_loss": best_val,
        "logit_scale": logit_scale.detach().cpu(),
    }
    torch.save(state, last_path)

    # update best
    if avg_val_loss < best_val:
        best_val = avg_val_loss
        state["best_val_loss"] = best_val
        best_path = os.path.join(ckpt_dir, "best.pth")
        torch.save(state, best_path)
        print(f"==> New best! Saved {best_path} (val={best_val:.4f})")
    # --------------------------------------------------------------- #

print("Training complete!")
writer.close()
