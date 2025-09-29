import os
import sys
import time
import math
import random
import argparse
from datetime import datetime
from pprint import pformat

import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch import nn
from torch import optim
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid, save_image

from models.encoders import ViTEncoder64  # ResNetEncoder
from models.supcon_align_unif_loss import contrastive_objective
# from models.supcon_align_unif_nodenom_loss import contrastive_objective
from data.dataset import FloorplanTrajectoryDataset_SupCon


# -------------------------- Argparse -------------------------- #
parser = argparse.ArgumentParser(description="Contrastive training w/ YAML config")
parser.add_argument("--config", type=str, default="configs/contrastive.yaml",
                    help="Path to YAML config.")
parser.add_argument("--device", type=str, default=None,
                    help="Optional device override (e.g., cuda:0, cuda:6, cpu).")
parser.add_argument("--run_note", type=str, default="",
                    help="Optional suffix to append to the run folder name.")
args = parser.parse_args()

# -------------------------- Load YAML -------------------------- #
with open(args.config, "r") as f:
    cfg = yaml.safe_load(f)

# Optional device override from CLI
if args.device is not None:
    cfg["device"] = args.device

# -------------------------- Reproducibility -------------------------- #
seed = cfg.get("experiment", {}).get("seed", None)
if seed is not None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# -------------------------- Device -------------------------- #
want_device = cfg.get("device", "cuda:0")
if want_device.startswith("cuda") and not torch.cuda.is_available():
    print("[WARN] CUDA not available; falling back to CPU.")
    device = torch.device("cpu")
else:
    device = torch.device(want_device)
print("device:", device)

# -------------------------- Shorthand -------------------------- #
exp    = cfg.get("experiment", {})
paths  = cfg.get("paths", {})
data   = cfg.get("data", {})
modelc = cfg.get("model", {})
lossc  = cfg.get("loss", {})
trainc = cfg.get("train", {})
optimc = cfg.get("optim", {})
schedc = cfg.get("sched", {})
logc   = cfg.get("logging", {})

# -------------------------- Timestamp & Run Root -------------------------- #
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_root = exp.get("output_root", "logs_new_losses")
exp_name    = exp.get("name", "contrastive")

# Build a descriptive run directory using key hyperparams
run_name = (
    f"{exp_name}"
    f"_{device}"
    f"_bs_{data.get('batch_size')}"
    f"_emb_{modelc.get('embed_dim')}"
    f"_lalign_{lossc.get('lambda_align')}"
    f"_luni_{lossc.get('lambda_uni')}"
    f"_lsupcon_{lossc.get('lambda_supcon')}"
    f"_lt2f_{lossc.get('lambda_t2f')}"
    f"_alpha_{lossc.get('alpha')}"
    f"_wtasone_{lossc.get('weight_as_one')}"
    f"_tau_{lossc.get('temperature')}"
    f"_taulr_{lossc.get('lr_temperature')}"
    f"_learnTau_{lossc.get('learn_temperature', True)}"
    f"_tauMin_{lossc.get('tau_min', lossc.get('temperature'))}"
    f"_tauMax_{lossc.get('tau_max', 0.1)}"
    f"_{timestamp}"
)
if args.run_note:
    run_name += f"_{args.run_note}"

run_root = os.path.join(output_root, run_name)
ckpt_dir = os.path.join(run_root, "checkpoints")
log_dir  = os.path.join(run_root, "runs")
os.makedirs(ckpt_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

# -------------------------- Save config + copts -------------------------- #
# Save the fully-resolved config used for this run:
config_save_path = os.path.join(run_root, "config_used.yaml")
with open(config_save_path, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

# Save the exact CLI command/options:
with open(os.path.join(run_root, "copts.txt"), "w") as f:
    f.write(" ".join(sys.argv) + "\n")

writer = SummaryWriter(log_dir=log_dir, flush_secs=logc.get("flush_secs", 10))

# -------------------------- Datasets & Loaders -------------------------- #
train_dataset = FloorplanTrajectoryDataset_SupCon(
    h5_dir=paths["train_h5"],
    num_pos_per_floor=data["num_pos_per_floor"],
    enable_rotate_flip=data["enable_rotate_flip"],
    enable_traj_dropout=data["enable_traj_dropout"],
    traj_dropout_range=tuple(data["traj_dropout_range"]),
    enable_vp_floor_noise=data["enable_vp_floor_noise"],
    vp_noise_prob=data["vp_noise_prob"],
    vp_T=data["vp_T"],
    vp_T_max=data["vp_T_max"],
    vp_beta_start=data["vp_beta_start"],
    vp_beta_end=data["vp_beta_end"],
)

val_dataset = FloorplanTrajectoryDataset_SupCon(
    h5_dir=paths["val_h5"],
    num_pos_per_floor=data["num_pos_per_floor"],
    enable_rotate_flip=data["enable_rotate_flip"],
    enable_traj_dropout=data["enable_traj_dropout"],
    traj_dropout_range=tuple(data["traj_dropout_range"]),
    enable_vp_floor_noise=data["enable_vp_floor_noise"],
    vp_noise_prob=data["vp_noise_prob"],
    vp_T=data["vp_T"],
    vp_T_max=data["vp_T_max"],
    vp_beta_start=data["vp_beta_start"],
    vp_beta_end=data["vp_beta_end"],
)

train_loader = DataLoader(
    train_dataset,
    batch_size=data["batch_size"],
    shuffle=True,
    num_workers=data["num_workers"],
    pin_memory=bool(data.get("pin_memory", True)),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=data["batch_size"],
    shuffle=False,
    num_workers=data["num_workers"],
    pin_memory=bool(data.get("pin_memory", True)),
)

# -------------------------- Models -------------------------- #
embed_dim = modelc["embed_dim"]
f_in_channels = modelc.get("f_in_channels", 1)
t_in_channels = modelc.get("t_in_channels", 1)

model_f = ViTEncoder64(in_channels=f_in_channels, embed_dim=embed_dim).to(device)
model_t = ViTEncoder64(in_channels=t_in_channels, embed_dim=embed_dim).to(device)

# ---- Temperature / logit_scale setup ----
init_tau = float(lossc["temperature"])
learn_temperature = bool(lossc.get("learn_temperature", True))

# User-provided tau bounds (defaults: [init_tau, 0.1])
tau_min = float(lossc.get("tau_min", init_tau))
tau_max = float(lossc.get("tau_max", 0.1))
if tau_min > tau_max:
    tau_min, tau_max = tau_max, tau_min
tau_min = max(tau_min, 1e-8)  # avoid log(0)
tau_max = max(tau_max, tau_min)

# Clamp initial tau into bounds and convert to logit_scale = log(1/tau)
init_tau_clamped = min(max(init_tau, tau_min), tau_max)
_logit_scale_value = math.log(1.0 / init_tau_clamped)

if learn_temperature:
    logit_scale = nn.Parameter(torch.tensor(_logit_scale_value, device=device))
else:
    # frozen: plain tensor (no grads, not in optimizer)
    logit_scale = torch.tensor(_logit_scale_value, device=device)

resume_path = trainc.get("resume_path", None)

# -------------------------- Optimizer -------------------------- #
model_params = list(model_f.parameters()) + list(model_t.parameters())
base_lr = float(optimc.get("lr", 5e-3))
weight_decay = float(optimc.get("weight_decay", 0.05))
lr_temperature = float(lossc.get("lr_temperature", 5e-4))

if learn_temperature:
    optimizer = torch.optim.AdamW(
        [
            {"params": model_params, "lr": base_lr, "weight_decay": weight_decay},
            {"params": [logit_scale], "lr": lr_temperature, "weight_decay": 0.0},
        ]
    )
else:
    optimizer = torch.optim.AdamW(
        [{"params": model_params, "lr": base_lr, "weight_decay": weight_decay}]
    )

# -------------------------- Scheduler -------------------------- #
steps_per_epoch = len(train_loader)
epochs = int(trainc["epochs"])
total_steps = max(1, epochs * max(1, steps_per_epoch))

warmup_ratio = float(schedc.get("warmup_ratio", 0.01))
warmup_steps = max(1, int(warmup_ratio * total_steps))

warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer,
    start_factor=1e-6,
    end_factor=1.0,
    total_iters=warmup_steps,
)

cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=max(1, int(schedc.get("cosine_T_max_multiplier", 10.0) * total_steps)),
    eta_min=float(schedc.get("eta_min", 0.0)),
)

scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
)

global_step = 0
start_epoch = 0
best_val = float("inf")

# -------------------------- Resume -------------------------- #
if resume_path and os.path.isfile(resume_path):
    ckpt = torch.load(resume_path, map_location=device)
    model_f.load_state_dict(ckpt["model_floor_state_dict"])
    model_t.load_state_dict(ckpt["model_traj_state_dict"])

    if "logit_scale" in ckpt:
        if isinstance(logit_scale, nn.Parameter):
            logit_scale.data.copy_(ckpt["logit_scale"].to(device))
        else:
            # keep it as a tensor (frozen mode)
            logit_scale = ckpt["logit_scale"].to(device)

    # Try loading optimizer/scheduler, but tolerate param-group mismatches
    try:
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    except Exception as e:
        print(f"[Resume] Skipping optimizer_state_dict due to mismatch: {e}")
    try:
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    except Exception as e:
        print(f"[Resume] Skipping scheduler_state_dict due to mismatch: {e}")

    global_step = ckpt.get("global_step", 0)
    start_epoch = ckpt.get("epoch", 0)
    best_val = ckpt.get("best_val_loss", best_val)

    # Post-load: enforce tau bounds once
    ls_min = math.log(1.0 / tau_max)
    ls_max = math.log(1.0 / tau_min)
    if isinstance(logit_scale, nn.Parameter):
        with torch.no_grad():
            logit_scale.clamp_(min=ls_min, max=ls_max)
    else:
        ls = float(logit_scale)
        ls = max(min(ls, ls_max), ls_min)
        logit_scale = torch.tensor(ls, device=device)

    print(f"[Resume] Loaded {resume_path} | start_epoch={start_epoch}, "
          f"global_step={global_step}, best_val={best_val:.4f}")

# -------------------------- Loss-weight schedulers -------------------------- #
def _lin_ramp(epoch: int, e0: int, e1: int, start: float, end: float) -> float:
    """Linear ramp from start->end over [e0, e1]."""
    if e1 <= e0:
        return end if epoch >= e0 else start
    if epoch < e0:
        return start
    if epoch >= e1:
        return end
    t = (epoch - e0) / float(e1 - e0)
    return start + t * (end - start)

def get_loss_lambdas(epoch: int, lossc: dict, schedc: dict):
    """
    Returns epoch-wise (lambda_supcon, lambda_align, lambda_uni).

    Modes:
      - 'align_then_supcon': start with align, ramp up supcon after E; uni stays 0 (or override)
                             align can decay to align_tail; supcon can optionally decay to supcon_tail later.
      - 'supcon_then_align': start with supcon, ramp up align after E; supcon can optionally decay to supcon_tail.
      - 'none':               keep static weights from lossc, but optional supcon_tail still applies.

    Extra knobs (all optional):
      sched.loss_schedule_E: int (default 5)
      sched.loss_schedule_ramp: int (default 20)
      sched.align_tail: float (default 0.1)             # only used in align_then_supcon
      sched.lambda_uni_after: float (default 0.0)       # align_then_supcon: usually keep 0
      sched.supcon_tail: float or null (default null)   # if set, decay supcon to this value
      sched.supcon_tail_start: int (default E+R)        # epoch to begin supcon decay
      sched.supcon_tail_ramp: int (default 0)           # ramp length for the decay (0 = step)
    """
    mode = str(schedc.get("loss_schedule_mode", "supcon_then_align")).lower()
    E    = int(schedc.get("loss_schedule_E", 5))        # switch epoch
    R    = int(schedc.get("loss_schedule_ramp", 20))    # ramp duration

    base_align = float(lossc.get("lambda_align", 1.0))
    base_sup   = float(lossc.get("lambda_supcon", 1.0))
    base_uni   = float(lossc.get("lambda_uni", 0.0))

    align_tail = float(schedc.get("align_tail", 0.1))         # only used in option 1
    uni_after  = float(schedc.get("lambda_uni_after", 0.0))   # option 1 default: 0.0

    # SupCon tail knobs
    sup_tail        = schedc.get("supcon_tail", None)         # None => no tail
    tail_start      = int(schedc.get("supcon_tail_start", E + R))
    tail_ramp       = int(schedc.get("supcon_tail_ramp", 0))

    # --- compute pre-tail schedules ---
    if mode == "align_then_supcon":
        # align: base_align then decay to align_tail as supcon ramps
        lam_align0 = base_align if epoch < E else _lin_ramp(epoch, E, E + R, base_align, align_tail)
        # supcon: 0 -> base_sup over [E, E+R]
        lam_sup0   = 0.0 if epoch < E else _lin_ramp(epoch, E, E + R, 0.0, base_sup)
        lam_uni0   = uni_after
        # value at the start of tail phase for supcon
        sup_pre_at_start = 0.0 if tail_start < E else _lin_ramp(tail_start, E, E + R, 0.0, base_sup)
    elif mode == "supcon_then_align":
        lam_sup0   = base_sup
        lam_align0 = 0.0 if epoch < E else _lin_ramp(epoch, E, E + R, 0.0, base_align)
        lam_uni0   = base_uni
        sup_pre_at_start = base_sup
    else:  # 'none' or unknown -> fixed weights; still allow optional supcon tail
        lam_sup0, lam_align0, lam_uni0 = base_sup, base_align, base_uni
        sup_pre_at_start = base_sup

    # --- apply optional supcon tail decay ---
    if sup_tail is not None:
        sup_tail = float(sup_tail)
        if epoch < tail_start:
            lam_sup = lam_sup0
        else:
            # ramp from the pre-tail value (evaluated at tail_start) down/up to sup_tail
            pre = sup_pre_at_start
            lam_sup = _lin_ramp(epoch, tail_start, tail_start + max(0, tail_ramp), pre, sup_tail)
    else:
        lam_sup = lam_sup0

    return lam_sup, lam_align0, lam_uni0


# -------------------------- Train -------------------------- #
b_save_images = bool(trainc.get("save_images", False))
grad_clip = float(trainc.get("grad_clip", 1.0))

print("Starting training...")
img_save_dir = os.path.join(run_root, "debug_images")
os.makedirs(img_save_dir, exist_ok=True)

for epoch in range(start_epoch, epochs):
    model_f.train()
    model_t.train()

    # --- NEW: compute scheduled lambdas for this epoch ---
    lam_sup_epoch, lam_align_epoch, lam_uni_epoch = get_loss_lambdas(epoch, lossc, schedc)

    # Log weights per epoch
    writer.add_scalar("Weights/lambda_supcon", lam_sup_epoch, epoch)
    writer.add_scalar("Weights/lambda_align", lam_align_epoch, epoch)
    writer.add_scalar("Weights/lambda_uni", lam_uni_epoch, epoch)

    running_loss = 0.0
    start_time = time.time()

    with tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}/{epochs}", unit="batch") as pbar:
        for batch_idx, (floorplan, traj_pos, h5_path) in enumerate(train_loader):
            floorplan = floorplan.to(device)
            traj_pos = traj_pos.to(device)

            B, K = traj_pos.shape[0], traj_pos.shape[1]
            traj_flat = traj_pos.view(B * K, *traj_pos.shape[2:])

            if b_save_images:
                floor_vis = floorplan.cpu()
                traj_vis = traj_flat.cpu()

                floor_rgb = floor_vis.repeat(1, 3, 1, 1)
                traj_mask = (traj_vis > 0.5).float()
                traj_mask3 = traj_mask.repeat(1, 3, 1, 1)
                blue = torch.tensor([(0.55, 0.82, 1.0)]).view(1, 3, 1, 1)
                overlay = torch.where(traj_mask3 > 0, blue, floor_rgb)
                overlay_grid = make_grid(overlay[:8], nrow=4, padding=0, normalize=False)
                save_path = os.path.join(img_save_dir, f"epoch{epoch+1:03d}_batch{batch_idx+1:05d}.png")
                save_image(overlay_grid, save_path)

            optimizer.zero_grad()

            z_f = model_f(floorplan)
            z_t = model_t(traj_flat)

            loss, loss_sup, loss_align, loss_uni = contrastive_objective(
                z_f, z_t,
                enable_supcon=True,
                logit_scale=logit_scale,
                lambda_t2f=float(lossc["lambda_t2f"]),
                lambda_supcon=lam_sup_epoch,      # scheduled
                lambda_align=lam_align_epoch,     # scheduled
                lambda_uni=lam_uni_epoch,         # scheduled
                uni_t=float(lossc.get("uni_t", 2.0)),
            )

            loss.backward()
            model_params = list(model_f.parameters()) + list(model_t.parameters())
            grad_norm = torch.nn.utils.clip_grad_norm_(model_params, max_norm=grad_clip)
            optimizer.step()

            # Keep tau in [tau_min, tau_max] if learnable
            if learn_temperature:
                with torch.no_grad():
                    ls_min = math.log(1.0 / tau_max)
                    ls_max = math.log(1.0 / tau_min)
                    logit_scale.clamp_(min=ls_min, max=ls_max)

            # Logging
            curr_logit    = float(logit_scale.detach().cpu())               # log(1/tau)
            curr_inv_tau  = float(torch.exp(logit_scale.detach()).cpu())    # 1/tau
            curr_tau      = float(torch.exp(-logit_scale.detach()).cpu())   # tau
            writer.add_scalar("logit_scale/log_iter", curr_logit, global_step)
            writer.add_scalar("logit_scale/exp_iter", curr_inv_tau,  global_step)
            writer.add_scalar("tau/iter", curr_tau, global_step)
            writer.add_scalar("grad_norm/iter", float(grad_norm), global_step)

            scheduler.step()
            global_step += 1

            batch_loss = float(loss.item())
            running_loss += batch_loss
            pbar.set_postfix({
                "Batch Loss": f"{batch_loss:.4f}",
                "Supcon Loss": f"{lam_sup_epoch * float(loss_sup):.4f}",
                "Align Loss": f"{lam_align_epoch * float(loss_align):.4f}",
                "Unif Loss":  f"{lam_uni_epoch * float(loss_uni):.4f}",
                "tau": f"{curr_tau:.4f}",
            })
            pbar.update(1)

            if (batch_idx + 1) % 50 == 0:
                print(f"[Epoch {epoch+1}, Batch {batch_idx+1}] Loss: {batch_loss:.4f} | tau={curr_tau:.4f}")

    avg_loss = running_loss / max(1, len(train_loader))
    elapsed = time.time() - start_time
    print(f"Epoch {epoch+1} done | Avg Loss: {avg_loss:.4f} | Time: {elapsed:.2f}s")
    writer.add_scalar("Loss/Train", avg_loss, epoch)
    writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)
    writer.add_scalar("logit_scale/log_epoch", float(logit_scale.detach().cpu()), epoch)
    writer.add_scalar("logit_scale/exp_epoch", float(torch.exp(logit_scale.detach()).cpu()), epoch)
    writer.add_scalar("tau/epoch", float(torch.exp(-logit_scale.detach()).cpu()), epoch)

    # -------------------------- Validation -------------------------- #
    model_f.eval()
    model_t.eval()
    val_loss = 0.0
    with torch.no_grad():
        for floorplan, traj_pos, h5_path in val_loader:
            floorplan = floorplan.to(device)
            traj_pos = traj_pos.to(device)
            B, K = traj_pos.shape[0], traj_pos.shape[1]
            traj_flat = traj_pos.view(B * K, *traj_pos.shape[2:])
            z_f = model_f(floorplan)
            z_t = model_t(traj_flat)
            vloss, _, _, _ = contrastive_objective(
                z_f, z_t,
                enable_supcon=True,
                logit_scale=logit_scale,
                lambda_t2f=float(lossc["lambda_t2f"]),
                lambda_supcon=lam_sup_epoch,     # scheduled (same epoch)
                lambda_align=lam_align_epoch,    # scheduled
                lambda_uni=lam_uni_epoch,        # scheduled
                uni_t=float(lossc.get("uni_t", 2.0)),
            )
            val_loss += float(vloss.item())

    avg_val_loss = val_loss / max(1, len(val_loader))
    print(f"Validation Loss: {avg_val_loss:.4f}")
    writer.add_scalar("Loss/Val", avg_val_loss, epoch)

    # -------------------------- Save ckpts -------------------------- #
    last_path = os.path.join(ckpt_dir, "last.pth")
    state = {
        "epoch": epoch + 1,
        "model_floor_state_dict": model_f.state_dict(),
        "model_traj_state_dict": model_t.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "global_step": global_step,
        "train_loss": avg_loss,
        "val_loss": avg_val_loss,
        "best_val_loss": best_val,
        "logit_scale": logit_scale.detach().cpu(),
        "config_path": config_save_path,
    }
    torch.save(state, last_path)

    if avg_val_loss < best_val:
        best_val = avg_val_loss
        state["best_val_loss"] = best_val
        best_path = os.path.join(ckpt_dir, "best.pth")
        torch.save(state, best_path)
        print(f"==> New best! Saved {best_path} (val={best_val:.4f})")

print("Training complete!")
writer.close()
