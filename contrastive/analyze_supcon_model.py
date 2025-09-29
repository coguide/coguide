#!/usr/bin/env python3
import os, argparse, yaml
from typing import List, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import torch.nn as nn

# ---------- optional fast A* ----------
try:
    import pyastar2d
    HAS_PYASTAR = True
except Exception:
    HAS_PYASTAR = False

# ---------- encoders (ViT only, per your trainer) ----------
from models.encoders import ViTEncoder64


# ---------- A* helpers ----------
def _grid_from_floor(floor01, wall_buffer=0):
    """
    floor01: np.uint8 (H,W) where free=1, wall=0
    Returns a cost grid for pyastar2d: free=1.0, wall=inf
    """
    if wall_buffer > 0:
        from scipy.ndimage import binary_dilation
        walls = (floor01 == 0)
        floor01 = np.where(binary_dilation(walls, iterations=wall_buffer), 0, floor01)
    return np.where(floor01 == 1, 1.0, np.inf).astype(np.float32)

def _astar_mask(grid, start, goal, allow_diagonal=True):
    if not HAS_PYASTAR:
        return None
    path = pyastar2d.astar_path(grid, start, goal, allow_diagonal=allow_diagonal)
    if path is None:
        return None
    mask = np.zeros(grid.shape, dtype=np.uint8)
    for (yy, xx) in path:
        mask[int(yy), int(xx)] = 1
    return mask

def _sample_pairs(floor01, max_pairs=300, seed=1234):
    rng = np.random.default_rng(seed)
    free = np.argwhere(floor01 == 1)
    pairs, tries = [], 0
    if len(free) < 2:
        return pairs
    while len(pairs) < max_pairs and tries < max_pairs * 20:
        tries += 1
        s_idx, g_idx = rng.choice(len(free), size=2, replace=False)
        pairs.append((tuple(map(int, free[s_idx])), tuple(map(int, free[g_idx]))))
    return pairs

def _union_from_k(grid, pairs, k, allow_diagonal=True):
    H, W = grid.shape
    union = np.zeros((H, W), dtype=np.uint8)
    used, i = 0, 0
    while used < k and i < len(pairs):
        s, g = pairs[i]; i += 1
        mask = _astar_mask(grid, s, g, allow_diagonal=allow_diagonal)
        if mask is None or mask.sum() <= 1:
            continue
        union |= mask
        used += 1
    return union, used

def _build_mods_list(gt_list):
    """
    Simple, deterministic edits to create (MOD1, MOD2) from each GT,
    identical to your original analysis utility.
    """
    mods = []
    for idx, (_, floor_gt) in enumerate(gt_list, start=0):
        if idx == 0:
            m1 = floor_gt.copy(); m1[12:40, 40] = 1
            m2 = floor_gt.copy(); m2[12:22, 22] = 1
        elif idx == 1:
            m1 = floor_gt.copy(); m1[8:23, 52] = 1
            m2 = floor_gt.copy(); m2[8:23, 47] = 0
        elif idx == 2:
            m1 = floor_gt.copy(); m1[22:36, 24] = 1
            m2 = floor_gt.copy(); m2[34:48, 39] = 0
        else:
            m1 = floor_gt.copy(); m2 = floor_gt.copy()
        mods.append((m1, m2))
    return mods


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser("Cosine Alignment vs K (own vs other) — ViT-only")
    ap.add_argument("--run_root", required=True,
                    help="Run root containing checkpoints/best.pth and config_used.yaml")
    ap.add_argument("--images_dir", required=True, help="Folder with the 3 floor images")
    ap.add_argument("--base_names", nargs="+", required=True, help="e.g. image1.png image2.png image3.png")
    ap.add_argument("--sizes", default="10,15,20,30,40", help="Comma list of K values")
    ap.add_argument("--repeat", type=int, default=5, help="Random unions per K (averaged)")
    ap.add_argument("--wall_buffer", type=int, default=0)
    ap.add_argument("--allow_diagonal", action="store_true", default=True)
    ap.add_argument("--device", type=str, default=None, help="Override device (e.g., cuda:0)")
    args = ap.parse_args()

    if not HAS_PYASTAR:
        print("[ERROR] pyastar2d not found. Install it to generate A* unions.")
        return

    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]

    # ---- resolve paths inside run_root ----
    ckpt_path = os.path.join(args.run_root, "checkpoints", "best.pth")
    cfg_path  = os.path.join(args.run_root, "config_used.yaml")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing config: {cfg_path}")

    # ---- load config
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    # ---- device (match trainer behavior)
    want_dev = args.device or cfg.get("device", "cuda:0")
    if want_dev.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA not available; falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(want_dev)
    print("device:", device)

    # ---- models: ViT only (match trainer)
    modelc = cfg.get("model", {})
    embed_dim = int(modelc.get("embed_dim", 256))
    f_in = int(modelc.get("f_in_channels", 1))
    t_in = int(modelc.get("t_in_channels", 1))

    model_f = ViTEncoder64(in_channels=f_in, embed_dim=embed_dim).to(device)
    model_t = ViTEncoder64(in_channels=t_in, embed_dim=embed_dim).to(device)

    # ---- load checkpoint (match trainer keys)
    ckpt = torch.load(ckpt_path, map_location=device)
    model_f.load_state_dict(ckpt["model_floor_state_dict"])
    model_t.load_state_dict(ckpt["model_traj_state_dict"])
    model_f.eval(); model_t.eval()

    # ---- output dir = run_root
    outdir = args.run_root
    os.makedirs(outdir, exist_ok=True)

    # ---- load 3 floors
    gts: List[Tuple[str, np.ndarray]] = []
    for bn in args.base_names:
        p = os.path.join(args.images_dir, bn)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing image: {p}")
        arr = np.array(Image.open(p).convert("L"))
        if arr.shape[:2] != (64, 64):
            arr = cv2.resize(arr, (64, 64), interpolation=cv2.INTER_NEAREST)
        # binarize: free=1, wall=0
        gts.append((bn, (arr >= 127).astype(np.uint8)))

    mods_per_floor = _build_mods_list(gts)

    # ---- floor tensors & embeddings
    floors, floors_meta = [], []
    for floor_id, (name, floor_gt) in enumerate(gts, start=1):
        m1, m2 = mods_per_floor[floor_id - 1]
        for vname, vimg in [("GT", floor_gt), ("MOD1", m1), ("MOD2", m2)]:
            floors.append(torch.from_numpy(vimg.astype(np.float32))[None, ...])  # (1,64,64)
            floors_meta.append({"floor_id": floor_id, "variant": vname, "name": name})
    floors_t = torch.stack(floors, dim=0).to(device)  # (9,1,64,64)

    with torch.no_grad():
        z_f = model_f(floors_t)  # (9,D), assumed normalized by your ViTEncoder64

    def floor_index(fid, vname):
        return (fid - 1) * 3 + {"GT": 0, "MOD1": 1, "MOD2": 2}[vname]

    # ---- compute own vs other similarities
    R = int(args.repeat)
    results = {}  # (floor_id, vname) -> {K: (own_mean, other_mean)}

    print("\n[analyze] computing unions & similarities (own vs other)...")
    for floor_id, (name, floor_gt) in enumerate(gts, start=1):
        m1, m2 = mods_per_floor[floor_id - 1]
        variants = [("GT", floor_gt), ("MOD1", m1), ("MOD2", m2)]

        pairs = _sample_pairs(floor_gt, max_pairs=max(max(sizes) * R * 2, 300), seed=1337 + floor_id)
        grids = {vname: _grid_from_floor(vimg, wall_buffer=args.wall_buffer) for vname, vimg in variants}

        for vname, _ in variants:
            key = (floor_id, vname)
            results[key] = {}
            own_idx = floor_index(floor_id, vname)
            other_idx = [i for i in range(len(floors_meta)) if i != own_idx]

            for K in sizes:
                own_sims, other_sims = [], []
                for _ in range(R):
                    u, used = _union_from_k(grids[vname], pairs, K, allow_diagonal=args.allow_diagonal)
                    if used == 0:
                        continue
                    u_t = torch.from_numpy(u.astype(np.float32))[None, None, ...].to(device)  # (1,1,64,64)
                    with torch.no_grad():
                        zu = model_t(u_t)               # (1,D)
                        sims = (zu @ z_f.t())[0]        # (9,)
                        own_sims.append(float(sims[own_idx].item()))
                        other_sims.append(float(sims[other_idx].mean().item()))
                own_m = float(np.mean(own_sims)) if own_sims else float("nan")
                other_m = float(np.mean(other_sims)) if other_sims else float("nan")
                results[key][K] = (own_m, other_m)

    # ---- pretty print
    sizes_str = "  ".join([f"K={K:>2d}" for K in sizes])
    print("\n[cosine mean] OWN (solid) / OTHER (dotted). Higher is better.")
    print(f"Floor Variant   {sizes_str}")
    print("-" * (16 + len(sizes_str)))
    for floor_id in [1, 2, 3]:
        for vname in ["GT", "MOD1", "MOD2"]:
            row_own = "  ".join([f"{results[(floor_id, vname)][K][0]:6.3f}" for K in sizes])
            row_oth = "  ".join([f"{results[(floor_id, vname)][K][1]:6.3f}" for K in sizes])
            print(f"{floor_id:^5} {vname:<7}   {row_own}")
            print(f"{'':^5} {'other':<7}   {row_oth}")

    # ---- save CSV in run_root
    csv_path = os.path.join(outdir, "cosine_alignment_own_other.csv")
    with open(csv_path, "w") as f:
        header = ["floor_id", "variant", "K", "own_mean", "other_mean"]
        f.write(",".join(header) + "\n")
        for floor_id in [1, 2, 3]:
            for vname in ["GT", "MOD1", "MOD2"]:
                for K in sizes:
                    own_m, oth_m = results[(floor_id, vname)][K]
                    f.write(f"{floor_id},{vname},{K},{own_m:.6f},{oth_m:.6f}\n")

    # ---- plot: 1×3 (one subplot per floor)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=140, sharey=True)
    colors = {"GT": "#2ca02c", "MOD1": "#e377c2", "MOD2": "#1f77b4"}

    for floor_id, ax in zip([1, 2, 3], axes):
        for vname in ["GT", "MOD1", "MOD2"]:
            own = [results[(floor_id, vname)][K][0] for K in sizes]
            oth = [results[(floor_id, vname)][K][1] for K in sizes]
            ax.plot(sizes, own, "-", marker="o", label=f"{vname} (own)", color=colors[vname])
            ax.plot(sizes, oth, ":", marker="o", label=f"{vname} (other)", color=colors[vname], alpha=0.9)
        ax.set_title(f"Floor {floor_id}")
        ax.set_xlabel("Union size K")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Cosine similarity (union → floor)")
    axes[-1].legend(ncol=1, fontsize=8)
    plt.tight_layout()

    ep = ckpt.get("epoch", None)
    tag = f"epoch_{ep}" if ep is not None else "epoch_unknown"
    out_png = os.path.join(outdir, f"cosine_alignment_own_vs_other_{tag}.png")
    plt.savefig(out_png); plt.close()

    print(f"\n[done] saved figure: {out_png}")
    print(f"[done] saved CSV:    {csv_path}")


if __name__ == "__main__":
    main()
 
# python analyze_supcon_model.py --run_root logs_sch_losses/contrastive_bs_496_emb_256_lalign_1.0_luni_0.0_lsupcon_1.0_lt2f_0.5_alpha_1.0_wtasone_True_tau_0.08_taulr_0.0001_learnTau_True_tauMin_0.01_tauMax_0.15_20250913_234312 --images_dir datasets/supcon_analysis --base_names image1.png image2.png image3.png --sizes 1,3,5,10,15,20,30,40,50 --repeat 5 --device cuda:0
