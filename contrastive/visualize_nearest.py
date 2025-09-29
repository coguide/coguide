import os, glob, h5py, random
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.utils import make_grid, save_image

# ======= config =======
# ckpt_path    = "logs/contrastive_basic_batchsize_850_embed_128_20250815_042345/checkpoints/best.pth"#"logs/contrastive_basic_batchsize_800_embed_128_20250811_164845/checkpoints/best.pth"                 # your checkpoint
# ckpt_path = "logs/contrastive_bs_1700_intlosswt_0.0_emb_512_tau_0.02_taulr_0.0005_20250824_190000/checkpoints/best.pth"
ckpt_path = "logs/contrastive_bs_160_intlosswt_0.0_emb_128_tau_0.08_taulr_0.0005_20250827_231439/checkpoints/best.pth"
test_h5_dir  = "datasets/Full_HouseExpo_Data/val"         # your test H5 folder
device       = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
target_size  = (64, 64)   # (H, W) expected by encoders
embed_dim    = 128
k_neighbors  = 10
traj_sample_per_file = 30
batch_encode = 1024
out_dir      = f"analysis/retrieval_{traj_sample_per_file}_traj_new/grids"
os.makedirs(out_dir, exist_ok=True)
random.seed(0)

# ======= models =======
from models.encoders import ViTEncoder64, ResNetEncoder  # pick what you trained

def load_models(ckpt_path, embed_dim, in_channels=1, backbone="vit"):
    if backbone == "vit":
        model_f = ViTEncoder64(in_channels=in_channels, embed_dim=embed_dim).to(device)
        model_t = ViTEncoder64(in_channels=in_channels, embed_dim=embed_dim).to(device)
    else:
        model_f = ResNetEncoder(in_channels=in_channels, embed_dim=embed_dim).to(device)
        model_t = ResNetEncoder(in_channels=in_channels, embed_dim=embed_dim).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    mf_key = 'model_floor_state_dict' if 'model_floor_state_dict' in ckpt else 'model_f_state_dict'
    mt_key = 'model_traj_state_dict'  if 'model_traj_state_dict'  in ckpt else 'model_t_state_dict'
    model_f.load_state_dict(ckpt[mf_key])
    model_t.load_state_dict(ckpt[mt_key])

    model_f.eval(); model_t.eval()
    return model_f, model_t

# ======= H5 + image utils =======
def resize_nn(arr: np.ndarray, size=(64,64)) -> np.ndarray:
    """Nearest-neighbor resize for binary-like arrays in [0,1]."""
    pil = Image.fromarray((arr * 255).astype(np.uint8))
    pil = pil.resize((size[1], size[0]), resample=Image.NEAREST)
    out = np.array(pil, dtype=np.uint8).astype(np.float32) / 255.0
    return (out > 0.5).astype(np.float32)

def rasterize_traj(coords: np.ndarray, H: int, W: int) -> np.ndarray:
    """coords: (N,2) as (row, col). Returns (H,W) mask in {0,1}."""
    img = np.zeros((H, W), dtype=np.float32)
    if coords.size == 0:
        return img
    r = np.clip(coords[:, 0], 0, H - 1)
    c = np.clip(coords[:, 1], 0, W - 1)
    img[r, c] = 1.0
    return img

def load_h5_floorplan(fp: h5py.File) -> np.ndarray:
    """Returns (H,W) float32 in {0,1}."""
    floor = np.array(fp['floorplan'])
    return (floor > 127).astype(np.float32)

# ======= data collection =======
def collect_test_items(h5_dir, target_size):
    """
    For each H5: return
      - floor_t: (1,H,W) tensor
      - traj_comp_t: (1,H,W) tensor with 30 sampled trajectories union-ed
    """
    floors, traj_composites, metas = [], [], []
    paths = sorted(glob.glob(os.path.join(h5_dir, "*.h5")))
    for p in paths:
        with h5py.File(p, 'r') as f:
            # floor
            floor = load_h5_floorplan(f)
            H, W = floor.shape
            if (H, W) != target_size:
                floor = resize_nn(floor, target_size)
                H, W = target_size
            floor_t = torch.from_numpy(floor).unsqueeze(0)  # (1,H,W)

            # composite trajectory: sample up to 30
            comp = np.zeros((H, W), dtype=np.float32)
            if 'trajectories' in f and len(f['trajectories'].keys()) > 0:
                names = list(f['trajectories'].keys())
                sample_n = min(traj_sample_per_file, len(names))
                for name in random.sample(names, sample_n):
                    coords = np.array(f['trajectories'][name], dtype=np.int64)
                    mask = rasterize_traj(coords, H, W)
                    comp = np.maximum(comp, mask)   # union
            traj_comp_t = torch.from_numpy(comp).unsqueeze(0)  # (1,H,W)

            floors.append(floor_t)
            traj_composites.append(traj_comp_t)
            metas.append({"h5_path": p})
    return floors, traj_composites, metas

# ======= encode helpers =======
@torch.no_grad()
def encode_all(model: nn.Module, imgs, batch=1024):
    embs = []
    for i in range(0, len(imgs), batch):
        x = torch.stack(imgs[i:i+batch], 0).to(device)    # (B,1,H,W)
        z = model(x)                                      # (B,D)
        z = F.normalize(z, dim=-1)
        embs.append(z)
    return torch.cat(embs, 0)

# ======= visualization =======
def save_row(traj_1HW, gt_floor_1HW, top_floor_tensors, out_path):
    """
    Row: [trajectory (on blank) | GT floor (with traj) | Top-10 floors (each with traj overlay)]
    """
    H, W = traj_1HW.shape[-2:]
    blank = traj_1HW.new_zeros(1, H, W)

    # first tile = trajectory alone on blank background, light blue
    traj_tile = overlay_traj_rgb(blank, traj_1HW)

    # GT tile with overlay
    gt_tile = overlay_traj_rgb(gt_floor_1HW, traj_1HW)

    # retrieved floors with overlay
    top_tiles = [overlay_traj_rgb(t, traj_1HW) for t in top_floor_tensors]

    tiles = [traj_tile, gt_tile] + top_tiles
    grid = make_grid(torch.stack(tiles, 0), nrow=len(tiles), padding=2, normalize=False)
    save_image(grid, out_path)

def overlay_traj_rgb(base_1HW: torch.Tensor, traj_1HW: torch.Tensor, color=(0.55, 0.82, 1.0)) -> torch.Tensor:
    """
    Overlay traj (1,H,W) onto a grayscale base (1,H,W). Returns (3,H,W).
    color is light blue in [0,1].
    """
    base_rgb = base_1HW.repeat(3, 1, 1)  # grayscale -> RGB
    mask3 = (traj_1HW > 0.5).float().repeat(3, 1, 1)
    color_rgb = base_rgb.new_tensor(color).view(3, 1, 1)
    out = torch.where(mask3 > 0, color_rgb, base_rgb).clamp(0, 1)
    return out

# ======= main =======
def main():
    print("Loading models...")
    model_f, model_t = load_models(ckpt_path, embed_dim, in_channels=1, backbone="vit")  # or "resnet"

    print("Gathering test items...")
    floors, composites, metas = collect_test_items(test_h5_dir, target_size)
    print(f"Found {len(floors)} H5 files in test.")

    if len(floors) == 0:
        raise RuntimeError("No H5 files found in test dir.")

    # Embed all floorplans once; embed the composite trajectories (one per file)
    print("Encoding floorplans...")
    floor_embs = encode_all(model_f, floors, batch=batch_encode)        # (Nf,D)
    print("Encoding composite trajectories (30-sample union)...")
    traj_embs  = encode_all(model_t, composites, batch=batch_encode)    # (Nf,D) one per file

    # ---- Retrieval: INCLUDE GT in Top-10 ranking, and still show GT tile up front ----
    sims = traj_embs @ floor_embs.T  # (Nf, Nf) cosine
    for i in range(len(composites)):
        gt_idx  = i  # composite corresponds to same file's floor
        sim_row = sims[i]

        # GT similarity and 1-based rank (for verification)
        gt_sim = sim_row[gt_idx].item()
        rank_desc = torch.argsort(sim_row, descending=True)
        gt_rank = (rank_desc == gt_idx).nonzero(as_tuple=False).item() + 1

        # Take Top-K INCLUDING GT
        K = min(k_neighbors, len(floors))
        top_vals, top_idx = torch.topk(sim_row, k=K, largest=True, sorted=True)

        # Build tiles: trajectory | GT | Top-10 (GT may appear again as Top-1 — desired)
        gt_floor  = floors[gt_idx]
        top_tiles = [floors[j] for j in top_idx.tolist()]

        out_path = os.path.join(out_dir, f"file_{i:04d}_GTrank{gt_rank}_GTsim{gt_sim:.3f}.png")
        save_row(composites[i], gt_floor, top_tiles, out_path)

        is_top1_gt = (top_idx[0].item() == gt_idx)
        print(f"Saved: {out_path} | GT rank: {gt_rank} | GT sim: {gt_sim:.3f} | Top1 is GT: {is_top1_gt}")

if __name__ == "__main__":
    main()
