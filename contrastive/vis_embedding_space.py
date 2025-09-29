#!/usr/bin/env python3
import os, argparse, random
import numpy as np
import torch
from PIL import Image
import cv2
import matplotlib.pyplot as plt

# ====== encoders ======
from models.encoders import ViTEncoder64

# ====== A* ======
try:
    import pyastar2d
    HAS_PYASTAR = True
except Exception:
    HAS_PYASTAR = False

# ====== DR backends ======
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

# ====== optional interactive plot ======
try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False


# ---------------- utils ----------------
def set_seed(seed=1234):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def reduce_dim(X, method='tsne', seed=1234, pca_first=True, pca_dims=50):
    """Euclidean DR robust for small-N; mild defaults."""
    X = np.asarray(X)
    n, d = X.shape
    if n <= 2:
        return PCA(n_components=min(2, d), random_state=seed).fit_transform(X)
    if pca_first and d > 2:
        max_pca = max(1, min(pca_dims, d, n - 1))
        X = PCA(n_components=max_pca, random_state=seed).fit_transform(X)

    m = method.lower()
    if m == 'tsne':
        perp = max(3, min(10, n - 1))
        tsne = TSNE(
            n_components=2, perplexity=perp, n_iter=1500, early_exaggeration=8.0,
            learning_rate=max(10, n / 2), metric='euclidean', init='pca',
            random_state=seed, angle=0.5
        )
        return tsne.fit_transform(X)
    elif m == 'umap' and HAS_UMAP:
        reducer = umap.UMAP(
            n_components=2, n_neighbors=min(10, max(5, n - 1)), min_dist=0.05,
            metric='euclidean', random_state=seed
        )
        return reducer.fit_transform(X)
    else:
        Y = PCA(n_components=min(2, X.shape[1]), random_state=seed).fit_transform(X)
        if Y.shape[1] == 1:
            Y = np.concatenate([Y, np.zeros_like(Y)], axis=1)
        return Y

def save_mask01(img01, path):
    Image.fromarray((img01.astype(np.uint8) * 255)).save(path)

def grid_from_floor(floor01, wall_buffer=0):
    if wall_buffer > 0:
        from scipy.ndimage import binary_dilation
        walls = (floor01 == 0)
        floor01 = np.where(binary_dilation(walls, iterations=wall_buffer), 0, floor01)
    return np.where(floor01 == 1, 1.0, np.inf).astype(np.float32)

def astar_path_mask(grid, start, goal, allow_diagonal=True):
    path = pyastar2d.astar_path(grid, start, goal, allow_diagonal=allow_diagonal)
    if path is None: return None
    mask = np.zeros(grid.shape, dtype=np.uint8)
    for (yy,xx) in path:
        mask[int(yy), int(xx)] = 1
    return mask

def sample_common_pairs(floor01, max_pairs=60, seed=1234):
    rng = np.random.default_rng(seed)
    free = np.argwhere(floor01 == 1)
    pairs, tries = [], 0
    while len(pairs) < max_pairs and tries < max_pairs * 20 and len(free) >= 2:
        tries += 1
        s_idx, g_idx = rng.choice(len(free), size=2, replace=False)
        pairs.append((tuple(map(int, free[s_idx])), tuple(map(int, free[g_idx]))))
    return pairs

def union_from_first_k_pairs(grid, pairs, k, allow_diagonal=True):
    H,W = grid.shape
    union = np.zeros((H,W), dtype=np.uint8)
    used, i = 0, 0
    while used < k and i < len(pairs):
        s, g = pairs[i]; i += 1
        mask = astar_path_mask(grid, s, g, allow_diagonal=allow_diagonal)
        if mask is None or mask.sum() <= 1: continue
        union |= mask; used += 1
    return union, used

# ---------- define your two mods per floor here (explicit) ----------
def build_mods_list_per_floor(gt_list):
    """
    gt_list: list of (name, floor_gt01)
    Returns: list of (m1, m2) numpy uint8 masks for each GT, in order.
    """
    mods = []
    for idx, (_, floor_gt) in enumerate(gt_list, start=0):
        # Default: the exact edits you requested; tweak per floor as needed
        if idx == 0:
            m1 = floor_gt.copy(); m1[12:40, 40] = 1
            m2 = floor_gt.copy(); m2[12:22, 22] = 1
        elif idx == 1:
            m1 = floor_gt.copy(); m1[8:23, 52] = 1
            m2 = floor_gt.copy(); m2[8:23, 47] = 0
        elif idx == 2:
            m1 = floor_gt.copy(); m1[22:36, 24] = 1
            m2 = floor_gt.copy(); m2[34:48, 39] = 0
        mods.append((m1, m2))
    return mods


# ==============================
# Main: GT → modify FP → recompute with SAME start/stop → embed → t-SNE
# ==============================


def main():
    ap = argparse.ArgumentParser("Visualize embedding shifts under floorplan edits using same (start, stop) pairs")
    ap.add_argument("--folder", default='/home/HouseExpo_resized/check2', help="Folder with floorplan PNGs")
    ap.add_argument("--ckpt", default="contrastive/logs_supcon_align_sep17/contrastive_cuda:6_bs_496_emb_256_lalign_1.0_luni_0.0_lsupcon_1.0_lt2f_0.5_alpha_1.0_wtasone_True_tau_0.08_taulr_0.0001_learnTau_True_tauMin_0.005_tauMax_0.15_20250916_221954/checkpoints/best.pth", help="Checkpoint with model_floor_state_dict/model_traj_state_dict")
    ap.add_argument("--batch", type=int, default=1, help="Batch size (keep 1 for single FP demo)")
    ap.add_argument("--num-paths", type=int, default=1, help="Valid paths per image (GT)")
    ap.add_argument("--wall-buffer", type=int, default=0, help="Dilate walls to avoid 1px corridors")
    ap.add_argument("--emb-dim", type=int, default=256)
    ap.add_argument("--method", choices=["tsne","umap","pca"], default="tsne")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--outdir", default="viz_runs/emb_space_sc_align")
    ap.add_argument("--device", default="cuda:7")
    # edit controls
    ap.add_argument("--sizes", type=int, nargs="+", default=[1,3,5,10,15,20,30,40,50],
                    help="trajectory counts to sweep")
    ap.add_argument("--max-pairs", type=int, default=50, help="pool of common (start,goal) pairs")
    ap.add_argument("--allow-diagonal", action="store_true", default=True)
    ap.add_argument("--mod1-center", type=int, nargs=2, default=[32,32], help="y x for mod1 patch")
    ap.add_argument("--mod2-center", type=int, nargs=2, default=[20,20], help="y x for mod2 patch")
    args = ap.parse_args()



    # ---------- load three GT floors by fixed names ----------
    base_names = ["image1.png", "image2.png", "image3.png"]
    gts = []
    for bn in base_names:
        p = os.path.join(args.folder, bn)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Expected {bn} in {args.folder}")
        arr = np.array(Image.open(p).convert("L"))
        if arr.shape[:2] != (64,64):
            arr = cv2.resize(arr, (64,64), interpolation=cv2.INTER_NEAREST)
        gts.append((bn, (arr >= 127).astype(np.uint8)))

    # ---------- construct explicit mods per floor (before main loop) ----------
    mods_per_floor = build_mods_list_per_floor(gts)  # list of (m1, m2) for floor1..floor3

    # ---------- build floors & traj unions across all floors/variants ----------
    floors = []      # tensors (1,64,64)
    floors_meta = [] # dicts: floor_id (1..3), variant in {GT,MOD1,MOD2}

    trajs = []       # tensors (1,64,64)
    trajs_meta = []  # dicts: floor_id, variant, K

    for floor_id, (name, floor_gt) in enumerate(gts, start=1):
        m1, m2 = mods_per_floor[floor_id-1]
        variants = [("GT", floor_gt), ("MOD1", m1), ("MOD2", m2)]

        # push the 3 floor images (one per variant)
        for vname, vimg in variants:
            floors.append(torch.from_numpy(vimg.astype(np.float32))[None, ...])
            floors_meta.append({"floor_id": floor_id, "variant": vname})

        # pairs from GT free cells only, reused for mods of same floor
        pairs = sample_common_pairs(floor_gt, max_pairs=args.max_pairs, seed=args.seed + floor_id)
        # grids
        grids = {vname: grid_from_floor(vimg, wall_buffer=args.wall_buffer) for vname, vimg in variants}

        # sweep K for each variant
        for K in args.sizes:
            for vname in ["GT", "MOD1", "MOD2"]:
                u, used = union_from_first_k_pairs(grids[vname], pairs, K, allow_diagonal=args.allow_diagonal)
                trajs.append(torch.from_numpy(u.astype(np.float32))[None, ...])
                trajs_meta.append({"floor_id": floor_id, "variant": vname, "K": used})

        # sanity dumps per floor
        sdir = os.path.join(args.outdir, f"sanity_floor{floor_id}")
        os.makedirs(sdir, exist_ok=True)
        save_mask01(floor_gt, os.path.join(sdir, "floor_GT.png"))
        save_mask01(m1,       os.path.join(sdir, "floor_MOD1.png"))
        save_mask01(m2,       os.path.join(sdir, "floor_MOD2.png"))

    # ---------- to batches ----------
    floors_t = torch.stack(floors, dim=0)  # (9,1,64,64)
    trajs_t  = torch.stack(trajs,  dim=0)  # (9*len(K),1,64,64)

    # ---------- models ----------
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model_f = ViTEncoder64(in_channels=1, embed_dim=args.emb_dim).to(device)
    model_t = ViTEncoder64(in_channels=1, embed_dim=args.emb_dim).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model_f.load_state_dict(ckpt["model_floor_state_dict"])
    model_t.load_state_dict(ckpt["model_traj_state_dict"])
    model_f.eval(); model_t.eval()

    with torch.no_grad():
        z_f = model_f(floors_t.to(device))    # (9, D)
        z_t = model_t(trajs_t.to(device))     # (9*|K|, D)

    # ---------- DR ----------
    Z = np.concatenate([z_f.cpu().numpy(), z_t.cpu().numpy()], axis=0)
    Y2 = reduce_dim(Z, method=args.method, seed=args.seed, pca_first=False, pca_dims=50)

    n_f = z_f.shape[0]
    idx_f = list(range(0, n_f))
    idx_t = list(range(n_f, Y2.shape[0]))

    # ---------- plotting (matplotlib) ----------
    # Colors by variant (consistent across floors)
    mpl_colors = {"GT":"#2ca02c", "MOD1":"#e377c2", "MOD2":"#1f77b4"}  # green, pink, blue
    # Shapes by floor_id
    floor_shape = {1:"s", 2:"o", 3:"*"}  # square, circle, diamond

    # trajectory size scaling (nonlinear so bigger K stands out)
    Ks = [m["K"] for m in trajs_meta]
    Kmin, Kmax = max(1, min(Ks)), max(1, max(Ks))
    def size_for_K(K, smin=28, smax=480, gamma=1.35):
        if Kmax == Kmin: return 0.5*(smin+smax)
        t = max(0.0, min(1.0, (K - Kmin)/(Kmax - Kmin)))
        return smin + (t**gamma) * (smax - smin)

    plt.figure(figsize=(8.6,7.4), dpi=160)

    # floors (solid markers)
    for i, meta in enumerate(floors_meta):
        xy = Y2[idx_f[i]]
        c = mpl_colors[meta["variant"]]
        m = floor_shape[meta["floor_id"]]
        plt.scatter(xy[0], xy[1], marker=m, s=160, c=c, alpha=0.95)

    # trajectories (hollow markers with thick edge), shape by floor
    for j, meta in enumerate(trajs_meta):
        xy = Y2[idx_t[j]]
        c = mpl_colors[meta["variant"]]
        m = floor_shape[meta["floor_id"]]
        s = size_for_K(meta["K"])
        plt.scatter(xy[0], xy[1], marker=m, s=s,
                    facecolors='none', edgecolors=c, linewidths=2.4, alpha=0.95)

    # Legend: shapes per floor (solid=hollow examples) + color guide for variants
    for fid in [1,2,3]:
        m = floor_shape[fid]
        plt.scatter([], [], marker=m, s=160, c=mpl_colors["GT"], label=f"Floor {fid} (solid)")
        plt.scatter([], [], marker=m, s=160, facecolors='none', edgecolors=mpl_colors["GT"], linewidths=2.0,
                    label=f"Floor {fid} Traj (hollow)")
    for v in ["GT","MOD1","MOD2"]:
        plt.scatter([], [], marker="s", s=80, c=mpl_colors[v], label=f"{v} color")

    title_lines = [f"Embedding Space ({args.method.upper()})",
                   "Shapes: Floor1=square, Floor2=circle, Floor3=star",
                   "Colors: GT=green, MOD1=pink, MOD2=blue",
                   "Solid = floor embeddings, Hollow = trajectory embeddings (size ∝ K)"]
    plt.title("\n".join(title_lines))
    plt.legend(loc="best", frameon=True, fontsize=9, ncol=2)
    plt.tight_layout()
    png_path = os.path.join(args.outdir, "scatter_multi_matplotlib_contra3_sep17.png")
    plt.savefig(png_path); plt.close()
    print(f"[saved] {png_path}")

    # ---------- Plotly (interactive) ----------
    if HAS_PLOTLY:
        fig = go.Figure()
        plotly_colors = mpl_colors
        sym_map = {1:"square", 2:"circle", 3:"star"}

        # floors (solid)
        for i, meta in enumerate(floors_meta):
            xy = Y2[idx_f[i]]
            fig.add_trace(go.Scatter(
                x=[xy[0]], y=[xy[1]], mode="markers",
                marker=dict(symbol=sym_map[meta["floor_id"]], size=16,
                            color=plotly_colors[meta["variant"]]),
                name=f'F{meta["floor_id"]} {meta["variant"]} Floor',
                hovertemplate=f'Floor={meta["floor_id"]}<br>Variant={meta["variant"]}<br>Kind=Floor<extra></extra>'
            ))

        # trajectories (hollow)
        for j, meta in enumerate(trajs_meta):
            xy = Y2[idx_t[j]]
            fig.add_trace(go.Scatter(
                x=[xy[0]], y=[xy[1]], mode="markers",
                marker=dict(
                    symbol=sym_map[meta["floor_id"]],
                    size=float(size_for_K(meta["K"])**0.5 * 2.6),
                    color="rgba(0,0,0,0)",
                    line=dict(color=plotly_colors[meta["variant"]], width=2.6)
                ),
                name=f'F{meta["floor_id"]} {meta["variant"]} Traj',
                hovertemplate=f'Floor={meta["floor_id"]}<br>Variant={meta["variant"]}<br>K={meta["K"]}<extra></extra>'
            ))

        fig.update_layout(
            title="Embedding Space (interactive) — drag/zoom",
            width=980, height=760, legend=dict(itemsizing="trace"),
        )
        html_path = os.path.join(args.outdir, "scatter_multi_plotly.html")
        fig.write_html(html_path, include_plotlyjs="cdn")
        print(f"[saved] {html_path}")
    else:
        print("[info] plotly not installed; skipped HTML export")

    print("[done]")


if __name__ == "__main__":
    main()