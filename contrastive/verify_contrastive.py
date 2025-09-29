import torch
import torch.nn.functional as F
import os
from torch.utils.data import DataLoader
from torchvision import transforms
from models.encoders import ResNetEncoder
from data.dataset import FloorplanTrajectoryDataset
from tqdm import tqdm

def verify_similarity(model_f, model_t, dataset, batch_size=16, device='cuda'):
    model_f.eval()
    model_t.eval()
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    floorplan_embeddings = []
    trajectory_embeddings = []

    with torch.no_grad():
        for floorplans, trajectories in tqdm(dataloader, desc="Encoding for verification"):
            floorplans = floorplans.to(device)
            trajectories = trajectories.to(device)

            f_emb = model_f(floorplans)
            t_emb = model_t(trajectories)
            floorplan_embeddings.append(f_emb)
            trajectory_embeddings.append(t_emb)

    f_all = torch.cat(floorplan_embeddings, dim=0)
    t_all = torch.cat(trajectory_embeddings, dim=0)

    # Normalize
    f_all = F.normalize(f_all, dim=1)
    t_all = F.normalize(t_all, dim=1)
    breakpoint()
    # Compute similarity
    sim_matrix = f_all @ t_all.T  # shape (N, N)
    print(f"Similarity matrix: {sim_matrix}")
    sim_diag = sim_matrix.diag()

    print("\nDiagonal similarities (f_i • t_i):")
    for i, val in enumerate(sim_diag):
        print(f"[{i}] {val.item():.4f}")

    print(f"\nMean diagonal: {sim_diag.mean().item():.4f}")
    print(f"Mean off-diagonal: {(sim_matrix.sum() - sim_diag.sum()) / (sim_matrix.numel() - len(sim_diag)):.4f}")


if __name__ == "__main__":
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embed_dim = 128
    f_in_channels = 1
    t_in_channels = 1
    ckpt_path = "logs/contrastive_basic_batchsize_850_embed_128_20250815_042345/checkpoints/best.pth" #"checkpoints/contrastive_20250802_142509/step_31900.pt"  
    batch_size = 1

    model_f = ResNetEncoder(in_channels=f_in_channels, embed_dim=embed_dim).to(device)
    model_t = ResNetEncoder(in_channels=t_in_channels, embed_dim=embed_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model_f.load_state_dict(ckpt["model_f_state_dict"])
    model_t.load_state_dict(ckpt["model_t_state_dict"])

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor()
    ])
    train_dataset = FloorplanTrajectoryDataset(
        floorplan_dir="datasets/check/floorplan",
        trajectory_dir="datasets/check/trajectory",
        transform=transform
    )

    verify_similarity(model_f, model_t, train_dataset, batch_size=batch_size, device=device)
