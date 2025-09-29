import torch
import os

def save_checkpoint(model_dict, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model_dict, path)
