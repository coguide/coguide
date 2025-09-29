# Contrastive Diffusion Guidance for Spatial Inverse Problems (In submission at ICLR 2026)

## Abstract
We consider the inverse problem of reconstructing the spatial layout of a place, a home floorplan for example, from a user’s movements inside that layout. 
Direct inversion is ill-posed since many floorplans can explain the same movement trajectories. 
We adopt a diffusion-based posterior sampler to generate layouts consistent with the measurements.
While active research is in progress on generative inverse solvers, we find that the forward operator in our problem poses new challenges.
The path planning process inside a floorplan is a non-invertible, non-differentiable function, and causes instability while optimizing using the likelihood score. 
We break-away from existing approaches and reformulate the likelihood score in a smoother embedding space.
The embedding space is trained with a contrastive loss which brings compatible floorplans and trajectories close to each other, while pushing mismatched pairs far apart. 
We show that a surrogate form of the likelihood score in this embedding space is a valid approximation of the true likelihood score, making it possible to steer the denoising process towards the posterior.
Across extensive experiments, our model CoGuide produces more consistent floorplans from trajectories, and is more robust than differentiable-planner baselines and guided-diffusion methods.

## Prerequisites
- python 3.8

- pytorch 1.11.0

- CUDA 11.3.1

- nvidia-docker (if you use GPU in docker container)

It is okay to use lower version of CUDA with proper pytorch version.

Ex) CUDA 10.2 with pytorch 1.7.0

<br />

## Getting started 

### 1) Clone the repository (via SSH)

```
git clone git@github.com:coguide/coguide.git

cd coguide
```

<br />

### 2A) Download diffusion model pretrained checkpoint
Install gdown to get files from Drive. Store the checkpoint in the diffusion_ckpt directory
```
mkdir diffusion_ckpt
cd diffusion_ckpt

pip install gdown
gdown --id 1OIZuxlA6ZnslesguVafGH-qWv8nkcNmB -O diffusion_model.pth
```
<br />

### 2A) Download contrastive model pretrained checkpoint
Get file from Drive. Store the checkpoint in the contrastive_ckpt directory
'''
cd contrastive
mkdir contrastive_ckpt

gdown --id 1lE_w2ESRbz_N4FoO7a5vw4Xv7AI88EDL -O contrastive_model.pth
'''

<br />

### 3) Set environment
Install dependencies

```
conda create -n coguide python=3.8
conda activate coguide

pip install -r requirements.txt
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
```

<br />

### Download dataset
Get the floorplan dataset from Drive
```
cd contrastive
mkdir datasets
cd datasets

gdown --id 13kLFViMdltFjM97YV9Fxa_ECz1kFih1C -O Full_HouseExpo_Data.zip
unzip houseExpo_datasets.zip
```


### (Optional) Train the contrastive model from scratch
Runs the trainer script for the supervised contrastive model. The code automatically uses the config file in contrastive/configs/contrastive.yaml.
```
python3 contrastive/train_supcon.py
```

<br />


### 4) Inference

```
python3 sample_condition_coguide_with_contra.py \
--model_config=configs/model_config_64x64.yaml \
--diffusion_config=configs/diffusion_config.yaml \
--task_config=configs/mapping_config.yaml;
```
<br />