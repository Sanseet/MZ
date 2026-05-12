# Model Z — Implementation

"Low Latency Enhanced Object Detection for 5G Enabled Edge Computing"

- **Context Attention Block (CAB)** — 3-branch parallel attention (global + local + residual)
- **Selective Kernel Spatial Attention** — multi-scale spatial modelling

## Repository structure

`modules.py` --> CAB + SK PyTorch implementations (the research contribution)
`yolobaseline_modelz.yaml` --> Modified backbone architecture spec
`prepare_coco_subset.py` --> Download a small COCO subset via fiftyone
`train.py` --> Train baseline or Model Z
`evaluate.py` --> Produce metrics for thesis tables

## Hardware used
- NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
- 16 GB system RAM
- Windows 11

## Prerequisites
- Python 3.10 or 3.11
- NVIDIA driver supporting CUDA 12.1 or newer

## Key formulas
Total detection loss (thesis Equation 3.2): L_det = L_box + L_class + L_dfl

End-to-end 5G MEC latency (thesis Equation 3.8): T_total = T_tx + T_infer

## Setup and run
### Step 1 — Create virtual environment
python -m venv venv
.\venv\Scripts\activate

### Step 2 — Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

### Step 3 — Verify GPU is visible
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

### Step 4 — Install remaining dependencies
pip install ultralytics fiftyone pyyaml pycocotools

### Step 5 — Verify custom modules
python modules.py

### Step 6 — Download COCO subset
python prepare_coco_subset.py --n-train 3000 --n-val 500 --classes person car bicycle dog cat bottle chair

### Step 7 — Train baseline
python train.py --data .\coco_subset\data.yaml --baseline --epochs 30 --batch 8 --imgsz 416

### Step 8 — Train Model Z
python train.py --data .\coco_subset\data.yaml --epochs 30 --batch 8 --imgsz 416

### Step 9 — Evaluate baseline
python evaluate.py --weights runs\detect\yolobaseline\weights\best.pt --data .\coco_subset\data.yaml --tag baseline

### Step 10 — Evaluate Model Z
python evaluate.py --weights runs\detect\model_z\weights\best.pt --data .\coco_subset\data.yaml --tag modelz
