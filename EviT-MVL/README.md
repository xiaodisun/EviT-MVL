# EviT-MVL

Companion implementation for *Refining View-Specific Evidence through Evidential Teacher Guidance for Trusted Multi-View Learning*.

EviT-MVL trains a separate evidential classifier for each view. It constructs a consistent teacher from the class-wise minimum evidence across views, a complementary teacher from confidence-weighted view-specific residual evidence, and a fused teacher from their sum. During training, first-order distillation transfers class-probability preferences from the consistent and complementary teachers, while second-order distillation aligns each student with the fused teacher's Dirichlet distribution. At inference, the class with the highest fused evidence is predicted.

## Environment

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090 (24 GB, single GPU per run) |
| Python | 3.9.24 |
| PyTorch | 2.5.1+cu121 |
| PyTorch CUDA build | 12.1 |

From the repository root, create the environment and install the dependencies:

```bash
conda create -n evit-mvl python=3.9 pip
conda activate evit-mvl
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## Train and Evaluate

Run with default settings:

```bash
python main.py
```

Or specify dataset and training hyperparameters explicitly:

```bash
python main.py --dataset HandWritten --epochs 500 --ekd_warmup 50 --first_order_kd_weight 1.0 --second_order_kd_weight 1.0 --runs 5
```

### Command-Line Arguments

- `--dataset`
- `--epochs`
- `--test_time` / `--runs`
- `--seed`
- `--batch-size`
- `--lr`
- `--annealing_step`
- `--ekd_warmup`
- `--first_order_kd_weight`
- `--second_order_kd_weight`
- `--device`
