import argparse
from statistics import mean, pstdev

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score
from torch.utils.data import DataLoader, Subset

from data import Handwritten
from loss_function import distillation_losses, evidential_supervision
from model import EviTMVL


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate EviT-MVL on Handwritten.")
    parser.add_argument("--dataset", choices=["HandWritten"], default="HandWritten")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--test_time", "--runs", dest="runs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--annealing_step", type=int, default=50)
    parser.add_argument("--ekd_warmup", type=int, default=50)
    parser.add_argument("--first_order_kd_weight", type=float, default=1.0)
    parser.add_argument("--second_order_kd_weight", type=float, default=1.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.runs, args.annealing_step) < 1:
        parser.error("batch size, epochs, runs, and annealing step must be positive")
    if args.ekd_warmup < 0 or min(args.first_order_kd_weight, args.second_order_kd_weight) < 0:
        parser.error("distillation warm-up and weights must be non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    return args


def run_experiment(args, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    dataset = Handwritten()
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))
    split = int(0.8 * len(dataset))
    train_indices, test_indices = indices[:split], indices[split:]
    dataset.perturb_test_views(test_indices, rng)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    test_loader = DataLoader(Subset(dataset, test_indices), batch_size=args.batch_size)

    model = EviTMVL(dataset.view_dims, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    model.train()
    for epoch in range(1, args.epochs + 1):
        kl_weight = min(epoch / args.annealing_step, 1.0)
        warmup = min(epoch / args.ekd_warmup, 1.0) if args.ekd_warmup else 1.0
        for views, labels in train_loader:
            labels = labels.to(device)
            students, consistent, complementary, fused = model([view.to(device) for view in views])
            supervised = evidential_supervision(students, labels, kl_weight).sum(dim=0).mean()
            supervised = supervised + evidential_supervision(consistent, labels, kl_weight).mean()
            first_order, second_order = distillation_losses(students, consistent, complementary, fused)
            loss = supervised + warmup * (
                args.first_order_kd_weight * first_order
                + args.second_order_kd_weight * second_order
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    labels_all, predictions = [], []
    with torch.no_grad():
        for views, labels in test_loader:
            _, _, _, fused = model([view.to(device) for view in views])
            predictions.extend(fused.argmax(dim=-1).cpu().tolist())
            labels_all.extend(labels.tolist())

    return (
        accuracy_score(labels_all, predictions),
        precision_score(labels_all, predictions, average="macro", zero_division=0),
        f1_score(labels_all, predictions, average="macro", zero_division=0),
    )


def main():
    args = parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    print(f"Dataset: {args.dataset} | Device: {device} | Epochs: {args.epochs}", flush=True)

    results = []
    for run in range(args.runs):
        seed = args.seed + run
        print(f"Run {run + 1}/{args.runs} (seed {seed})", flush=True)
        acc, precision, f1 = run_experiment(args, device, seed)
        results.append((acc, precision, f1))
        print(f"  ACC {acc:.4f} | Macro precision {precision:.4f} | Macro F1 {f1:.4f}", flush=True)

    for name, scores in zip(("ACC", "Macro precision", "Macro F1"), zip(*results)):
        print(f"{name}: {mean(scores):.4f} ± {pstdev(scores):.4f}")


if __name__ == "__main__":
    main()
