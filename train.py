import argparse
import os
import json
import time
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_generator import create_data_loaders
from model import build_model, compute_pde_residual


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, dx: float, lambda_pde: float) -> Dict[str, float]:
    model.train()
    mse_loss = nn.MSELoss()
    running = {"mse": 0.0, "pde": 0.0, "total": 0.0}
    num_batches = 0

    for x, u_true in loader:
        x = x.to(device)
        u_true = u_true.to(device)

        optimizer.zero_grad(set_to_none=True)
        x_in = x.unsqueeze(1)  # (B,1,N)
        u_hat = model(x_in)
        u_hat_flat = u_hat.squeeze(1)

        loss_mse = mse_loss(u_hat_flat, u_true)
        residual = compute_pde_residual(u_hat, x_in, dx)
        loss_pde = (residual ** 2).mean()
        loss = loss_mse + lambda_pde * loss_pde

        loss.backward()
        optimizer.step()

        running["mse"] += loss_mse.item()
        running["pde"] += loss_pde.item()
        running["total"] += loss.item()
        num_batches += 1

    for k in running:
        running[k] /= max(1, num_batches)
    return running


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, dx: float, lambda_pde: float) -> Dict[str, float]:
    model.eval()
    mse_loss = nn.MSELoss()
    running = {"mse": 0.0, "pde": 0.0, "total": 0.0}
    num_batches = 0

    for x, u_true in loader:
        x = x.to(device)
        u_true = u_true.to(device)
        u_hat = model(x.unsqueeze(1)).squeeze(1)

        loss_mse = mse_loss(u_hat, u_true)
        residual = compute_pde_residual(u_hat.unsqueeze(1), x.unsqueeze(1), dx)
        loss_pde = (residual ** 2).mean()
        loss = loss_mse + lambda_pde * loss_pde

        running["mse"] += loss_mse.item()
        running["pde"] += loss_pde.item()
        running["total"] += loss.item()
        num_batches += 1

    for k in running:
        running[k] /= max(1, num_batches)
    return running


def main():
    parser = argparse.ArgumentParser(description="Train CNN model for 1D Poisson solver")
    # Data
    parser.add_argument("--train_size", type=int, default=8000)
    parser.add_argument("--val_size", type=int, default=1000)
    parser.add_argument("--test_size", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_points", type=int, default=1000)
    parser.add_argument("--num_workers", type=int, default=0)
    # Model
    parser.add_argument("--model", type=str, default="greenconv", choices=["greenconv", "dilated"])
    parser.add_argument("--kernel_size", type=int, default=257, help="For greenconv or dilated conv kernel")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--enforce_bc", action="store_true", default=True)
    # Optimization
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lambda_pde", type=float, default=1e-2)
    # Data filtering
    parser.add_argument("--source_types", type=str, default="sine,cosine", help="comma-separated: sine,cosine,sine_superposition")
    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_dir", type=str, default="outputs")

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    ensure_dir(args.save_dir)
    ckpt_dir = os.path.join(args.save_dir, "checkpoints")
    ensure_dir(ckpt_dir)

    device = torch.device(args.device)
    dx = 1.0 / (args.n_points - 1)

    # Data loaders (this will synthesize data once per split)
    source_types = [s.strip() for s in args.source_types.split(',') if s.strip()]

    train_loader, val_loader, test_loader = create_data_loaders(
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        batch_size=args.batch_size,
        n_points=args.n_points,
        num_workers=args.num_workers,
        source_types=source_types,
    )

    # Build model
    model_cfg: Dict[str, Any] = {
        "kernel_size": args.kernel_size,
        "width": args.width,
        "blocks": args.blocks,
        "enforce_bc": args.enforce_bc,
    }
    name_map = {"greenconv": "greenconv", "dilated": "dilated_rescnn"}
    model = build_model(name_map[args.model], model_cfg).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("inf")
    history = []

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, dx, args.lambda_pde)
        val_metrics = evaluate(model, val_loader, device, dx, args.lambda_pde)

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(
            f"Epoch {epoch:03d} | "
            f"train: mse={train_metrics['mse']:.4e}, pde={train_metrics['pde']:.4e}, total={train_metrics['total']:.4e} | "
            f"val: mse={val_metrics['mse']:.4e}, pde={val_metrics['pde']:.4e}, total={val_metrics['total']:.4e}"
        )

        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            ckpt = {
                "model_state": model.state_dict(),
                "config": {
                    "model": args.model,
                    "kernel_size": args.kernel_size,
                    "width": args.width,
                    "blocks": args.blocks,
                    "enforce_bc": args.enforce_bc,
                    "n_points": args.n_points,
                    "lambda_pde": args.lambda_pde,
                },
            }
            torch.save(ckpt, os.path.join(ckpt_dir, "best_model.pt"))

    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed:.1f}s. Best val total loss: {best_val:.4e}")

    # Save history
    with open(os.path.join(args.save_dir, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Final test evaluation
    test_metrics = evaluate(model, test_loader, device, dx, args.lambda_pde)
    print(
        f"Test: mse={test_metrics['mse']:.4e}, pde={test_metrics['pde']:.4e}, total={test_metrics['total']:.4e}"
    )


if __name__ == "__main__":
    main()


