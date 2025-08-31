import argparse
import os
from typing import Dict, Any

import torch
import matplotlib.pyplot as plt

from data_generator import create_data_loaders
from model import build_model, compute_pde_residual


@torch.no_grad()
def evaluate_and_plot(model, loader, device, dx: float, save_path: str, num_samples: int = 5) -> Dict[str, float]:
    model.eval()
    mse_total = 0.0
    pde_total = 0.0
    num_batches = 0

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 3 * num_samples))
    sample_count = 0

    for x, u_true in loader:
        x = x.to(device)
        u_true = u_true.to(device)
        u_hat = model(x.unsqueeze(1)).squeeze(1)

        mse = torch.mean((u_hat - u_true) ** 2).item()
        residual = compute_pde_residual(u_hat.unsqueeze(1), x.unsqueeze(1), dx)
        pde = torch.mean(residual ** 2).item()

        mse_total += mse
        pde_total += pde
        num_batches += 1

        # plotting few samples
        for i in range(min(x.shape[0], num_samples - sample_count)):
            r = sample_count + i
            axes[r, 0].plot(x[i].cpu().numpy(), "b-", lw=2)
            axes[r, 0].set_title("source x")
            axes[r, 1].plot(u_true[i].cpu().numpy(), "k-", lw=2)
            axes[r, 1].set_title("true u")
            axes[r, 2].plot(u_hat[i].cpu().numpy(), "r-", lw=2)
            axes[r, 2].set_title("pred u")
        sample_count += min(x.shape[0], num_samples - sample_count)
        if sample_count >= num_samples:
            break

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    return {"mse": mse_total / max(1, num_batches), "pde": pde_total / max(1, num_batches)}


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model on test set")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best_model.pt")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test_size", type=int, default=1000)
    parser.add_argument("--n_points", type=int, default=1000)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_dir", type=str, default="outputs")

    parser.add_argument("--source_types", type=str, default="sine,cosine", help="comma-separated: sine,cosine,sine_superposition")

    args = parser.parse_args()

    device = torch.device(args.device)
    dx = 1.0 / (args.n_points - 1)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt.get("config", {})
    model_name = cfg.get("model", "greenconv")
    model_cfg: Dict[str, Any] = {
        "kernel_size": cfg.get("kernel_size", 257),
        "width": cfg.get("width", 64),
        "blocks": cfg.get("blocks", 8),
        "enforce_bc": cfg.get("enforce_bc", True),
    }
    model = build_model("dilated_rescnn" if model_name == "dilated" else model_name, model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Fresh test set
    source_types = [s.strip() for s in args.source_types.split(',') if s.strip()]

    _, _, test_loader = create_data_loaders(
        train_size=1,  # ignored
        val_size=1,    # ignored
        test_size=args.test_size,
        batch_size=args.batch_size,
        n_points=args.n_points,
        num_workers=args.num_workers,
        source_types=source_types,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    plot_path = os.path.join(args.save_dir, "eval_samples.png")
    metrics = evaluate_and_plot(model, test_loader, device, dx, plot_path, num_samples=6)
    print(f"Test MSE: {metrics['mse']:.4e} | Test PDE residual: {metrics['pde']:.4e}")
    print(f"Saved sample predictions plot to {plot_path}")


if __name__ == "__main__":
    main()


