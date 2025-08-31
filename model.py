import torch
import torch.nn as nn
from typing import Dict, Any


class GreenConv1D(nn.Module):
    """Linear 1D convolution approximating the Green's function (solution operator)."""

    def __init__(self, kernel_size: int = 257, enforce_bc: bool = True):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to use same-like padding")
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.enforce_bc = enforce_bc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, n_points)
        u = self.conv(x)
        if self.enforce_bc:
            u[:, :, 0] = 0.0
            u[:, :, -1] = 0.0
        return u


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        pad = ((kernel_size - 1) // 2) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class DilatedResCNN(nn.Module):
    """Dilated residual CNN with large receptive field for operator learning."""

    def __init__(
        self,
        width: int = 64,
        blocks: int = 8,
        kernel_size: int = 3,
        enforce_bc: bool = True,
    ):
        super().__init__()
        self.inp = nn.Conv1d(1, width, 1)
        dilations = [2 ** i for i in range(blocks)]
        self.blocks = nn.Sequential(
            *[ResBlock(width, d, kernel_size) for d in dilations]
        )
        self.out = nn.Conv1d(width, 1, 1)
        self.enforce_bc = enforce_bc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = self.blocks(h)
        u = self.out(h)
        if self.enforce_bc:
            u[:, :, 0] = 0.0
            u[:, :, -1] = 0.0
        return u


def build_model(name: str, cfg: Dict[str, Any]) -> nn.Module:
    name = name.lower()
    if name in {"greenconv", "green"}:
        return GreenConv1D(
            kernel_size=int(cfg.get("kernel_size", 257)),
            enforce_bc=bool(cfg.get("enforce_bc", True)),
        )
    if name in {"dilated", "rescnn", "dilated_rescnn"}:
        return DilatedResCNN(
            width=int(cfg.get("width", 64)),
            blocks=int(cfg.get("blocks", 8)),
            kernel_size=int(cfg.get("kernel_size", 3)),
            enforce_bc=bool(cfg.get("enforce_bc", True)),
        )
    raise ValueError(f"Unknown model name: {name}")


def compute_laplacian_1d(u: torch.Tensor, dx: float) -> torch.Tensor:
    """Discrete Laplacian with Dirichlet BC on uniform grid.

    Args:
        u: (batch, 1, n_points)
        dx: grid spacing
    Returns:
        Au: (batch, 1, n_points)
    """
    Au = torch.zeros_like(u)
    inv_dx2 = 1.0 / (dx * dx)
    Au[:, :, 1:-1] = (u[:, :, 0:-2] - 2.0 * u[:, :, 1:-1] + u[:, :, 2:]) * inv_dx2
    # Dirichlet boundaries remain zero
    return Au


def compute_pde_residual(u_hat: torch.Tensor, x: torch.Tensor, dx: float) -> torch.Tensor:
    """Residual r = A u_hat - x, shapes compatible with (batch, 1, n_points)."""
    if x.dim() == 2:
        x = x.unsqueeze(1)
    Au = compute_laplacian_1d(u_hat, dx)
    return Au - x


