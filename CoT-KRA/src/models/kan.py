"""
Kolmogorov-Arnold Network (KAN) classifier head.

Implements Eq. (47)-(51) of the paper: each edge (i, j) between layer l and l+1
carries its own learnable nonlinear map phi_{l,i,j}(x) = w_base * SiLU(x) + spline(x),
where spline(x) is a linear combination of 1D B-spline basis functions with
learnable control-point coefficients c_{l,i,j,q}.

Final KAN structure used in the paper: [128, 64, 3], grid=5, spline order k=3,
base activation = SiLU.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLinear(nn.Module):
    """A single KAN layer: in_features -> out_features, each edge = base + spline."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        base_activation: str = "silu",
        grid_range=(-1.0, 1.0),
        control_point_init=(-0.1, 0.1),
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # Extended grid so B-splines of `spline_order` are well defined at the boundaries.
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1) * h
            + grid_range[0]
        )
        grid = grid.expand(in_features, -1).contiguous()  # [in_features, grid_size + 2*order + 1]
        self.register_buffer("grid", grid)

        # Base residual weight: w_base * base_activation(x), Eq. (48)
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        # Spline control-point coefficients c_{l,i,j,q}
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )

        self.base_activation = {
            "silu": F.silu,
            "gelu": F.gelu,
            "relu": F.relu,
        }[base_activation]

        self._reset_parameters(control_point_init)

    def _reset_parameters(self, control_point_init):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        lo, hi = control_point_init
        nn.init.uniform_(self.spline_weight, lo, hi)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute B-spline basis functions B_q(x) via the Cox-de Boor recursion.
        x: [batch, in_features]
        returns: [batch, in_features, grid_size + spline_order]
        """
        grid = self.grid  # [in_features, G]
        x = x.unsqueeze(-1)  # [batch, in_features, 1]

        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            left_num = x - grid[:, : -(k + 1)]
            left_den = grid[:, k:-1] - grid[:, : -(k + 1)]
            left = left_num / (left_den + 1e-8) * bases[:, :, :-1]

            right_num = grid[:, k + 1 :] - x
            right_den = grid[:, k + 1 :] - grid[:, 1:-k]
            right = right_num / (right_den + 1e-8) * bases[:, :, 1:]

            bases = left + right
        return bases  # [batch, in_features, grid_size + spline_order]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, in_features] -> [batch, out_features]"""
        base_out = F.linear(self.base_activation(x), self.base_weight)

        bspl = self.b_splines(x)  # [batch, in, coeff]
        bspl_flat = bspl.reshape(x.size(0), -1)  # [batch, in*coeff]
        spline_weight_flat = self.spline_weight.reshape(self.out_features, -1)
        spline_out = F.linear(bspl_flat, spline_weight_flat)

        return base_out + spline_out


class KAN(nn.Module):
    """Stack of KANLinear layers, e.g. layers=[128, 64, 3] -> two edge-mapping layers (L=2)."""

    def __init__(
        self,
        layers=(128, 64, 3),
        grid_size: int = 5,
        spline_order: int = 3,
        base_activation: str = "silu",
        control_point_init=(-0.1, 0.1),
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                KANLinear(
                    layers[i],
                    layers[i + 1],
                    grid_size=grid_size,
                    spline_order=spline_order,
                    base_activation=base_activation,
                    control_point_init=control_point_init,
                )
                for i in range(len(layers) - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x  # logits, Eq. (49)
