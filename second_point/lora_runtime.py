from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass(frozen=True)
class StateKey:
    tenant_id: str
    expert_id: int
    layer_name: str  # "up" / "down"

class LoRAStateModule(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, dropout_p: float = 0.0):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.rank)
        self.dropout = nn.Dropout(dropout_p) if dropout_p > 0 else nn.Identity()
        self.A = nn.Parameter(torch.zeros(self.rank, self.in_features))
        self.B = nn.Parameter(torch.zeros(self.out_features, self.rank))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        nn.init.zeros_(self.B)

    def forward_delta(self, x: torch.Tensor) -> torch.Tensor:
        z = F.linear(self.dropout(x), self.A)   # (..., rank)
        return F.linear(z, self.B) * self.scaling

class LoRALinearRuntime(nn.Module):
    def __init__(self, base_linear: nn.Linear):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.active_state: Optional[LoRAStateModule] = None

    def set_active_state(self, state: Optional[LoRAStateModule]):
        self.active_state = state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.active_state is not None:
            out = out + self.active_state.forward_delta(x)
        return out

def patch_expert_with_lora(expert: nn.Module) -> Dict[str, LoRALinearRuntime]:
    # Expert.net = [Linear(up), ReLU, Linear(down), Dropout]
    up = expert.net[0]
    down = expert.net[2]
    if not isinstance(up, LoRALinearRuntime):
        expert.net[0] = LoRALinearRuntime(up)
    if not isinstance(down, LoRALinearRuntime):
        expert.net[2] = LoRALinearRuntime(down)
    return {"up": expert.net[0], "down": expert.net[2]}

def clear_active_lora(experts: nn.ModuleList):
    for exp in experts:
        if hasattr(exp.net[0], "set_active_state"):
            exp.net[0].set_active_state(None)
        if hasattr(exp.net[2], "set_active_state"):
            exp.net[2].set_active_state(None)
