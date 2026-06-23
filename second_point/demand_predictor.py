from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUResidualWithAux(nn.Module):
    def __init__(self, num_experts: int, hidden: int, aux_dim: int):
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden = int(hidden)
        self.aux_dim = int(aux_dim)
        self.gru = nn.GRU(input_size=num_experts, hidden_size=hidden, batch_first=True)
        self.aux_mlp = nn.Sequential(
            nn.Linear(aux_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden * 2, num_experts)

    def forward(self, x: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(x)
        h_seq = y[:, -1, :]
        h_aux = self.aux_mlp(aux)
        return self.head(torch.cat([h_seq, h_aux], dim=-1))


class SlidingWindowGRUResidualPredictor:
    def __init__(self, num_experts: int, window: int, hidden: int, use_gru: bool, lr: float,
                 residual_weight: float, train_every: int, min_obs: int, device: torch.device,
                 aux_dim: int = 8):
        self.num_experts = int(num_experts)
        self.window = int(window)
        self.use_gru = bool(use_gru)
        self.train_every = int(train_every)
        self.min_obs = int(min_obs)
        self.device = device
        self.residual_weight = float(residual_weight)
        self.aux_dim = int(aux_dim)
        self.history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=self.window))
        self.last_aux: Dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros(self.aux_dim))
        self.tenant_static: Dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros(self.aux_dim))
        self.samples_x: List[torch.Tensor] = []
        self.samples_y: List[torch.Tensor] = []
        self.samples_aux: List[torch.Tensor] = []
        self.steps = 0
        self.model = GRUResidualWithAux(num_experts, hidden, aux_dim).to(device) if self.use_gru else None
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr) if self.use_gru else None

    def set_tenant_static_feature(self, tenant_id: str, vec: torch.Tensor):
        if vec.numel() != self.aux_dim:
            raise ValueError(f"aux_dim mismatch: expected {self.aux_dim}, got {vec.numel()}")
        self.tenant_static[tenant_id] = vec.detach().cpu().float()

    def _compose_aux(self, tenant_id: str, dynamic_aux: Optional[torch.Tensor]) -> torch.Tensor:
        base = self.tenant_static[tenant_id]
        dyn = dynamic_aux.detach().cpu().float() if dynamic_aux is not None else self.last_aux[tenant_id]
        if dyn.numel() < self.aux_dim:
            pad = torch.zeros(self.aux_dim - dyn.numel())
            dyn = torch.cat([dyn, pad], dim=0)
        elif dyn.numel() > self.aux_dim:
            dyn = dyn[:self.aux_dim]
        self.last_aux[tenant_id] = dyn
        return 0.55 * base + 0.45 * dyn

    def update_history(self, tenant_id: str, expert_counts: torch.Tensor, dynamic_aux: Optional[torch.Tensor] = None):
        counts = expert_counts.detach().cpu().float()
        if counts.numel() != self.num_experts:
            raise ValueError("expert_counts shape mismatch")
        if counts.sum() > 0:
            counts = counts / counts.sum()
        aux = self._compose_aux(tenant_id, dynamic_aux)
        self.history[tenant_id].append(counts)

        if len(self.history[tenant_id]) >= 2:
            seq = torch.stack(list(self.history[tenant_id])[:-1], dim=0)
            tgt = self.history[tenant_id][-1]
            self.samples_x.append(seq)
            self.samples_y.append(tgt)
            self.samples_aux.append(aux)

        self.steps += 1
        if self.use_gru and self.steps % self.train_every == 0:
            self.train_step()

    def base_distribution(self, tenant_id: str) -> torch.Tensor:
        hist = list(self.history[tenant_id])
        if not hist:
            return torch.full((self.num_experts,), 1.0 / self.num_experts)
        arr = torch.stack(hist, dim=0)
        weights = torch.linspace(0.6, 1.0, steps=arr.shape[0])
        weights = weights / weights.sum()
        base = (arr * weights[:, None]).sum(dim=0)
        if float(base.sum()) <= 0:
            base = torch.full((self.num_experts,), 1.0 / self.num_experts)
        else:
            base = base / base.sum()
        return base

    def predict(self, tenant_id: str, dynamic_aux: Optional[torch.Tensor] = None) -> torch.Tensor:
        base = self.base_distribution(tenant_id)
        if (not self.use_gru) or len(self.history[tenant_id]) < self.window:
            return base
        seq = torch.stack(list(self.history[tenant_id]), dim=0).unsqueeze(0).to(self.device)
        aux = self._compose_aux(tenant_id, dynamic_aux).unsqueeze(0).to(self.device)
        with torch.no_grad():
            residual = self.model(seq, aux).squeeze(0).cpu()
        pred = base + self.residual_weight * residual
        pred = torch.softmax(pred, dim=-1)
        return pred

    def train_step(self):
        if len(self.samples_x) < self.min_obs or not self.use_gru:
            return
        batch = min(16, len(self.samples_x))
        idx = np.random.choice(len(self.samples_x), size=batch, replace=False)
        max_len = max(self.samples_x[i].shape[0] for i in idx)
        xs, ys, auxs = [], [], []
        for i in idx:
            s = self.samples_x[i]
            if s.shape[0] < max_len:
                pad = torch.zeros(max_len - s.shape[0], self.num_experts)
                s = torch.cat([pad, s], dim=0)
            xs.append(s)
            ys.append(self.samples_y[i])
            auxs.append(self.samples_aux[i])
        xb = torch.stack(xs, dim=0).to(self.device)
        yb = torch.stack(ys, dim=0).to(self.device)
        ab = torch.stack(auxs, dim=0).to(self.device)
        pred = self.model(xb, ab)
        loss = F.mse_loss(torch.softmax(pred, dim=-1), yb)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
