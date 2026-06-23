# makemoe_adapter.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from model_interface import MoEPartitionInterface
from makeMoE import SparseMoELanguageModel, MakeMoEConfig, Expert


def _build_sparse_expert_inputs(hidden_states: torch.Tensor,
                                topk_indices: torch.Tensor,
                                topk_weights: torch.Tensor):
    """
    Build token-level sparse dispatch packs.

    Returns:
      {
        "0": {"tokens": [N0, C], "positions": [N0], "weights": [N0]},
        "3": {"tokens": [N3, C], "positions": [N3], "weights": [N3]},
        ...
      }

    positions are flattened token positions in [0, B*T).
    """
    B, T, C = hidden_states.shape
    K = topk_indices.shape[-1]

    flat_h = hidden_states.reshape(B * T, C)
    flat_idx = topk_indices.reshape(B * T, K)
    flat_w = topk_weights.reshape(B * T, K)

    sparse = {}
    unique_experts = torch.unique(flat_idx).detach().cpu().tolist()
    for eid in unique_experts:
        pos_parts = []
        tok_parts = []
        w_parts = []
        for k in range(K):
            mask = (flat_idx[:, k] == int(eid))
            if mask.any():
                pos = mask.nonzero(as_tuple=False).squeeze(-1)
                tok = flat_h.index_select(0, pos)
                w = flat_w.index_select(0, pos)[:, k]
                pos_parts.append(pos)
                tok_parts.append(tok)
                w_parts.append(w)
        if not pos_parts:
            continue
        positions = torch.cat(pos_parts, dim=0)
        tokens = torch.cat(tok_parts, dim=0)
        weights = torch.cat(w_parts, dim=0)

        # sort by flattened token position for stable downstream combine/backward
        order = torch.argsort(positions)
        sparse[str(int(eid))] = {
            "tokens": tokens.index_select(0, order),
            "positions": positions.index_select(0, order),
            "weights": weights.index_select(0, order),
        }
    return sparse


class MakeMoEAdapter(MoEPartitionInterface):
    """
    适配器：将 makeMoE 的 Layer N 拆解为 Serverless 流水线。

    Notes:
    - expert_inputs:        legacy dense path for old controller/local executor
    - expert_inputs_sparse: token-level sparse dispatch for second point runtime
    """

    def __init__(self, config: MakeMoEConfig, split_layer_idx: int = 1):
        self.config = config
        self.full_model = SparseMoELanguageModel(config)

        if split_layer_idx >= config.n_layer:
            split_layer_idx = config.n_layer - 1
        self.split_layer_idx = split_layer_idx

        self.pre_stage = MakeMoEPreStage(self.full_model, split_layer_idx)
        self.post_stage = MakeMoEPostStage(self.full_model, split_layer_idx)
        self.experts = self.full_model.blocks[split_layer_idx].ffwd.experts

    def get_pre_stage(self) -> nn.Module:
        return self.pre_stage

    def get_expert_stage(self, expert_id: int) -> nn.Module:
        return self.experts[expert_id]

    def get_post_stage(self) -> nn.Module:
        return self.post_stage

    def create_expert_instance(self, expert_id: int) -> nn.Module:
        return Expert(self.config)


class MakeMoEPreStage(nn.Module):
    def __init__(self, full_model, split_idx):
        super().__init__()
        self.tok_emb = full_model.token_embedding_table
        self.pos_emb = full_model.position_embedding_table
        self.pre_blocks = full_model.blocks[:split_idx]
        target_block = full_model.blocks[split_idx]
        self.ln1 = target_block.ln1
        self.sa = target_block.sa
        self.ln2 = target_block.ln2
        self.router = target_block.ffwd.router

    def forward(self, x):
        B, T = x.shape
        x = self.tok_emb(x) + self.pos_emb(torch.arange(T, device=x.device))
        for block in self.pre_blocks:
            x = block(x)

        x_attn = x + self.sa(self.ln1(x))
        h_to_expert = self.ln2(x_attn)

        logits, topk_vals, topk_indices = self.router(h_to_expert)
        weights = F.softmax(topk_vals, dim=-1)

        # legacy dense path (kept for controller compatibility)
        expert_inputs = {}
        unique_experts = torch.unique(topk_indices).detach().cpu().tolist()
        for eid in unique_experts:
            expert_inputs[str(int(eid))] = h_to_expert

        # new sparse path (used by second point runtime)
        expert_inputs_sparse = _build_sparse_expert_inputs(h_to_expert, topk_indices, weights)
        dispatch_meta = {
            eid: {
                "positions": pack["positions"],
                "weights": pack["weights"],
            }
            for eid, pack in expert_inputs_sparse.items()
        }

        return {
            "expert_inputs": expert_inputs,
            "expert_inputs_sparse": expert_inputs_sparse,
            "context": {
                "residual": x_attn,
                "topk_idx": topk_indices,
                "topk_weights": weights,
                "dispatch_meta": dispatch_meta,
            },
            "router_logits": logits,
            "hidden_states": h_to_expert,
            "expert_indices": topk_indices,
            "expert_weights": weights,
        }


class MakeMoEPostStage(nn.Module):
    def __init__(self, full_model, split_idx):
        super().__init__()
        self.post_blocks = full_model.blocks[split_idx + 1:]
        self.ln_f = full_model.ln_f
        self.lm_head = full_model.lm_head

    def _combine_sparse(self, expert_results, context):
        residual = context["residual"]
        dispatch_meta = context.get("dispatch_meta", {}) or {}

        B, T, C = residual.shape
        combined_flat = torch.zeros(B * T, C, device=residual.device, dtype=residual.dtype)

        if isinstance(expert_results, dict):
            items = [(str(k), v) for k, v in expert_results.items()]
        else:
            eids = context.get("expert_eids", [])
            items = []
            for i, out in enumerate(expert_results):
                eid = str(eids[i]) if i < len(eids) else str(i)
                items.append((eid, out))

        for eid, out in items:
            meta = dispatch_meta.get(str(eid), None)
            if meta is None:
                continue
            pos = meta["positions"].to(residual.device)
            w = meta["weights"].to(residual.device).unsqueeze(-1)
            combined_flat.index_add_(0, pos, out * w)

        return residual + combined_flat.view(B, T, C)

    def _combine_dense_legacy(self, expert_results_list, context):
        res_tensor = context["residual"]
        topk_idx = context["topk_idx"]
        weights = context["topk_weights"]

        combined_ffn = torch.zeros_like(res_tensor)
        for i in range(topk_idx.shape[-1]):
            for eid, e_out in enumerate(expert_results_list):
                mask = (topk_idx[:, :, i] == eid).unsqueeze(-1)
                combined_ffn += e_out * weights[:, :, i].unsqueeze(-1) * mask
        return res_tensor + combined_ffn

    def forward(self, expert_results_list, context, targets=None):
        dispatch_meta = context.get("dispatch_meta", None)
        if dispatch_meta:
            x = self._combine_sparse(expert_results_list, context)
        else:
            x = self._combine_dense_legacy(expert_results_list, context)

        for block in self.post_blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss
