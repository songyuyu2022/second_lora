import torch
import torch.nn as nn
from model_interface import MoEPartitionInterface
from makeMoE import SparseMoELanguageModel, MakeMoEConfig, Expert
import torch.nn.functional as F


class MakeMoEAdapter(MoEPartitionInterface):
    """
    适配器：将 makeMoE 的 Layer N 拆解为 Serverless 流水线。
    当前版本额外导出 token-level sparse dispatch 所需的 packed expert inputs。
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

    def _build_sparse_expert_inputs(self, h_to_expert, topk_indices, weights):
        # h_to_expert: (B,T,C)
        B, T, C = h_to_expert.shape
        x_flat = h_to_expert.reshape(B * T, C)
        idx_flat = topk_indices.reshape(B * T, topk_indices.shape[-1])
        w_flat = weights.reshape(B * T, weights.shape[-1])
        expert_inputs = {}
        unique_experts = torch.unique(idx_flat).detach().cpu().tolist()
        for eid in unique_experts:
            pos_all = []
            weight_all = []
            for k in range(idx_flat.shape[-1]):
                mask = (idx_flat[:, k] == int(eid))
                if mask.any():
                    pos = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                    pos_all.append(pos)
                    weight_all.append(w_flat[pos, k])
            if pos_all:
                positions = torch.cat(pos_all, dim=0)
                token_weights = torch.cat(weight_all, dim=0)
                tokens = x_flat[positions]
                expert_inputs[str(int(eid))] = {
                    "tokens": tokens,
                    "positions": positions,
                    "weights": token_weights,
                }
        return expert_inputs

    def forward(self, x):
        B, T = x.shape
        x = self.tok_emb(x) + self.pos_emb(torch.arange(T, device=x.device))
        for block in self.pre_blocks:
            x = block(x)

        x_attn = x + self.sa(self.ln1(x))
        h_to_expert = self.ln2(x_attn)

        logits, topk_vals, topk_indices = self.router(h_to_expert)
        weights = F.softmax(topk_vals, dim=-1)
        expert_inputs = self._build_sparse_expert_inputs(h_to_expert, topk_indices, weights)

        return {
            "expert_inputs": expert_inputs,
            "context": {
                "residual": x_attn,
                "topk_idx": topk_indices,
                "topk_weights": weights,
                "hidden_shape": h_to_expert.shape,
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

    def forward(self, expert_results_list, context, targets=None):
        res_tensor = context["residual"]
        topk_idx = context["topk_idx"]
        weights = context["topk_weights"]
        combined_ffn = torch.zeros_like(res_tensor)
        for i in range(topk_idx.shape[-1]):
            for eid, e_out in enumerate(expert_results_list):
                mask = (topk_idx[:, :, i] == eid).unsqueeze(-1)
                combined_ffn += e_out * weights[:, :, i].unsqueeze(-1) * mask
        x = res_tensor + combined_ffn
        for block in self.post_blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss
