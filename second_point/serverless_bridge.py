from __future__ import annotations
import asyncio
import importlib
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any

import torch
import torch.nn.functional as F


def _to_tensor(v: Any, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(v, torch.Tensor):
        t = v
    else:
        t = torch.as_tensor(v)
    if device is not None:
        t = t.to(device)
    return t


class SecondPointLocalExecutor:
    """
    Controller-compatible LOCAL_EXECUTOR for second-point runtime.

    Important fixes:
    1) Disable stochastic dropout by setting pre/post/experts to eval() so recompute
       in backward keeps dispatch shapes stable.
    2) Cache sparse dispatch positions from pre_fwd and reuse them in pre_bwd,
       instead of relying on a fresh routing result that may drift.
    3) Run backward per-output with shape checks to avoid one bad grad crashing all.
    """
    def __init__(self, *, pre, post, experts, registry, device: torch.device):
        self.pre = pre
        self.post = post
        self.experts = experts
        self.registry = registry
        self.device = device
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.loss_cache: Dict[str, Dict[str, Any]] = {}

        # keep routing deterministic across fwd-recompute-bwd
        self.pre.eval()
        self.post.eval()
        self.experts.eval()

    def _combine_sparse(self, expert_results: Dict[str, torch.Tensor], context: Dict[str, Any]) -> torch.Tensor:
        residual = context['residual'].to(self.device)
        dispatch_meta = context.get('dispatch_meta', {}) or {}
        B, T, C = residual.shape
        combined_flat = torch.zeros(B * T, C, device=self.device, dtype=residual.dtype)
        for eid, out in expert_results.items():
            meta = dispatch_meta.get(str(eid))
            if meta is None:
                continue
            pos = meta['positions'].to(self.device)
            w = meta['weights'].to(self.device).unsqueeze(-1)
            combined_flat.index_add_(0, pos, out.to(self.device) * w)
        return residual + combined_flat.view(B, T, C)

    def _acc5(self, logits: torch.Tensor, y: torch.Tensor) -> float:
        top5 = torch.topk(logits.view(-1, logits.shape[-1]), k=min(5, logits.shape[-1]), dim=-1).indices
        return float((top5 == y.view(-1).unsqueeze(-1)).any(dim=-1).float().mean().item())

    def _post_forward_direct(self, x: torch.Tensor, targets: torch.Tensor):
        for block in self.post.post_blocks:
            x = block(x)
        x = self.post.ln_f(x)
        logits = self.post.lm_head(x)
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    async def run(self, func_name: str, path: str, payload: Dict[str, Any], mode: str = 'http') -> Dict[str, Any]:
        trace_id = payload.get('trace_id') or f'sp_{uuid.uuid4().hex[:8]}'

        if path.endswith('/fwd'):
            if 'pre' in func_name:
                x = _to_tensor(payload['x'], self.device).long()
                with torch.no_grad():
                    res = self.pre(x)
                sparse = res.get('expert_inputs_sparse', {}) or {}
                dispatch_meta_cpu = {}
                for eid, pack in sparse.items():
                    dispatch_meta_cpu[str(eid)] = {
                        'positions': pack['positions'].detach().cpu(),
                        'weights': pack['weights'].detach().cpu(),
                    }
                self.cache[f'{trace_id}::pre'] = {
                    'x': x.detach().cpu(),
                    'dispatch_meta': dispatch_meta_cpu,
                }
                return {
                    'ok': True,
                    'trace_id': trace_id,
                    'expert_inputs': res['expert_inputs'],
                    'expert_inputs_sparse': res.get('expert_inputs_sparse', {}),
                    'context': res['context'],
                    'hidden_states': res['hidden_states'],
                    'expert_indices': res['expert_indices'],
                    'expert_weights': res['expert_weights'],
                }

            if 'expert' in func_name:
                eid = int(func_name.split(':')[-1])
                inp = _to_tensor(payload['inp'], self.device).detach().requires_grad_(True)
                out = self.experts[eid](inp)
                self.cache[f'{trace_id}::expert::{eid}'] = {'inp': inp}
                return {'ok': True, 'trace_id': trace_id, 'eid': eid, 'out': out}

            if 'post' in func_name:
                expert_results = payload.get('expert_results', [])
                expert_eids = [str(e) for e in payload.get('expert_eids', [])]
                pre_context = payload['pre_context']
                y = _to_tensor(payload['targets'], self.device).long()

                expert_outs_leaf: Dict[str, torch.Tensor] = {}
                expert_results_map: Dict[str, torch.Tensor] = {}
                for item in expert_results:
                    if not isinstance(item, dict) or 'eid' not in item:
                        continue
                    eid = str(item['eid'])
                    out = _to_tensor(item['out'], self.device).detach().requires_grad_(True)
                    expert_outs_leaf[eid] = out
                    expert_results_map[eid] = out
                residual_leaf = _to_tensor(pre_context['residual'], self.device).detach().requires_grad_(True)
                context = dict(pre_context)
                context['residual'] = residual_leaf
                combined = self._combine_sparse(expert_results_map, context)
                logits, loss = self._post_forward_direct(combined, y)
                self.loss_cache[trace_id] = {
                    'loss': loss,
                    'expert_outs_leaf': expert_outs_leaf,
                    'residual_leaf': residual_leaf,
                    'expert_eids': expert_eids,
                }
                return {
                    'ok': True,
                    'trace_id': trace_id,
                    'logits': logits.detach(),
                    'loss': float(loss.detach().item()),
                    'acc5': self._acc5(logits.detach(), y.detach()),
                }

        if path.endswith('/bwd'):
            if 'post' in func_name:
                cache = self.loss_cache.get(trace_id)
                if cache is None:
                    return {'ok': False, 'error': 'loss_cache_missing'}
                cache['loss'].backward()
                grads_out_by_eid = {eid: t.grad for eid, t in cache['expert_outs_leaf'].items() if t.grad is not None}
                grad_residual = cache['residual_leaf'].grad if cache['residual_leaf'].grad is not None else None
                return {'ok': True, 'grads_out_by_eid': grads_out_by_eid, 'grad_residual': grad_residual}

            if 'expert' in func_name:
                eid = int(func_name.split(':')[-1])
                saved = self.cache.get(f'{trace_id}::expert::{eid}')
                if saved is None:
                    return {'ok': False, 'error': 'expert_cache_missing'}
                inp = saved['inp'].detach().requires_grad_(True)
                out = self.experts[eid](inp)
                grad_out = _to_tensor(payload['grad_out'], self.device)
                if tuple(grad_out.shape) != tuple(out.shape):
                    return {'ok': False, 'error': f'expert_grad_shape_mismatch out={tuple(out.shape)} grad={tuple(grad_out.shape)}', 'eid': eid}
                out.backward(grad_out)
                return {'ok': True, 'eid': eid, 'grad_inp': inp.grad}

            if 'pre' in func_name:
                saved = self.cache.get(f'{trace_id}::pre')
                if saved is None:
                    return {'ok': False, 'error': 'pre_cache_missing'}
                x = _to_tensor(saved['x'], self.device).long()
                dispatch_meta = saved.get('dispatch_meta', {}) or {}
                # pre-stage weights are frozen in second point, so outputs from self.pre(x)
                # do not necessarily require grad. For controller-chain realism, we materialize
                # leaf tensors here so residual / sparse token branches can safely consume grads
                # without crashing, while keeping parameter updates disabled.
                with torch.enable_grad():
                    res = self.pre(x)
                hidden = res['hidden_states'].detach().requires_grad_(True)
                residual = res['context']['residual'].detach().requires_grad_(True)
                flat_h = hidden.reshape(-1, hidden.shape[-1])

                grad_residual = payload.get('grad_residual')
                grad_inp_by_eid = payload.get('grad_inp_by_eid', {}) or {}
                used = 0

                # backprop residual branch first
                if grad_residual is not None:
                    g = _to_tensor(grad_residual, self.device)
                    if residual.requires_grad and tuple(g.shape) == tuple(residual.shape):
                        torch.autograd.backward([residual], [g], retain_graph=True)
                        used += 1

                # then sparse expert-input branches using cached original positions
                eids = list(grad_inp_by_eid.keys())
                for idx, eid in enumerate(eids):
                    meta = dispatch_meta.get(str(eid))
                    if meta is None:
                        continue
                    pos = _to_tensor(meta['positions'], self.device).long()
                    tok = flat_h.index_select(0, pos)
                    g = _to_tensor(grad_inp_by_eid[eid], self.device)
                    if (not tok.requires_grad) or tuple(tok.shape) != tuple(g.shape):
                        continue
                    retain = (idx < len(eids) - 1)
                    torch.autograd.backward([tok], [g], retain_graph=retain)
                    used += 1

                return {'ok': True, 'used_branches': used}

        if path.endswith('/step'):
            return {'ok': True}
        if path.endswith('/zero'):
            return {'ok': True}
        return {'ok': False, 'error': f'unsupported path {path}'}


@dataclass
class InvokeMeta:
    inst: dict
    obj: dict
    meta: dict
    retry_cnt: int


class ControllerChainBridge:
    def __init__(self, *, repo_root: Path, pre, post, experts, registry, device: torch.device,
                 use_trace_calib: bool = False, prewarm_instances: bool = True,
                 keepalive_ms: float = 600000.0, eviction_base_prob: float = 0.0):
        self.repo_root = Path(repo_root)
        self.device = device
        os.environ.setdefault('USE_HTTP_EXEC', '0')
        os.environ.setdefault('LOCAL_COMPUTE', '1')
        os.environ['USE_TRACE_CALIB'] = '1' if use_trace_calib else '0'
        sys.path.insert(0, str(self.repo_root))
        self.controller = importlib.import_module('controller')
        self.controller.LOCAL_EXECUTOR = SecondPointLocalExecutor(
            pre=pre, post=post, experts=experts, registry=registry, device=device
        )
        try:
            self.controller.INSTANCE_MGR.keep_alive_ms = max(
                float(getattr(self.controller.INSTANCE_MGR, 'keep_alive_ms', 0.0)),
                float(keepalive_ms)
            )
            self.controller.INSTANCE_MGR.eviction_base_prob = float(eviction_base_prob)
        except Exception:
            pass
        if prewarm_instances:
            self._prewarm_controller()

    def _prewarm_controller(self):
        import time
        now_ms = time.perf_counter() * 1000.0
        try:
            self.controller.INSTANCE_MGR.last_used_ts_ms['local_v_inst'] = now_ms
        except Exception:
            pass
        try:
            for func_name, inst_ids in getattr(self.controller, 'FUNC_MAP', {}).items():
                for iid in inst_ids:
                    try:
                        self.controller.AUTOSCALER.instance_states[iid] = 'ACTIVE'
                        self.controller.AUTOSCALER.last_used_time[iid] = time.time()
                        self.controller.INSTANCE_MGR.last_used_ts_ms[iid] = now_ms
                    except Exception:
                        pass
        except Exception:
            pass

    async def _invoke(self, func_name: str, *, mode: str, base_compute_ms: float, path: str,
                      payload: Dict[str, Any], global_step: int) -> InvokeMeta:
        inst, obj, meta, retry = await self.controller._invoke_fn(
            func_name, mode=mode, base_compute_ms=base_compute_ms,
            http_path=path, payload=payload, global_step=global_step
        )
        return InvokeMeta(inst=inst, obj=obj, meta=meta, retry_cnt=retry)

    def pre_fwd(self, x: torch.Tensor, step: int, trace_id: str) -> InvokeMeta:
        return asyncio.run(self._invoke('moe.pre_fwd', mode='http', base_compute_ms=10.0,
                                        path=self.controller.PATH_FWD,
                                        payload={'trace_id': trace_id, 'x': x.detach()}, global_step=step))

    async def _expert_fwd_many_async(self, inputs_by_eid: Dict[int, torch.Tensor], modes: Dict[int, str], step: int, trace_id: str):
        tasks = []
        for eid, inp in inputs_by_eid.items():
            tasks.append(self._invoke(f'moe.expert_fwd:{eid}', mode=modes.get(eid, 'cold'), base_compute_ms=20.0,
                                      path=self.controller.PATH_FWD,
                                      payload={'trace_id': trace_id, 'inp': inp.detach()}, global_step=step))
        return await asyncio.gather(*tasks)

    def expert_fwd_many(self, inputs_by_eid: Dict[int, torch.Tensor], modes: Dict[int, str], step: int, trace_id: str):
        return asyncio.run(self._expert_fwd_many_async(inputs_by_eid, modes, step, trace_id))

    def post_fwd(self, expert_results: List[dict], pre_context: Dict[str, Any], targets: torch.Tensor,
                 expert_eids: List[int], step: int, trace_id: str) -> InvokeMeta:
        return asyncio.run(self._invoke('moe.post_fwd', mode='http', base_compute_ms=10.0,
                                        path=self.controller.PATH_FWD,
                                        payload={'trace_id': trace_id, 'expert_results': expert_results,
                                                 'pre_context': pre_context, 'targets': targets.detach(),
                                                 'expert_eids': expert_eids}, global_step=step))

    def post_bwd(self, step: int, trace_id: str) -> InvokeMeta:
        return asyncio.run(self._invoke('moe.post_bwd', mode='shared', base_compute_ms=12.0,
                                        path=self.controller.PATH_BWD,
                                        payload={'trace_id': trace_id}, global_step=step))

    async def _expert_bwd_many_async(self, grad_out_by_eid: Dict[int, torch.Tensor], modes: Dict[int, str], step: int, trace_id: str):
        tasks = []
        for eid, grad in grad_out_by_eid.items():
            tasks.append(self._invoke(f'moe.expert_bwd:{eid}', mode=modes.get(eid, 'cold'), base_compute_ms=25.0,
                                      path=self.controller.PATH_BWD,
                                      payload={'trace_id': trace_id, 'grad_out': grad.detach()}, global_step=step))
        return await asyncio.gather(*tasks)

    def expert_bwd_many(self, grad_out_by_eid: Dict[int, torch.Tensor], modes: Dict[int, str], step: int, trace_id: str):
        return asyncio.run(self._expert_bwd_many_async(grad_out_by_eid, modes, step, trace_id))

    def pre_bwd(self, grad_residual: torch.Tensor | None, grad_inp_by_eid: Dict[int, torch.Tensor], step: int, trace_id: str) -> InvokeMeta:
        payload = {'trace_id': trace_id,
                   'grad_residual': None if grad_residual is None else grad_residual.detach(),
                   'grad_inp_by_eid': {str(k): v.detach() for k, v in grad_inp_by_eid.items()}}
        return asyncio.run(self._invoke('moe.pre_bwd', mode='shared', base_compute_ms=12.0,
                                        path=self.controller.PATH_BWD, payload=payload, global_step=step))

    async def _expert_step_many_async(self, eids: List[int], modes: Dict[int, str], step: int):
        tasks = []
        for eid in eids:
            tasks.append(self._invoke(f'moe.expert_step:{eid}', mode=modes.get(eid, 'cold'), base_compute_ms=6.0,
                                      path=self.controller.PATH_STEP, payload={}, global_step=step))
        return await asyncio.gather(*tasks)

    def expert_step_many(self, eids: List[int], modes: Dict[int, str], step: int):
        return asyncio.run(self._expert_step_many_async(eids, modes, step))
