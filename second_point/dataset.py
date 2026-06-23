from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import json
import random
import warnings
from collections import defaultdict
import torch


@dataclass
class TenantBatch:
    tenant_id: str
    x: torch.Tensor
    y: torch.Tensor
    domain: str


@dataclass
class TenantProfile:
    tenant_id: str
    domain: str
    weight: float
    behavior: str
    corpus_len: int


def _safe_json_loads(line: str) -> Optional[dict]:
    try:
        return json.loads(line)
    except Exception:
        return None


def _read_jsonl(path: Path, limit: Optional[int] = None) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = _safe_json_loads(line)
            if obj is None:
                continue
            rows.append(obj)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _read_json(path: Path, limit: Optional[int] = None) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        rows = obj
    elif isinstance(obj, dict):
        rows = [obj]
    else:
        rows = []
    return rows[:limit] if limit is not None else rows


def _read_parquet(path: Path, limit: Optional[int] = None) -> List[dict]:
    try:
        import pandas as pd  # type: ignore
        df = pd.read_parquet(path)
    except Exception as e:
        warnings.warn(
            f"无法读取 Parquet 文件 {path.name}：{e}。若要使用 medmcqa / mmlu，建议先安装 pandas+pyarrow。"
        )
        return []
    if limit is not None:
        df = df.head(limit)
    return df.to_dict(orient="records")


def _flatten_text_fields(obj: Any, bag: List[str]) -> None:
    if obj is None:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            bag.append(s)
        return
    if isinstance(obj, (int, float, bool)):
        return
    if isinstance(obj, list):
        for x in obj:
            _flatten_text_fields(x, bag)
        return
    if isinstance(obj, dict):
        preferred = ["text", "instruction", "input", "output", "response", "context", "question", "prompt", "content", "exp"]
        # preferred keys first
        for k in preferred:
            if k in obj:
                _flatten_text_fields(obj.get(k), bag)
        # then recurse remaining
        for k, v in obj.items():
            if k not in preferred:
                _flatten_text_fields(v, bag)

def _normalize_sequence(obj: Any) -> List[Any]:
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    if isinstance(obj, tuple):
        return list(obj)
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        try:
            out = tolist()
            if isinstance(out, list):
                return out
            if isinstance(out, tuple):
                return list(out)
            return [out]
        except Exception:
            pass
    return [obj]

def _format_mmlu_row(row: Dict[str, Any], subject: str) -> str:
    q = str(row.get("question", "")).strip()
    choices = _normalize_sequence(row.get("choices", None))
    if not choices:
        choices = _normalize_sequence(row.get("options", None))
    answer = row.get("answer", row.get("target", ""))
    pieces = [f"[MMLU-{subject}]", q]
    if choices:
        letters = ["A", "B", "C", "D", "E", "F"]
        pieces.append("Choices:")
        for i, c in enumerate(choices):
            tag = letters[i] if i < len(letters) else str(i)
            pieces.append(f"{tag}. {c}")
    if answer != "":
        pieces.append(f"Answer: {answer}")
    return "\n".join(pieces)

def _format_medmcqa_row(row: Dict[str, Any]) -> str:
    q = str(row.get("question", "")).strip()
    opa = row.get("opa", "")
    opb = row.get("opb", "")
    opc = row.get("opc", "")
    opd = row.get("opd", "")
    exp = row.get("exp", "")
    ans = row.get("cop", "")
    subject = row.get("subject_name", "")
    topic = row.get("topic_name", "")
    parts = ["[MEDMCQA]"]
    if subject:
        parts.append(f"Subject: {subject}")
    if topic:
        parts.append(f"Topic: {topic}")
    parts.append(q)
    if any([opa, opb, opc, opd]):
        parts.extend([
            f"A. {opa}",
            f"B. {opb}",
            f"C. {opc}",
            f"D. {opd}",
        ])
    if ans != "":
        parts.append(f"Answer: {ans}")
    if exp:
        parts.append(f"Explanation: {exp}")
    return "\n".join(str(x) for x in parts if str(x).strip())


def _format_dolly_row(row: Dict[str, Any]) -> str:
    ins = str(row.get("instruction", "")).strip()
    ctx = str(row.get("context", "")).strip()
    rsp = str(row.get("response", "")).strip()
    cat = str(row.get("category", "")).strip()
    parts = ["[DOLLY]"]
    if cat:
        parts.append(f"Category: {cat}")
    if ins:
        parts.append(f"Instruction: {ins}")
    if ctx:
        parts.append(f"Context: {ctx}")
    if rsp:
        parts.append(f"Response: {rsp}")
    return "\n".join(parts)


def _format_codealpaca_row(row: Dict[str, Any]) -> str:
    ins = str(row.get("instruction", "")).strip()
    inp = str(row.get("input", "")).strip()
    out = str(row.get("output", "")).strip()
    parts = ["[CODE-ALPACA]"]
    if ins:
        parts.append(f"Instruction: {ins}")
    if inp:
        parts.append(f"Input: {inp}")
    if out:
        parts.append(f"Output: {out}")
    return "\n".join(parts)


def _format_oasst_row(row: Dict[str, Any]) -> str:
    bag: List[str] = []
    _flatten_text_fields(row, bag)
    if not bag:
        return ""
    seen = []
    for x in bag:
        if x not in seen:
            seen.append(x)
    return "[OASST]\n" + "\n".join(seen[:16])


class MultiTenantDomainData:
    """
    使用本地下载的数据集构造多租户数据流：
    - databricks-dolly-15k.jsonl -> 通用指令租户
    - code_alpaca_20k.json      -> 代码租户
    - 2023-04-12_oasst_ready.trees.jsonl -> 对话租户
    - medmcqa/*.parquet         -> 医疗租户
    - mmlu/<subject>/*.parquet  -> 学科租户

    为了兼容当前 makeMoE 的字符级 LM，最终会把各租户样本拼接成 tenant-specific 文本流，
    然后从各自文本流中抽取 batch。
    """

    def __init__(
        self,
        dataset_root: str,
        batch_size: int,
        seq_len: int,
        num_tenants: int,
        seed: int = 42,
        max_records_per_domain: int = 3000,
        traffic_pattern: str = "bursty",
        mmlu_subjects: Optional[List[str]] = None,
    ):
        self.dataset_root = Path(dataset_root)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.num_tenants = int(num_tenants)
        self.seed = int(seed)
        self.max_records_per_domain = int(max_records_per_domain)
        self.traffic_pattern = str(traffic_pattern)
        self._rng = random.Random(seed)
        self.mmlu_subjects = mmlu_subjects or [
            "astronomy",
            "business_ethics",
            "clinical_knowledge",
            "college_computer_science",
        ]

        self.domain_texts: Dict[str, str] = self._load_all_domains()
        if not self.domain_texts:
            raise RuntimeError(f"在 {self.dataset_root} 下未找到可用数据。")

        merged = "\n\n".join(self.domain_texts.values())
        chars = sorted(set(merged))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

        self.tenant_profiles = self._build_tenant_profiles()
        self.tenant_streams: Dict[str, torch.Tensor] = {}
        self.tenant_rng: Dict[str, random.Random] = {}
        for idx, p in enumerate(self.tenant_profiles):
            ids = torch.tensor([self.stoi[ch] for ch in self.domain_texts[p.domain]], dtype=torch.long)
            if len(ids) < self.seq_len + 2:
                ids = torch.tensor([self.stoi[ch] for ch in merged], dtype=torch.long)
            self.tenant_streams[p.tenant_id] = ids
            self.tenant_rng[p.tenant_id] = random.Random(seed + idx * 31)

        self._burst_remaining = 0
        self._burst_tenant: Optional[str] = None

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def describe(self) -> List[dict]:
        return [
            {
                "tenant_id": p.tenant_id,
                "domain": p.domain,
                "weight": p.weight,
                "behavior": p.behavior,
                "corpus_len": p.corpus_len,
            }
            for p in self.tenant_profiles
        ]

    def _load_all_domains(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        # Dolly
        dolly_path = self.dataset_root / "databricks-dolly-15k.jsonl"
        if dolly_path.exists():
            rows = _read_jsonl(dolly_path, self.max_records_per_domain)
            texts = [_format_dolly_row(r) for r in rows]
            out["dolly_general"] = "\n\n".join(t for t in texts if t)

        # Code Alpaca
        code_path = self.dataset_root / "code_alpaca_20k.json"
        if code_path.exists():
            rows = _read_json(code_path, self.max_records_per_domain)
            texts = [_format_codealpaca_row(r) for r in rows]
            out["code_alpaca"] = "\n\n".join(t for t in texts if t)

        # OASST
        oasst_path = self.dataset_root / "2023-04-12_oasst_ready.trees.jsonl"
        if oasst_path.exists():
            rows = _read_jsonl(oasst_path, self.max_records_per_domain)
            texts = [_format_oasst_row(r) for r in rows]
            out["oasst_dialog"] = "\n\n".join(t for t in texts if t)

        # MedMCQA
        med_root = self.dataset_root / "medmcqa"
        if med_root.exists() and med_root.is_dir():
            rows: List[dict] = []
            for split in ["train-00000-of-00001.parquet", "validation-00000-of-00001.parquet", "test-00000-of-00001.parquet"]:
                fp = med_root / split
                if fp.exists():
                    rows.extend(_read_parquet(fp, None if split.startswith('train') else min(800, self.max_records_per_domain // 4)))
                    if len(rows) >= self.max_records_per_domain:
                        break
            rows = rows[: self.max_records_per_domain]
            texts = [_format_medmcqa_row(r) for r in rows]
            if texts:
                out["medmcqa_medical"] = "\n\n".join(t for t in texts if t)

        # MMLU subjects
        mmlu_root = self.dataset_root / "mmlu"
        if mmlu_root.exists() and mmlu_root.is_dir():
            for subject in self.mmlu_subjects:
                subj_dir = mmlu_root / subject
                if not subj_dir.exists():
                    continue
                rows: List[dict] = []
                for split in ["dev-00000-of-00001.parquet", "validation-00000-of-00001.parquet", "test-00000-of-00001.parquet"]:
                    fp = subj_dir / split
                    if fp.exists():
                        rows.extend(_read_parquet(fp, self.max_records_per_domain))
                rows = rows[: self.max_records_per_domain]
                texts = [_format_mmlu_row(r, subject) for r in rows]
                if texts:
                    out[f"mmlu_{subject}"] = "\n\n".join(t for t in texts if t)

        # fallback: if nothing found but input.txt exists one level up
        if not out:
            fallback = self.dataset_root.parent / "input.txt"
            if fallback.exists():
                out["fallback_text"] = fallback.read_text(encoding="utf-8")
        return out

    def _build_tenant_profiles(self) -> List[TenantProfile]:
        domains = list(self.domain_texts.keys())
        if not domains:
            raise RuntimeError("没有可用于构造租户的领域数据")

        base_behaviors = ["hot", "warm", "cold", "bursty"]
        raw_weights = []
        # zipf-like descending weights
        for i in range(self.num_tenants):
            raw_weights.append(1.0 / (i + 1))
        s = sum(raw_weights)
        weights = [w / s for w in raw_weights]

        profiles: List[TenantProfile] = []
        for i in range(self.num_tenants):
            domain = domains[i % len(domains)]
            behavior = base_behaviors[i % len(base_behaviors)]
            if behavior == "hot":
                weight = weights[i] * 1.35
            elif behavior == "bursty":
                weight = weights[i] * 1.15
            elif behavior == "cold":
                weight = weights[i] * 0.65
            else:
                weight = weights[i]
            profiles.append(
                TenantProfile(
                    tenant_id=f"tenant_{i}",
                    domain=domain,
                    weight=weight,
                    behavior=behavior,
                    corpus_len=len(self.domain_texts[domain]),
                )
            )
        # normalize again
        total = sum(p.weight for p in profiles)
        for p in profiles:
            p.weight /= total
        return profiles

    def sample_tenant(self, step: int) -> str:
        # simulate short bursts for bursty tenants
        bursty = [p for p in self.tenant_profiles if p.behavior == "bursty"]
        if self.traffic_pattern == "bursty" and bursty:
            if self._burst_remaining > 0 and self._burst_tenant is not None:
                self._burst_remaining -= 1
                return self._burst_tenant
            if step > 1 and self._rng.random() < 0.12:
                chosen = self._rng.choice(bursty)
                self._burst_tenant = chosen.tenant_id
                self._burst_remaining = self._rng.randint(2, 5)
                return chosen.tenant_id
        ids = [p.tenant_id for p in self.tenant_profiles]
        weights = [p.weight for p in self.tenant_profiles]
        return self._rng.choices(ids, weights=weights, k=1)[0]

    def get_profile(self, tenant_id: str) -> TenantProfile:
        idx = int(tenant_id.split("_")[-1])
        return self.tenant_profiles[idx]

    def next_batch(self, tenant_id: str) -> TenantBatch:
        ids = self.tenant_streams[tenant_id]
        rng = self.tenant_rng[tenant_id]
        max_start = max(0, ids.numel() - (self.seq_len + 1))
        starts = [rng.randint(0, max_start) for _ in range(self.batch_size)]
        x = torch.stack([ids[s:s + self.seq_len] for s in starts], dim=0)
        y = torch.stack([ids[s + 1:s + 1 + self.seq_len] for s in starts], dim=0)
        prof = self.get_profile(tenant_id)
        return TenantBatch(tenant_id=tenant_id, x=x, y=y, domain=prof.domain)
