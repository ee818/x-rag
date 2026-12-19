"""多语言句子编码器：mean-pooling + L2 归一化，指纹缓存到 npy。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"

torch.set_num_threads(max(1, min(16, torch.get_num_threads())))


class Encoder:
    def __init__(self, path: str | Path, max_len: int = 192):
        self.path = str(path)
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModel.from_pretrained(self.path)
        self.model.eval()

    @property
    def dim(self) -> int:
        return int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 64,
               prefix: str = "", verbose: bool = False) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [prefix + t for t in texts[i:i + batch_size]]
            enc = self.tok(batch, padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt")
            h = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            out.append(emb.float().numpy())
            if verbose and (i // batch_size) % 20 == 0:
                print("  编码 %d/%d" % (min(i + batch_size, len(texts)), len(texts)), flush=True)
        return np.vstack(out) if out else np.zeros((0, self.dim), dtype=np.float32)

    def save(self, out_dir: str | Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        self.tok.save_pretrained(out_dir)


def cache_key(name: str, texts: list[str], extra: str = "") -> str:
    h = hashlib.md5()
    h.update(extra.encode())
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return "%s_%s" % (name, h.hexdigest()[:16])


def encode_cached(enc: Encoder, texts: list[str], name: str,
                  extra: str = "", prefix: str = "", reuse: bool = True) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = cache_key(name, texts, extra + "|" + prefix)
    p = CACHE / (key + ".npy")
    if reuse and p.exists():
        arr = np.load(p)
        if arr.shape[0] == len(texts):
            print("  命中缓存 %s %s" % (p.name, arr.shape), flush=True)
            return arr
    arr = enc.encode(texts, prefix=prefix, verbose=True)
    np.save(p, arr)
    meta = CACHE / (key + ".json")
    meta.write_text(json.dumps({"name": name, "n": len(texts), "prefix": prefix,
                                "extra": extra}, ensure_ascii=False), encoding="utf-8")
    return arr
