# -*- coding: utf-8 -*-
"""mini-ImageNet 数据读取与 episode 采样（84×84，100 类，64/16/20 划分）。

数据来自 HuggingFace 镜像上的 parquet 分片（GATE-engine/mini_imagenet，
train 38400 / val 9600 / test 12000，即每类 600 张）。这里把它压成 npy
（uint8，84×84×3），之后所有实验只读这份文件。
"""

import io
import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE, "data", "raw")
OUT_DIR = os.path.join(BASE, "data")

SPLITS = {
    "train": ["train-00000-of-00006-c7140eef5412dc9b.parquet",
              "train-00001-of-00006-cca25eb9a700a98a.parquet",
              "train-00002-of-00006-361ce01fe69ee584.parquet",
              "train-00003-of-00006-0d3c2a1a8099d74e.parquet",
              "train-00004-of-00006-cc1185f5721ab207.parquet",
              "train-00005-of-00006-b275fae4d289bd66.parquet"],
    "val": ["validation-00000-of-00002-d9e5dc4f127ac79e.parquet",
            "validation-00001-of-00002-7f75e124744adcea.parquet"],
    "test": ["test-00000-of-00002-a07875a8dd83cc9a.parquet",
             "test-00001-of-00002-5ef02806b1ca244c.parquet"],
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _decode_files(paths, size=84):
    """逐 batch 解码，避免一次性把几 GB 的 bytes 读进内存。"""
    import pyarrow.parquet as pq
    from PIL import Image

    xs, ys = [], []
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=512, columns=["image", "label"]):
            cols = batch.to_pydict()
            for rec, lab in zip(cols["image"], cols["label"]):
                b = rec["bytes"] if isinstance(rec, dict) else rec
                im = Image.open(io.BytesIO(b)).convert("RGB")
                if im.size != (size, size):
                    im = im.resize((size, size), Image.BICUBIC)
                xs.append(np.asarray(im, dtype=np.uint8))
                ys.append(int(lab))
    return np.stack(xs), np.asarray(ys, dtype=np.int16)


def prepare(force=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    for split, files in SPLITS.items():
        if os.path.exists(os.path.join(OUT_DIR, "%s_x.npy" % split)) and not force:
            continue
        paths = [os.path.join(RAW_DIR, f) for f in files]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            raise SystemExit("缺少分片：%s" % missing[0])
        x, y = _decode_files(paths)
        # 原始 label 是 ImageNet 的类别号，重排成 0..K-1
        uniq = np.unique(y)
        mapping = {int(u): k for k, u in enumerate(uniq)}
        y = np.array([mapping[int(v)] for v in y], dtype=np.int16)
        np.save(os.path.join(OUT_DIR, "%s_x.npy" % split), x)
        np.save(os.path.join(OUT_DIR, "%s_y.npy" % split), y)
        print("%-6s %5d 张，%2d 类，每类 %d" % (split, len(x), len(uniq),
                                              len(x) // max(1, len(uniq))), flush=True)


def load_split(split):
    x = np.load(os.path.join(OUT_DIR, "%s_x.npy" % split), mmap_mode="r")
    y = np.load(os.path.join(OUT_DIR, "%s_y.npy" % split))
    return x, y


class EpisodeData:
    """把某个 split 组织成 episode。同一个 seed 完全可复现。"""

    def __init__(self, split, n_way=5, k_shot=5, q_query=10, seed=0, augment=False):
        self.x, self.y = load_split(split)
        self.n_way, self.k_shot, self.q_query = n_way, k_shot, q_query
        self.augment = augment
        self.rng = np.random.RandomState(seed)
        self.class_idx = [np.where(self.y == c)[0] for c in np.unique(self.y)]
        self.n_class = len(self.class_idx)

    def sample(self):
        import torch

        cls = self.rng.choice(self.n_class, self.n_way, replace=False)
        need = self.k_shot + self.q_query
        sx, sy, qx, qy = [], [], [], []
        for i, c in enumerate(cls):
            pool = self.class_idx[c]
            pick = self.rng.choice(pool, need, replace=False)
            sx.append(np.asarray(self.x[pick[:self.k_shot]]))
            qx.append(np.asarray(self.x[pick[self.k_shot:]]))
            sy += [i] * self.k_shot
            qy += [i] * self.q_query
        return (self._to_tensor(np.concatenate(sx)),
                torch.as_tensor(sy, dtype=torch.long),
                self._to_tensor(np.concatenate(qx)),
                torch.as_tensor(qy, dtype=torch.long))

    def _to_tensor(self, arr):
        import torch
        import torch.nn.functional as F

        t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
        if self.augment:
            if self.rng.rand() < 0.5:
                t = torch.flip(t, dims=[3])
            pad = 8
            t = F.pad(t, (pad, pad, pad, pad), mode="reflect")
            ox, oy = self.rng.randint(0, 2 * pad + 1, size=2)
            t = t[:, :, oy:oy + 84, ox:ox + 84]
        mean = torch.from_numpy(MEAN).view(1, 3, 1, 1)
        std = torch.from_numpy(STD).view(1, 3, 1, 1)
        return (t - mean) / std


def class_split_summary():
    out = {}
    for s in SPLITS:
        _, y = load_split(s)
        out[s] = {"n": int(len(y)), "classes": int(len(np.unique(y)))}
    return out


if __name__ == "__main__":
    prepare()
    print(class_split_summary())
