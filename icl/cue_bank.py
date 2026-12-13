"""Encode the language cues with a frozen text encoder and run the classifier gate.

Encoder: sentence-transformers/all-MiniLM-L6-v2 (mean-pooled, L2-normalised, 384-d), loaded with plain transformers.
Saves output/icl/data/cues.pt:
  {split: {"emb": (n, 384), "y": (n,), "text": [...]}} for train / test / test_shift, plus
  "masked": {"alpha": (A,), "emb": (A, D, n_train, 384)}: train commands with each word replaced by [MASK] w.p. alpha
  (D draws per alpha), for the text-masking corruption kernel. (Embedding-noise corruption is applied on the fly.)
Gate: a linear probe trained on train embeddings; its top-1 on held-out types says how far the test cues are shifted.
Target from the plan: test top-1 roughly .5-.8 (informative but shifted).

python icl/cue_bank.py
"""
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.commands import FRUITS, commands  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Encoder:
    def __init__(self, dev="cpu"):
        # the venv's torchaudio is built for a different CUDA than torch and breaks transformers' model imports
        sys.modules.setdefault("torchaudio", None)
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], padding=True, truncation=True, return_tensors="pt").to(self.dev)
            h = self.model(**b).last_hidden_state
            m = b["attention_mask"][..., None].float()
            out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
        return torch.cat(out)


def mask_words(text, alpha, rng):
    return " ".join("[MASK]" if rng.random() < alpha else w for w in text.split())


def probe(xtr, ytr, xs, iters=500):
    """Multinomial logistic regression (weight decay), returns predictions for each x in xs."""
    W = torch.zeros(xtr.shape[1], len(FRUITS), requires_grad=True)
    b = torch.zeros(len(FRUITS), requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xtr @ W + b, ytr) + 1e-3 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return [(x @ W + b).argmax(-1) for x in xs]


def main():
    torch.manual_seed(0)
    enc = Encoder()
    bank = {}
    for split in ("train", "test", "test_shift"):
        c = commands(split)
        bank[split] = dict(emb=enc([t for t, _ in c]), y=torch.tensor([y for _, y in c]), text=[t for t, _ in c])
        print(f"{split}: {len(c)} commands")
    rng = random.Random(0)
    alphas = torch.linspace(0, 1, 11)
    D = 4
    tr_text = bank["train"]["text"]
    memb = torch.stack([torch.stack([enc([mask_words(t, float(a), rng) for t in tr_text]) for _ in range(D)]) for a in alphas])
    bank["masked"] = dict(alpha=alphas, emb=memb)
    out = os.path.join(ROOT, "output", "icl", "data", "cues.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(bank, out)
    print("saved", out)

    # gate: probe trained on train-type embeddings (by expression, so train acc is not trivially 1 via templates)
    tr = bank["train"]
    preds = probe(tr["emb"], tr["y"], [bank[s]["emb"] for s in ("train", "test", "test_shift")])
    for s, p in zip(("train", "test", "test_shift"), preds):
        y = bank[s]["y"]
        acc = (p == y).float().mean().item()
        per = [(p[y == i] == i).float().mean().item() for i in range(len(FRUITS))]
        print(f"gate {s:10s} top-1 {acc:.3f}  per fruit " + " ".join(f"{f}:{a:.2f}" for f, a in zip(FRUITS, per)))
    # nearest-centroid (no training) for reference
    cent = torch.stack([F.normalize(tr["emb"][tr["y"] == i].mean(0), dim=0) for i in range(len(FRUITS))])
    for s in ("test", "test_shift"):
        acc = ((bank[s]["emb"] @ cent.T).argmax(-1) == bank[s]["y"]).float().mean().item()
        print(f"nearest-centroid {s:10s} top-1 {acc:.3f}")
    # how informative are corrupted train cues? (probe on clean train, evaluated on masked / noised train)
    y = tr["y"]
    for a in (0.25, 0.5, 0.75, 0.9):
        ai = int(round(a * 10))
        pm = probe(tr["emb"], y, [memb[ai, 0]])[0]
        e = tr["emb"]
        noisy = (1 - a) * e + a * torch.randn_like(e) / e.shape[1] ** 0.5
        pn = probe(tr["emb"], y, [noisy])[0]
        print(f"alpha {a}: masked-text top-1 {(pm == y).float().mean():.3f}  embedding-noise top-1 {(pn == y).float().mean():.3f}")


if __name__ == "__main__":
    main()
