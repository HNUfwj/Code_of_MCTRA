import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
DATASETS = {'JMERE': 'jmere', 'MNRE': 'mnre', 'MRE-MI': 'mre-mi'}
METHODS = ['ExpFlow', 'Self-Refine', 'KGMEL', 'MegaRAG', 'VaLiK']
ROUNDS = ['R1', 'R2', 'R3']
DIM = 256
LR = 0.001
EPOCHS = 200
MARGIN = 6.0
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class RotatE(nn.Module):

    def __init__(self, n_ent, n_rel, dim):
        super().__init__()
        assert dim % 2 == 0
        self.ent_emb = nn.Embedding(n_ent, dim)
        self.rel_emb = nn.Embedding(n_rel, dim)
        nn.init.xavier_uniform_(self.ent_emb.weight.data)
        nn.init.xavier_uniform_(self.rel_emb.weight.data)
        self.normalize_rel()

    def normalize_rel(self):
        with torch.no_grad():
            re, im = self.rel_emb.weight.chunk(2, dim=1)
            norm = torch.sqrt(re * re + im * im + 1e-08)
            self.rel_emb.weight.copy_(torch.cat([re / norm, im / norm], dim=1))

    @staticmethod
    def _rotate(h, r):
        h_re, h_im = h.chunk(2, dim=-1)
        r_re, r_im = r.chunk(2, dim=-1)
        return torch.cat([h_re * r_re - h_im * r_im, h_re * r_im + h_im * r_re], dim=-1)

    def score(self, h_idx, r_idx, t_idx):
        h = self.ent_emb(h_idx)
        r = self.rel_emb(r_idx)
        t = self.ent_emb(t_idx)
        d = torch.norm(self._rotate(h, r) - t, p=2, dim=-1)
        return -d

def train_rotate(train_idx, n_ent, n_rel, dim, seed):
    torch.manual_seed(seed)
    model = RotatE(n_ent, n_rel, dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    train_idx = list(set(train_idx))
    h = torch.tensor([t[0] for t in train_idx], device=DEVICE)
    r = torch.tensor([t[1] for t in train_idx], device=DEVICE)
    t = torch.tensor([t[2] for t in train_idx], device=DEVICE)
    n = len(train_idx)
    if n == 0:
        return model
    for _ in range(EPOCHS):
        corrupt_head = torch.rand(n, device=DEVICE) < 0.5
        neg_ent = torch.randint(0, n_ent, (n,), device=DEVICE)
        hn = torch.where(corrupt_head, neg_ent, h)
        tn = torch.where(corrupt_head, t, neg_ent)
        model.normalize_rel()
        pos = model.score(h, r, t)
        neg = model.score(hn, r, tn)
        loss = F.relu(MARGIN + neg - pos).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.normalize_rel()
    model.eval()
    return model
SEEDS = json.loads((Path(__file__).parent / 'seeds_50.json').read_text(encoding='utf-8'))['seeds']
