import os
import glob
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset

BVP_DIR = "data/bvp_oficial/BVP/20181211-VS/6-link"
T_FIXO = 22
GESTOS = {"1": "Push&Pull", "2": "Sweep", "3": "Clap",
          "4": "Slide", "5": "Draw-O(H)", "6": "Draw-Zigzag(H)"}


def indexar(bvp_dir=BVP_DIR):
    """Lista amostras validas: dicts com caminho e metadados."""
    itens = []
    for f in sorted(glob.glob(f"{bvp_dir}/user*/*.mat")):
        if os.path.getsize(f) == 0:
            continue
        p = os.path.basename(f).split("-")
        itens.append({"path": f, "user": p[0], "gesto": int(p[1]) - 1,
                      "pos": int(p[2]), "ori": int(p[3]), "rep": int(p[4])})
    return itens


def carregar(path, t_fixo=T_FIXO, modo="pad", normalizar=False):
    m = sio.loadmat(path)["velocity_spectrum_ro"].astype(np.float32)  # (20,20,T)
    T = m.shape[2]
    if modo == "pad":
        if T >= t_fixo:
            m = m[:, :, :t_fixo]
        else:
            m = np.pad(m, ((0, 0), (0, 0), (0, t_fixo - T)))
    else:  # reamostragem temporal linear (A1)
        idx = np.linspace(0, T - 1, t_fixo)
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, T - 1)
        w = (idx - lo).astype(np.float32)
        m = m[:, :, lo] * (1 - w) + m[:, :, hi] * w
    if normalizar:  # A2: soma total da amostra = 1
        s = m.sum()
        if s > 0:
            m = m / s
    return np.transpose(m, (2, 0, 1))  # (T, 20, 20)


class BVPDataset(Dataset):
    def __init__(self, itens, t_fixo=T_FIXO, modo="pad", normalizar=False):
        self.itens, self.t_fixo = itens, t_fixo
        self.modo, self.normalizar = modo, normalizar

    def __len__(self):
        return len(self.itens)

    def __getitem__(self, i):
        it = self.itens[i]
        x = torch.from_numpy(carregar(it["path"], self.t_fixo,
                                      self.modo, self.normalizar))
        return x, it["gesto"]


def split_in_domain(itens, frac_teste=0.2, seed=42):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for g in sorted({it["gesto"] for it in itens}):
        grupo = [it for it in itens if it["gesto"] == g]
        rng.shuffle(grupo)
        n = int(len(grupo) * frac_teste)
        te += grupo[:n]
        tr += grupo[n:]
    return tr, te


def split_por(itens, campo, valores_teste):
    tr = [it for it in itens if it[campo] not in valores_teste]
    te = [it for it in itens if it[campo] in valores_teste]
    return tr, te


if __name__ == "__main__":
    itens = indexar()
    print("amostras:", len(itens))
    x, y = BVPDataset(itens)[0]
    print("shape:", tuple(x.shape), "| classe:", y)
    tr, te = split_in_domain(itens)
    print("in-domain:", len(tr), "treino /", len(te), "teste")
    tr, te = split_por(itens, "user", {"user8"})
    print("cross-user:", len(tr), "treino /", len(te), "teste")