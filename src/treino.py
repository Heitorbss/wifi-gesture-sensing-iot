import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset_bvp import (indexar, BVPDataset, split_in_domain, split_por,
                         GESTOS, T_FIXO)

SEED = 42
EPOCAS = 60
BATCH = 32
LR = 1e-3
NOMES = [GESTOS[str(i)] for i in range(1, 7)]


class CNN(nn.Module):
    """Quadros do BVP como canais: entrada (B, 22, 20, 20)."""
    def __init__(self, n_classes=6, t=T_FIXO):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(t, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.c = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 5 * 5, 128), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.c(self.f(x))


class GRU(nn.Module):
    """Sequencia de 22 passos, cada um com 400 valores."""
    def __init__(self, n_classes=6, hidden=128):
        super().__init__()
        self.gru = nn.GRU(400, hidden, batch_first=True)
        self.c = nn.Sequential(nn.Dropout(0.5), nn.Linear(hidden, n_classes))

    def forward(self, x):
        x = x.flatten(2)            # (B, T, 400)
        _, h = self.gru(x)
        return self.c(h[-1])


def avaliar(modelo, loader):
    modelo.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(modelo(x).argmax(1))
            ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def metricas(y, p, n=6):
    cm = np.zeros((n, n), dtype=int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    acc = np.trace(cm) / cm.sum()
    f1 = []
    for c in range(n):
        tp = cm[c, c]
        prec = tp / max(cm[:, c].sum(), 1)
        rec = tp / max(cm[c, :].sum(), 1)
        f1.append(2 * prec * rec / max(prec + rec, 1e-9))
    return acc, cm, f1


def treinar(nome_modelo, tr, te, rotulo, modo="pad", normalizar=False):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    modelo = CNN() if nome_modelo == "cnn" else GRU()
    ltr = DataLoader(BVPDataset(tr, modo=modo, normalizar=normalizar),
                     batch_size=BATCH, shuffle=True)
    lte = DataLoader(BVPDataset(te, modo=modo, normalizar=normalizar),
                     batch_size=BATCH)
    opt = torch.optim.Adam(modelo.parameters(), lr=LR)
    perda = nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(1, EPOCAS + 1):
        modelo.train()
        tot = 0.0
        for x, y in ltr:
            opt.zero_grad()
            l = perda(modelo(x), y)
            l.backward()
            opt.step()
            tot += l.item() * len(y)
        if ep % 5 == 0 or ep == 1:
            y_, p_ = avaliar(modelo, lte)
            print(f"[{rotulo}/{nome_modelo}] ep {ep:2d} "
                  f"perda {tot/len(tr):.4f} acc teste {(y_==p_).mean():.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    y_, p_ = avaliar(modelo, lte)
    acc, cm, f1 = metricas(y_, p_)
    print(f"\n== {rotulo} / {nome_modelo} (modo={modo}, norm={normalizar}): "
          f"acuracia {acc:.4f}")
    print("F1 por classe:", {NOMES[i]: round(f1[i], 3) for i in range(6)})
    print("Matriz de confusao (linhas=real, colunas=previsto):\n", cm, "\n")
    return acc


def main():
    cenario = sys.argv[1] if len(sys.argv) > 1 else "in"
    modelo = sys.argv[2] if len(sys.argv) > 2 else "cnn"
    modo = sys.argv[3] if len(sys.argv) > 3 else "pad"
    normalizar = (sys.argv[4] == "norm") if len(sys.argv) > 4 else False

    itens = indexar()
    if cenario == "in":
        tr, te = split_in_domain(itens, seed=SEED)
    elif cenario == "user":
        tr, te = split_por(itens, "user", {"user8"})
    elif cenario == "pos":
        tr, te = split_por(itens, "pos", {5})
    elif cenario == "ori":
        tr, te = split_por(itens, "ori", {5})
    else:
        raise SystemExit("cenario: in | user | pos | ori")
    print(f"Cenario {cenario}: {len(tr)} treino / {len(te)} teste | "
          f"modo={modo} norm={normalizar}")
    treinar(modelo, tr, te, cenario, modo, normalizar)


if __name__ == "__main__":
    main()