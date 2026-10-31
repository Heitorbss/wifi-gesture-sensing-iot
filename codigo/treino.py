"""Treino CNN/GRU no BVP oficial (Widar 3.0, 20181211).

Uso (da raiz do projeto):
  python codigo/treino.py <in|user|pos|ori> <modelo> [pad|resample|widar] [sem|norm|padr]
                       [--seeds 42 43 44] [--fold user8] [--epocas N]

Modelos:
  cnn       : CNN propria (quadros como canais)
  gru       : GRU propria (22 passos de 400 valores)
  cnngru    : CNN+GRU propria (CNN em cada quadro, GRU na sequencia)
  Modelos originais do SenseFi (codigo/modelos_sensefi.py, sem alteracoes):
  sf_mlp, sf_lenet, sf_resnet18, sf_gru, sf_lstm, sf_bilstm, sf_cnngru
  Receita de treino: os modelos sf_* usam o lote e as epocas do SenseFi para o
  Widar (util.py/run.py): lote 64; epocas 30 (MLP), 100 (LeNet, ResNet18) e
  200 (GRU, LSTM, BiLSTM, CNN+GRU). Os nossos usam lote 32 e 100 epocas.
  --epocas, se informado, substitui o numero de epocas de qualquer modelo.
Normalizacao: sem | norm (soma da amostra = 1) | padr (padronizacao do SenseFi)

Mudancas em relacao a versao anterior:
  - validacao separada: a melhor epoca e escolhida pela VALIDACAO e o
    teste e avaliado UMA vez, no fim;
  - cenarios user/pos/ori rodam leave-one-out em todos os valores (como no
    Widar 3.0); --fold roda so um valor (ex.: --fold user8, --fold 5);
  - varias seeds (--seeds), F1 macro, CSV em resultados/metricas/resultados.csv
    e matriz de confusao somada em resultados/figuras/.
O split de TESTE in-domain usa sempre a seed 42 (o mesmo da versao anterior);
a seed de cada rodada muda a inicializacao, o embaralhamento e a validacao.
"""
import os
import csv
import time
import copy
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataset_bvp import (indexar, BVPDataset, split_in_domain,
                         separar_validacao, folds_por, GESTOS, T_FIXO, NORMS, MODOS)
from modelos_sensefi import (Widar_MLP, Widar_LeNet, Widar_ResNet18, Widar_GRU,
                             Widar_LSTM, Widar_BiLSTM, Widar_CNN_GRU)

SEED_SPLIT = 42
BATCH = 32
LR = 1e-3
NOMES = [GESTOS[str(i)] for i in range(1, 7)]
CSV_PATH = "resultados/metricas/resultados.csv"
FIG_DIR = "resultados/figuras"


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


class CNNGRU(nn.Module):
    """CNN aplicada a cada quadro (extrai o padrao espacial) seguida de GRU
    (acompanha a evolucao no tempo). Mesma ideia do Widar 3.0."""
    def __init__(self, n_classes=6, hidden=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16x10x10
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32x5x5
            nn.Flatten(), nn.Linear(32 * 5 * 5, 64), nn.ReLU())
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.c = nn.Sequential(nn.Dropout(0.5), nn.Linear(hidden, n_classes))

    def forward(self, x):
        b, t = x.shape[0], x.shape[1]
        f = self.cnn(x.reshape(b * t, 1, 20, 20))   # (B*T, 64)
        _, h = self.gru(f.reshape(b, t, -1))        # sequencia (B, T, 64)
        return self.c(h[-1])


MODELOS = {
    "cnn": lambda: CNN(),
    "gru": lambda: GRU(),
    "cnngru": lambda: CNNGRU(),
    "sf_mlp": lambda: Widar_MLP(6),
    "sf_lenet": lambda: Widar_LeNet(6),
    "sf_resnet18": lambda: Widar_ResNet18(6),
    "sf_gru": lambda: Widar_GRU(6),
    "sf_lstm": lambda: Widar_LSTM(6),
    "sf_bilstm": lambda: Widar_BiLSTM(6),
    "sf_cnngru": lambda: Widar_CNN_GRU(6),
}

# Receita de treino do SenseFi para o Widar: (lote, epocas)
RECEITA_SF = {
    "sf_mlp": (64, 30),
    "sf_lenet": (64, 100),
    "sf_resnet18": (64, 100),
    "sf_gru": (64, 200),
    "sf_lstm": (64, 200),
    "sf_bilstm": (64, 200),
    "sf_cnngru": (64, 200),
}
RECEITA_NOSSA = (BATCH, 100)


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


def treinar(nome_modelo, tr, va, te, seed, modo, norm, epocas, rotulo, lote=BATCH):
    """Treina, escolhe a melhor epoca pela validacao e testa uma vez."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    modelo = MODELOS[nome_modelo]()
    n_par = sum(p.numel() for p in modelo.parameters())
    print(f"  [{rotulo}] modelo {nome_modelo}: {n_par} parametros", flush=True)
    g = torch.Generator().manual_seed(seed)
    ltr = DataLoader(BVPDataset(tr, modo=modo, norm=norm),
                     batch_size=lote, shuffle=True, generator=g)
    lva = DataLoader(BVPDataset(va, modo=modo, norm=norm),
                     batch_size=lote)
    lte = DataLoader(BVPDataset(te, modo=modo, norm=norm),
                     batch_size=lote)
    opt = torch.optim.Adam(modelo.parameters(), lr=LR)
    perda = nn.CrossEntropyLoss()

    melhor_acc, melhor_ep, melhor_estado = -1.0, 0, None
    t0 = time.time()
    for ep in range(1, epocas + 1):
        modelo.train()
        tot = 0.0
        for x, y in ltr:
            opt.zero_grad()
            l = perda(modelo(x), y)
            l.backward()
            opt.step()
            tot += l.item() * len(y)
        yv, pv = avaliar(modelo, lva)
        acc_val = (yv == pv).mean()
        if acc_val > melhor_acc:  # empate: fica a epoca mais antiga
            melhor_acc, melhor_ep = acc_val, ep
            melhor_estado = copy.deepcopy(modelo.state_dict())
        if ep % 10 == 0 or ep == 1:
            print(f"  [{rotulo}] ep {ep:3d} perda {tot/len(tr):.4f} "
                  f"acc val {acc_val:.3f} ({time.time()-t0:.0f}s)", flush=True)

    modelo.load_state_dict(melhor_estado)
    yt, pt = avaliar(modelo, lte)
    acc, cm, f1 = metricas(yt, pt)
    print(f"  [{rotulo}] melhor epoca {melhor_ep} (acc val {melhor_acc:.3f}) "
          f"-> acc TESTE {acc:.4f} | F1 macro {np.mean(f1):.4f}", flush=True)
    return {"melhor_epoca": melhor_ep, "acc_val": float(melhor_acc),
            "acc_teste": float(acc), "f1_macro": float(np.mean(f1)),
            "f1": f1, "cm": cm}


def salvar_csv(linha):
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    novo = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linha.keys()))
        if novo:
            w.writeheader()
        w.writerow(linha)


def salvar_matriz(cm, titulo, nome_arquivo):
    os.makedirs(FIG_DIR, exist_ok=True)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center",
                    va="center", fontsize=7,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(6))
    ax.set_xticklabels(NOMES, rotation=45, ha="right")
    ax.set_yticks(range(6))
    ax.set_yticklabels(NOMES)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    caminho = os.path.join(FIG_DIR, nome_arquivo)
    plt.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def montar_folds(itens, cenario, fold):
    if cenario == "in":
        tr, te = split_in_domain(itens, seed=SEED_SPLIT)
        return [("aleatorio", tr, te)]
    campo = {"user": "user", "pos": "pos", "ori": "ori"}[cenario]
    folds = folds_por(itens, campo)
    if fold is not None:
        folds = [f for f in folds if str(f[0]) == fold]
        if not folds:
            raise SystemExit(f"fold '{fold}' nao existe para o cenario {cenario}")
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cenario", choices=["in", "user", "pos", "ori"])
    ap.add_argument("modelo", choices=list(MODELOS))
    ap.add_argument("modo", nargs="?", default="pad", choices=list(MODOS))
    ap.add_argument("norm", nargs="?", default="sem", choices=list(NORMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--fold", default=None)
    ap.add_argument("--epocas", type=int, default=None)
    a = ap.parse_args()
    lote, epocas = RECEITA_SF.get(a.modelo, RECEITA_NOSSA)
    if a.epocas is not None:
        epocas = a.epocas
    a.epocas = epocas

    itens = indexar()
    folds = montar_folds(itens, a.cenario, a.fold)
    print(f"Cenario {a.cenario} | modelo {a.modelo} | modo {a.modo} | "
          f"norm {a.norm} | seeds {a.seeds} | {len(folds)} fold(s) | "
          f"{a.epocas} epocas | lote {lote}")

    resultados = []
    cm_total = np.zeros((6, 6), dtype=int)
    for valor, tr_completo, te in folds:
        for seed in a.seeds:
            tr, va = separar_validacao(tr_completo, seed=seed)
            rotulo = f"{a.cenario}={valor} seed={seed}"
            print(f"\n{rotulo}: {len(tr)} treino / {len(va)} val / {len(te)} teste")
            r = treinar(a.modelo, tr, va, te, seed, a.modo, a.norm,
                        a.epocas, rotulo, lote)
            cm_total += r["cm"]
            resultados.append((valor, r))
            linha = {"data_hora": datetime.now().strftime("%Y-%m-%d %H:%M"),
                     "cenario": a.cenario, "fold": valor, "modelo": a.modelo,
                     "modo": a.modo, "norm": a.norm, "seed": seed,
                     "epocas": a.epocas, "n_treino": len(tr), "n_val": len(va),
                     "n_teste": len(te), "melhor_epoca": r["melhor_epoca"],
                     "acc_val": round(r["acc_val"], 4),
                     "acc_teste": round(r["acc_teste"], 4),
                     "f1_macro": round(r["f1_macro"], 4)}
            for i, nome in enumerate(NOMES):
                linha[f"f1_{nome}"] = round(r["f1"][i], 4)
            salvar_csv(linha)

    # ----- resumo -----
    accs = np.array([r["acc_teste"] for _, r in resultados])
    f1s = np.array([r["f1_macro"] for _, r in resultados])
    print("\n================ RESUMO ================")
    for valor in [f[0] for f in folds]:
        a_v = [r["acc_teste"] for v, r in resultados if v == valor]
        print(f"  fold {str(valor):10s}: acc {np.mean(a_v):.4f} "
              f"+- {np.std(a_v):.4f} ({len(a_v)} seed(s))")
    print(f"  GERAL: acc {accs.mean():.4f} +- {accs.std():.4f} | "
          f"F1 macro {f1s.mean():.4f} +- {f1s.std():.4f} "
          f"({len(accs)} rodada(s))")
    sufixo = f"{a.cenario}_{a.modelo}_{a.modo}_{a.norm}"
    if a.fold is not None:
        sufixo += f"_fold-{a.fold}"
    fig = salvar_matriz(cm_total, f"{sufixo} (soma de {len(accs)} rodadas)",
                        f"cm_{sufixo}.png")
    print("Matriz de confusao somada (linhas=real, colunas=previsto):")
    print(cm_total)
    print(f"Figura: {fig}\nCSV: {CSV_PATH}")


if __name__ == "__main__":
    main()