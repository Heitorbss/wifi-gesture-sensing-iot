"""Treino de uma CNN 1D no CSI (tarefa d com CSI) e comparacao com o BVP.

Entrada: o cache gerado por prepara_csi.py (dados/csi_cache/csi_T100.npz).
Cada amostra: 300 medidas (6 receptores x 50) ao longo de 100 instantes.

Versoes (argumento versao):
  inteiro : arquivo inteiro (comparacao justa com o BVP, que tambem usa o arquivo inteiro)
  seg     : so o trecho do gesto achado pela segmentacao automatica (tarefa c)

Modelo (CNN 1D no tempo): as 300 medidas entram como canais e os filtros
deslizam ao longo do tempo, procurando padroes curtos de variacao.
  Conv1d(300->128, 5) + BatchNorm + ReLU + MaxPool(2)   100 -> 50 instantes
  Conv1d(128->128, 5) + BatchNorm + ReLU + MaxPool(2)    50 -> 25
  Conv1d(128->128, 3) + BatchNorm + ReLU
  media global no tempo -> Dropout(0,5) -> Linear(128->6)
BatchNorm reescala as saidas de cada camada durante o treino; ajuda a treinar
de forma estavel com 300 canais de entrada.

Protocolo IGUAL ao do BVP (treino.py): mesmo split de teste (seed 42), mesma
validacao (15% do treino, estratificada), melhor epoca pela validacao, teste
avaliado uma vez, Adam lr 1e-3, lote 32, 100 epocas, seeds 42 43 44.
Se nenhuma execucao faltar no cache, os conjuntos de teste sao identicos aos do BVP.

Tecnicas contra sobreajuste (desligadas por padrao, para manter a linha de base):
  --wd X  : weight decay (AdamW): penaliza pesos grandes, o modelo fica mais "simples";
  --aug   : aumento de dados a cada lote de treino (nunca na validacao/teste):
            - recorte no tempo: pega 80-100% da amostra em posicao aleatoria e
              estica de volta para 100 instantes (gesto um pouco mais rapido/lento);
            - ruido gaussiano pequeno (desvio 0,1; os dados tem desvio 1);
            - com probabilidade 0,5, zera um receptor inteiro (50 medidas), para o
              modelo nao depender de um receptor so.

Uso (da raiz do projeto):
  python codigo/treino_csi.py in inteiro --seeds 42 43 44
  python codigo/treino_csi.py in inteiro --seeds 42 43 44 --wd 1e-3 --aug
  python codigo/treino_csi.py in seg --seeds 42 43 44
  python codigo/treino_csi.py user inteiro --seeds 42
  python codigo/treino_csi.py user seg --fold user8 --epocas 5   # teste rapido
"""
import time
import copy
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from dataset_bvp import indexar, separar_validacao
from treino import (avaliar, metricas, salvar_csv, salvar_matriz, montar_folds,
                    NOMES, LR, CSV_PATH)
from prepara_csi import chave_item

CACHE = "dados/csi_cache/csi_T100.npz"
LOTE = 32
EPOCAS = 100


class CNN1D(nn.Module):
    def __init__(self, n_entrada=300, n_classes=6, c=128):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(n_entrada, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.c = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.c(self.f(x))


class CSIDataset(Dataset):
    def __init__(self, itens, x_cache, indice):
        idx = [indice[chave_item(it)] for it in itens]
        self.x = torch.from_numpy(x_cache[idx].astype(np.float32))
        self.y = torch.tensor([it["gesto"] for it in itens], dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def aumenta(x):
    """Aumento de dados num lote (B, 300, 100); usado so no treino."""
    b, c, t = x.shape
    saida = torch.empty_like(x)
    for i in range(b):
        n = int(t * float(torch.empty(1).uniform_(0.8, 1.0)))
        ini = int(torch.randint(0, t - n + 1, (1,)))
        trecho = x[i:i + 1, :, ini:ini + n]
        saida[i] = F.interpolate(trecho, size=t, mode="linear", align_corners=True)[0]
    saida = saida + 0.1 * torch.randn_like(saida)
    for i in range(b):
        if float(torch.rand(1)) < 0.5:
            rx = int(torch.randint(0, 6, (1,)))
            saida[i, rx * 50:(rx + 1) * 50] = 0.0
    return saida


def treinar(tr, va, te, x_cache, indice, seed, epocas, rotulo, wd=0.0, usar_aug=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    modelo = CNN1D()
    n_par = sum(p.numel() for p in modelo.parameters())
    print(f"  [{rotulo}] CNN 1D no CSI: {n_par} parametros", flush=True)
    g = torch.Generator().manual_seed(seed)
    ltr = DataLoader(CSIDataset(tr, x_cache, indice), batch_size=LOTE,
                     shuffle=True, generator=g)
    lva = DataLoader(CSIDataset(va, x_cache, indice), batch_size=LOTE)
    lte = DataLoader(CSIDataset(te, x_cache, indice), batch_size=LOTE)
    if wd > 0:
        opt = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=wd)
    else:
        opt = torch.optim.Adam(modelo.parameters(), lr=LR)
    perda = nn.CrossEntropyLoss()

    melhor_acc, melhor_ep, melhor_estado = -1.0, 0, None
    t0 = time.time()
    for ep in range(1, epocas + 1):
        modelo.train()
        tot = 0.0
        for x, y in ltr:
            if usar_aug:
                x = aumenta(x)
            opt.zero_grad()
            l = perda(modelo(x), y)
            l.backward()
            opt.step()
            tot += l.item() * len(y)
        yv, pv = avaliar(modelo, lva)
        acc_val = (yv == pv).mean()
        if acc_val > melhor_acc:
            melhor_acc, melhor_ep = acc_val, ep
            melhor_estado = copy.deepcopy(modelo.state_dict())
        if ep % 10 == 0 or ep == 1:
            print(f"  [{rotulo}] ep {ep:3d} perda {tot / len(tr):.4f} "
                  f"acc val {acc_val:.3f} ({time.time() - t0:.0f}s)", flush=True)

    modelo.load_state_dict(melhor_estado)
    yt, pt = avaliar(modelo, lte)
    acc, cm, f1 = metricas(yt, pt)
    print(f"  [{rotulo}] melhor epoca {melhor_ep} (acc val {melhor_acc:.3f}) "
          f"-> acc TESTE {acc:.4f} | F1 macro {np.mean(f1):.4f}", flush=True)
    return {"melhor_epoca": melhor_ep, "acc_val": float(melhor_acc),
            "acc_teste": float(acc), "f1_macro": float(np.mean(f1)),
            "f1": f1, "cm": cm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cenario", choices=["in", "user", "pos", "ori"])
    ap.add_argument("versao", choices=["inteiro", "seg"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--fold", default=None)
    ap.add_argument("--epocas", type=int, default=EPOCAS)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--wd", type=float, default=0.0, help="weight decay (0 = desligado)")
    ap.add_argument("--aug", action="store_true", help="liga o aumento de dados")
    a = ap.parse_args()

    dados = np.load(a.cache)
    chaves = [str(c) for c in dados["chaves"]]
    indice = {c: i for i, c in enumerate(chaves)}
    x_cache = dados[f"x_{a.versao}"]
    print(f"Cache {a.cache}: {len(chaves)} execucoes, versao '{a.versao}', "
          f"forma {x_cache.shape}")

    todos = indexar()
    itens = [it for it in todos if chave_item(it) in indice]
    faltam = len(todos) - len(itens)
    if faltam:
        print(f"ATENCAO: {faltam} execucoes do BVP nao estao no cache; "
              "o split de teste NAO sera identico ao do BVP.")
    else:
        print("Todas as execucoes do BVP estao no cache: mesmo split de teste do BVP.")

    folds = montar_folds(itens, a.cenario, a.fold)
    nome_modelo = "csi_cnn1d"
    if a.wd > 0:
        nome_modelo += f"_wd{a.wd:g}"
    if a.aug:
        nome_modelo += "_aug"
    print(f"Cenario {a.cenario} | versao {a.versao} | modelo {nome_modelo} | "
          f"seeds {a.seeds} | {len(folds)} fold(s) | {a.epocas} epocas | lote {LOTE}")

    resultados = []
    cm_total = np.zeros((6, 6), dtype=int)
    for valor, tr_completo, te in folds:
        for seed in a.seeds:
            tr, va = separar_validacao(tr_completo, seed=seed)
            rotulo = f"{a.cenario}={valor} seed={seed}"
            print(f"\n{rotulo}: {len(tr)} treino / {len(va)} val / {len(te)} teste")
            r = treinar(tr, va, te, x_cache, indice, seed, a.epocas, rotulo,
                        wd=a.wd, usar_aug=a.aug)
            cm_total += r["cm"]
            resultados.append((valor, r))
            linha = {"data_hora": datetime.now().strftime("%Y-%m-%d %H:%M"),
                     "cenario": a.cenario, "fold": valor, "modelo": nome_modelo,
                     "modo": f"csi_{a.versao}", "norm": "zscore", "seed": seed,
                     "epocas": a.epocas, "n_treino": len(tr), "n_val": len(va),
                     "n_teste": len(te), "melhor_epoca": r["melhor_epoca"],
                     "acc_val": round(r["acc_val"], 4),
                     "acc_teste": round(r["acc_teste"], 4),
                     "f1_macro": round(r["f1_macro"], 4)}
            for i, nome in enumerate(NOMES):
                linha[f"f1_{nome}"] = round(r["f1"][i], 4)
            salvar_csv(linha)

    accs = np.array([r["acc_teste"] for _, r in resultados])
    f1s = np.array([r["f1_macro"] for _, r in resultados])
    print("\n================ RESUMO ================")
    for valor in [f[0] for f in folds]:
        a_v = [r["acc_teste"] for v, r in resultados if v == valor]
        print(f"  fold {str(valor):10s}: acc {np.mean(a_v):.4f} "
              f"+- {np.std(a_v):.4f} ({len(a_v)} seed(s))")
    print(f"  GERAL: acc {accs.mean():.4f} +- {accs.std():.4f} | "
          f"F1 macro {f1s.mean():.4f} +- {f1s.std():.4f} ({len(accs)} rodada(s))")
    sufixo = f"{a.cenario}_{nome_modelo}_{a.versao}"
    if a.fold is not None:
        sufixo += f"_fold-{a.fold}"
    fig = salvar_matriz(cm_total, f"{sufixo} (soma de {len(accs)} rodadas)",
                        f"cm_{sufixo}.png")
    print("Matriz de confusao somada (linhas=real, colunas=previsto):")
    print(cm_total)
    print(f"Figura: {fig}\nCSV: {CSV_PATH}")


if __name__ == "__main__":
    main()