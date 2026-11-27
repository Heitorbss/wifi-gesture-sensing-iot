"""Prepara o CSI de todas as execucoes para o treino (tarefa d com CSI).

Para cada execucao que tem BVP (as mesmas 2996 usadas no treino com BVP):
  1. le os 6 receptores (antena transmissora 0);
  2. filtra como na tarefa (c): Hampel (21 pacotes, 3 desvios) + passa-baixas
     Butterworth ordem 4 em 80 Hz;
  3. monta 50 medidas por receptor:
       - amplitude das 3 antenas receptoras (30 subportadoras agrupadas em 10,
         media de 3 vizinhas)                                   -> 3 x 10 = 30
       - diferenca de fase antena0-antena1 e antena0-antena2
         (desembrulhada, sem a media, tambem agrupada em 10)     -> 2 x 10 = 20
     total: 6 receptores x 50 = 300 medidas por instante;
  4. segmenta o gesto com o algoritmo validado (segmenta_csi.py: atividade da
     diferenca de fase, media dos 6 receptores, alfa = 0,9);
  5. gera DUAS versoes, cada uma com T_FIXO = 100 instantes:
       - "inteiro": o arquivo inteiro (comparacao justa com o BVP);
       - "seg"    : so o trecho [inicio, fim] encontrado pelo algoritmo;
     antes de reduzir para 100 instantes aplica uma media movel (anti-aliasing);
  6. padroniza cada medida de cada amostra (z-score no tempo: media 0, desvio 1),
     para tirar diferencas de escala entre receptores e gravacoes.

Saida: dados/csi_cache/csi_T100.npz (ou csi_T100_teste.npz com --limite)
  chaves (M,), x_inteiro (M, 300, 100) float16, x_seg (M, 300, 100) float16,
  ini_s, fim_s, dur_s (M,)

Uso (da raiz do projeto):
  python codigo/prepara_csi.py --limite 40     # teste rapido: mede o tempo
  python codigo/prepara_csi.py                 # todas as execucoes
  python codigo/prepara_csi.py --procs 4       # escolhe quantos processos usar
"""
import os
import time
import argparse
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import uniform_filter1d
from compara_csi_bvp import caminho_csi, carregar_csi, FS
from explora_csi import hampel, passa_baixas, janela_std
from segmenta_csi import segmenta
from dataset_bvp import indexar

CACHE_DIR = "dados/csi_cache"
T_FIXO = 100          # instantes por amostra
ALFA = 0.9            # limiar escolhido na validacao cruzada da tarefa (c)
N_GRUPOS = 10         # 30 subportadoras -> 10 grupos de 3
MIN_SEG = 0.2         # segmento menor que isso (s) -> usa o arquivo inteiro


def chave_item(it):
    return f"{it['user']}-{it['gesto'] + 1}-{it['pos']}-{it['ori']}-{it['rep']}"


def dif_par(csi, b):
    """Diferenca de fase antena0 - antena b, desembrulhada e sem a media."""
    d = np.unwrap(np.angle(csi[:, :, 0] * np.conj(csi[:, :, b])), axis=0)
    return d - d.mean(axis=0, keepdims=True)


def agrupa(x):
    """(N, 30, ...) -> (N, 10, ...): media de 3 subportadoras vizinhas."""
    n = x.shape[0]
    return x.reshape(n, N_GRUPOS, 30 // N_GRUPOS, *x.shape[2:]).mean(axis=2)


def reamostra(x, t_fixo=T_FIXO):
    """(n, F) -> (t_fixo, F): media movel (anti-aliasing) + interpolacao linear."""
    n = len(x)
    fator = n / t_fixo
    if fator > 1:
        x = uniform_filter1d(x, size=max(1, int(round(fator))), axis=0, mode="nearest")
    pos = np.linspace(0, n - 1, t_fixo)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo)[:, None]
    return x[lo] * (1 - w) + x[hi] * w


def zscore(x):
    """(T, F): cada coluna com media 0 e desvio 1 ao longo do tempo."""
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-6)


def processa(it):
    """Retorna (chave, x_inteiro, x_seg, ini, fim, dur) ou (chave, None, motivo)."""
    chave = chave_item(it)
    feats, curvas = [], []
    for rx in range(1, 7):
        csi = carregar_csi(caminho_csi(it["user"], it["gesto"] + 1, it["pos"],
                                       it["ori"], it["rep"], rx))
        if csi is None or len(csi) < 50:
            return chave, None, f"r{rx} ausente ou curto"
        amp = passa_baixas(hampel(np.abs(csi))[0])          # (N, 30, 3)
        d01 = passa_baixas(hampel(dif_par(csi, 1))[0])      # (N, 30)
        d02 = passa_baixas(hampel(dif_par(csi, 2))[0])      # (N, 30)
        # atividade igual a de atividade_execucao (explora_csi.py)
        at = janela_std(d01)
        curvas.append(at / max(np.median(at), 1e-9))
        a = agrupa(amp).transpose(0, 2, 1).reshape(len(csi), -1)   # (N, 30)
        f = np.concatenate([a, agrupa(d01), agrupa(d02)], axis=1)  # (N, 50)
        feats.append(f)
    n = min(len(f) for f in feats)              # receptores diferem em 1-2 pacotes
    x = np.concatenate([f[:n] for f in feats], axis=1)          # (n, 300)
    at = np.mean([c[:n] for c in curvas], axis=0)
    ini, fim = segmenta(at, ALFA)
    i0, i1 = int(ini * FS), int(fim * FS) + 1
    if (i1 - i0) / FS < MIN_SEG:
        i0, i1 = 0, n
    x_int = zscore(reamostra(x)).T.astype(np.float16)            # (300, 100)
    x_seg = zscore(reamostra(x[i0:i1])).T.astype(np.float16)
    return chave, x_int, x_seg, i0 / FS, (i1 - 1) / FS, (n - 1) / FS


def silencia():
    """Os processos auxiliares nao imprimem (o csiread escreve uma linha por arquivo)."""
    nulo = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nulo, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limite", type=int, default=None,
                    help="processa so as N primeiras execucoes (teste de tempo)")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    itens = indexar()
    if a.limite:
        rng = np.random.default_rng(0)
        itens = [itens[i] for i in sorted(rng.choice(len(itens), a.limite, replace=False))]
    nome = "csi_T100_teste.npz" if a.limite else "csi_T100.npz"
    os.makedirs(CACHE_DIR, exist_ok=True)
    saida = os.path.join(CACHE_DIR, nome)
    print(f"Execucoes a processar: {len(itens)} | processos: {a.procs} | saida: {saida}",
          flush=True)

    ok, falhas = [], []
    t0 = time.time()
    with Pool(a.procs, initializer=silencia) as pool:
        for k, r in enumerate(pool.imap(processa, itens, chunksize=4), 1):
            if r[1] is None:
                falhas.append((r[0], r[2]))
            else:
                ok.append(r)
            if k % 100 == 0 or k == len(itens):
                dt = time.time() - t0
                resta = dt / k * (len(itens) - k)
                print(f"  {k}/{len(itens)} | {dt / 60:.1f} min | faltam ~{resta / 60:.1f} min",
                      flush=True)

    np.savez(saida,
             chaves=np.array([r[0] for r in ok]),
             x_inteiro=np.stack([r[1] for r in ok]),
             x_seg=np.stack([r[2] for r in ok]),
             ini_s=np.array([r[3] for r in ok]),
             fim_s=np.array([r[4] for r in ok]),
             dur_s=np.array([r[5] for r in ok]))
    tam = os.path.getsize(saida) / 1e6
    print(f"\nSalvo: {saida} ({tam:.0f} MB) | {len(ok)} execucoes ok | {len(falhas)} falhas")
    for c, m in falhas:
        print(f"  falha: {c} ({m})")
    dur = np.array([r[5] for r in ok])
    seg = np.array([r[4] - r[3] for r in ok])
    print(f"Duracao do arquivo: mediana {np.median(dur):.2f} s | "
          f"trecho segmentado: mediana {np.median(seg):.2f} s "
          f"({100 * np.median(seg / dur):.0f}% do arquivo)")
    print(f"Tempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()