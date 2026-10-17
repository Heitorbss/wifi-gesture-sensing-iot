"""Visualiza o CSI bruto e o BVP das MESMAS execucoes (ponto de partida da tarefa c).

Gera duas figuras em resultados/figuras/:
  1) csi_6_gestos_<user>-P<pos>-O<ori>-R<rep>-r<rx>.png
     Um exemplo de cada gesto (mesmo usuario, posicao, orientacao, repeticao),
     com amplitude e diferenca de fase de UM receptor ao longo do tempo.
     Pergunta: ha trecho parado antes e depois do gesto?
  2) csi_vs_bvp_<user>-<gesto>-<pos>-<ori>-<rep>.png
     Uma execucao: "atividade" do CSI nos 6 receptores x energia do BVP
     por quadro, no mesmo eixo de tempo, e alguns quadros do BVP.
     Pergunta: o movimento no CSI coincide com a energia no BVP?

Uso (da raiz do projeto):
  python codigo/compara_csi_bvp.py
  python codigo/compara_csi_bvp.py --user user7 --gesto 3 --pos 2 --ori 3 --rep 1 --rx 2

O tempo do CSI e aproximado por (indice do pacote) / 1000 Hz.
"""
import os
import glob
import argparse
import numpy as np
import scipy.io as sio
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csiread

CSI_DIR = "dados/csi_bruto/20181211"
BVP_DIR = "dados/bvp_oficial/BVP/20181211-VS/6-link"
FIG_DIR = "resultados/figuras"
FS = 1000          # pacotes por segundo (aproximado)
DT_BVP = 0.1       # segundos por quadro do BVP
JANELA = 100       # pacotes (0,1 s) na janela deslizante da "atividade"
GESTOS = {1: "Push&Pull", 2: "Sweep", 3: "Clap",
          4: "Slide", 5: "Draw-O(H)", 6: "Draw-Zigzag(H)"}


def caminho_csi(user, g, p, o, r, rx):
    return f"{CSI_DIR}/{user}/{user}-{g}-{p}-{o}-{r}-r{rx}.dat"


def carregar_csi(path):
    """Retorna o CSI complexo (pacotes, 30, 3) da antena transmissora 0,
    ou None se o arquivo nao existir ou estiver vazio."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    dados = csiread.Intel(path)
    dados.read()
    csi = dados.get_scaled_csi()          # (pacotes, 30, 3 Rx, 2 Tx)
    return np.nan_to_num(csi[:, :, :, 0])


def carregar_bvp(user, g, p, o, r):
    """Retorna (caminho, BVP (20, 20, T)) ou (None, None)."""
    prefixo = f"{BVP_DIR}/{user}/{user}-{g}-{p}-{o}-{r}"
    candidatos = glob.glob(prefixo + "-*.mat") + glob.glob(prefixo + ".mat")
    candidatos = [c for c in candidatos if os.path.getsize(c) > 0]
    if not candidatos:
        return None, None
    m = sio.loadmat(candidatos[0])["velocity_spectrum_ro"].astype(np.float32)
    return candidatos[0], m


def atividade(csi):
    """Desvio padrao da amplitude numa janela deslizante de 0,1 s,
    medio sobre subportadoras e antenas. Sobe quando ha movimento."""
    amp = np.abs(csi).reshape(len(csi), -1)            # (pacotes, 90)
    media = uniform_filter1d(amp, JANELA, axis=0, mode="nearest")
    media2 = uniform_filter1d(amp ** 2, JANELA, axis=0, mode="nearest")
    return np.sqrt(np.maximum(media2 - media ** 2, 0)).mean(axis=1)


def figura_6_gestos(a):
    fig, ax = plt.subplots(6, 2, figsize=(13, 15))
    print(f"\n[Figura 1] {a.user}, posicao {a.pos}, orientacao {a.ori}, "
          f"repeticao {a.rep}, receptor r{a.rx}")
    print(f"{'gesto':16s} {'pacotes':>8s} {'CSI (s)':>8s} "
          f"{'quadros BVP':>12s} {'BVP (s)':>8s}")
    for i, g in enumerate(range(1, 7)):
        csi = carregar_csi(caminho_csi(a.user, g, a.pos, a.ori, a.rep, a.rx))
        _, bvp = carregar_bvp(a.user, g, a.pos, a.ori, a.rep)
        nome = GESTOS[g]
        if csi is None:
            print(f"{nome:16s} CSI ausente ou vazio")
            ax[i, 0].set_title(f"{nome}: CSI ausente")
            continue
        n = len(csi)
        dur = n / FS
        T = bvp.shape[2] if bvp is not None else 0
        print(f"{nome:16s} {n:8d} {dur:8.2f} {T:12d} {T * DT_BVP:8.2f}")
        ext = [0, dur, 0, 29]
        amp = np.abs(csi[:, :, 0])                         # antena 0
        dfase = np.angle(csi[:, :, 0] * np.conj(csi[:, :, 1]))  # Rx0 - Rx1
        ax[i, 0].imshow(amp.T, aspect="auto", origin="lower", extent=ext)
        ax[i, 0].set_title(f"{nome}: amplitude (antena 0)")
        ax[i, 1].imshow(dfase.T, aspect="auto", origin="lower", extent=ext,
                        cmap="twilight", vmin=-np.pi, vmax=np.pi)
        ax[i, 1].set_title(f"{nome}: diferenca de fase (Rx0-Rx1)")
        for j in range(2):
            ax[i, j].set_ylabel("Subportadora")
    for j in range(2):
        ax[5, j].set_xlabel("Tempo (s)")
    plt.tight_layout()
    nome_arq = (f"csi_6_gestos_{a.user}-P{a.pos}-O{a.ori}-R{a.rep}"
                f"-r{a.rx}.png")
    caminho = os.path.join(FIG_DIR, nome_arq)
    plt.savefig(caminho, dpi=120)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def figura_csi_vs_bvp(a):
    chave = f"{a.user}-{a.gesto}-{a.pos}-{a.ori}-{a.rep}"
    print(f"\n[Figura 2] execucao {chave} ({GESTOS[a.gesto]})")
    caminho_bvp, bvp = carregar_bvp(a.user, a.gesto, a.pos, a.ori, a.rep)
    if bvp is None:
        print("  BVP ausente para esta execucao; figura 2 nao gerada.")
        return
    T = bvp.shape[2]
    print(f"  BVP: {os.path.basename(caminho_bvp)} | {T} quadros "
          f"= {T * DT_BVP:.2f} s")

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 8, height_ratios=[1.2, 1, 0.9])
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, :], sharex=ax1)

    dur_max = T * DT_BVP
    for rx in range(1, 7):
        csi = carregar_csi(caminho_csi(a.user, a.gesto, a.pos, a.ori, a.rep, rx))
        if csi is None:
            print(f"  r{rx}: CSI ausente ou vazio")
            continue
        at = atividade(csi)
        at = at / max(at.max(), 1e-9)                      # 0 a 1, so a forma
        t = np.arange(len(at)) / FS
        dur_max = max(dur_max, t[-1])
        ax1.plot(t, at, lw=0.9, label=f"r{rx}")
        print(f"  r{rx}: {len(csi)} pacotes = {len(csi) / FS:.2f} s")
    ax1.set_ylabel("Atividade do CSI\n(normalizada)")
    ax1.set_title(f"{chave} ({GESTOS[a.gesto]}): CSI dos 6 receptores x BVP")
    ax1.legend(ncol=6, fontsize=8, loc="upper right")

    energia = bvp.sum(axis=(0, 1))
    t_bvp = (np.arange(T) + 0.5) * DT_BVP
    ax2.bar(t_bvp, energia, width=DT_BVP * 0.9, color="tab:gray")
    ax2.set_ylabel("Energia do BVP\npor quadro")
    ax2.set_xlabel("Tempo (s)")
    ax2.set_xlim(0, dur_max)

    idx = np.unique(np.linspace(0, T - 1, min(8, T)).astype(int))
    vmax = bvp.max()
    for k, q in enumerate(idx):
        axq = fig.add_subplot(gs[2, k])
        axq.imshow(bvp[:, :, q], origin="lower", vmin=0, vmax=vmax)
        axq.set_title(f"t={q * DT_BVP:.1f}s", fontsize=8)
        axq.set_xticks([])
        axq.set_yticks([])
    plt.tight_layout()
    caminho = os.path.join(FIG_DIR, f"csi_vs_bvp_{chave}.png")
    plt.savefig(caminho, dpi=120)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="user3")
    ap.add_argument("--gesto", type=int, default=1, choices=range(1, 7))
    ap.add_argument("--pos", type=int, default=1)
    ap.add_argument("--ori", type=int, default=3)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--rx", type=int, default=1, choices=range(1, 7))
    a = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    figura_6_gestos(a)
    figura_csi_vs_bvp(a)


if __name__ == "__main__":
    main()