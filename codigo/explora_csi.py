"""Exploracao do CSI bruto para decidir a filtragem e a segmentacao (tarefa c).

Gera duas figuras em resultados/figuras/:

  1) csi_filtragem_<user>-<gesto>-<pos>-<ori>-<rep>-r<rx>.png
     Uma execucao, um receptor:
       (a) amplitude de uma subportadora: bruta, apos Hampel, apos Hampel + passa-baixas;
       (b) amplitude filtrada (todas as subportadoras);
       (c) diferenca de fase Rx0-Rx1 desembrulhada, sem a media, ANTES do passa-baixas;
       (d) a mesma diferenca de fase DEPOIS do passa-baixas.
     Em (c) e (d) a escala de cores e ajustada aos dados (percentis 1-99),
     corrigindo a figura anterior, que parecia uniforme.
     Cada painel de cores tem barra de cores com unidade: amplitude em u.a.
     (unidades arbitrarias, o CSI nao e calibrado) e diferenca de fase em rad.

  2) csi_atividade_P<pos>-O<ori>-R<rep>.png
     Os 6 gestos x 4 usuarios (mesma posicao, orientacao e repeticao).
     Para cada execucao, a "atividade" (desvio padrao em janela deslizante de 0,1 s)
     da amplitude e da diferenca de fase, media dos 6 receptores, relativa a mediana.
     Pergunta: ha trecho parado no inicio e no fim dos arquivos?
     Tambem imprime, para cada execucao, a atividade no inicio (10%) e no fim (10%)
     dividida pela do meio (80%). Razoes bem abaixo de 1 indicariam repouso.

Filtros (justificativa):
  - Hampel (janela de 21 pacotes, 3 desvios): troca picos isolados pela mediana local.
  - Passa-baixas Butterworth de ordem 4 em 80 Hz, aplicado com filtfilt (sem atraso).
    O Widar opera em 5,825 GHz (lambda ~ 5,15 cm) e o BVP cobre velocidades de +-2 m/s.
    A frequencia Doppler maxima e ~ 2v/lambda = 2*2/0,0515 ~ 78 Hz, entao 80 Hz preserva
    o movimento da mao e remove o ruido acima disso (a taxa e de 1000 pacotes/s).

Uso (da raiz do projeto):
  python codigo/explora_csi.py
  python codigo/explora_csi.py --gesto 3 --user user7 --ori 1 --rx 2
"""
import os
import argparse
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from compara_csi_bvp import caminho_csi, carregar_csi, GESTOS, FS, FIG_DIR, JANELA

USUARIOS = ["user3", "user7", "user8", "user9"]
HAMPEL_JANELA = 21      # pacotes (~21 ms)
HAMPEL_K = 3.0          # desvios (MAD) para considerar um ponto como pico
CORTE_HZ = 80.0         # frequencia de corte do passa-baixas
SUB_EXEMPLO = 15        # subportadora mostrada na serie temporal


def hampel(x, janela=HAMPEL_JANELA, k=HAMPEL_K):
    """Filtro de Hampel ao longo do tempo (eixo 0). Retorna (x_filtrado, fracao trocada)."""
    tam = (janela,) + (1,) * (x.ndim - 1)
    med = median_filter(x, size=tam, mode="nearest")
    mad = median_filter(np.abs(x - med), size=tam, mode="nearest")
    picos = np.abs(x - med) > k * 1.4826 * mad
    y = np.where(picos, med, x)
    return y, picos.mean()


def passa_baixas(x, corte=CORTE_HZ, fs=FS):
    b, a = butter(4, corte / (fs / 2), btype="low")
    return filtfilt(b, a, x, axis=0)


def dif_fase(csi):
    """Diferenca de fase Rx0-Rx1, desembrulhada no tempo e sem a media de cada subportadora."""
    d = np.unwrap(np.angle(csi[:, :, 0] * np.conj(csi[:, :, 1])), axis=0)
    return d - d.mean(axis=0, keepdims=True)


def janela_std(x):
    """Desvio padrao em janela deslizante de JANELA pacotes, medio sobre as colunas."""
    x = x.reshape(len(x), -1)
    m = uniform_filter1d(x, JANELA, axis=0, mode="nearest")
    m2 = uniform_filter1d(x ** 2, JANELA, axis=0, mode="nearest")
    return np.sqrt(np.maximum(m2 - m ** 2, 0)).mean(axis=1)


def escala(img):
    lim = np.percentile(np.abs(img), 99)
    return -lim, lim


def figura_filtragem(a):
    chave = f"{a.user}-{a.gesto}-{a.pos}-{a.ori}-{a.rep}"
    csi = carregar_csi(caminho_csi(a.user, a.gesto, a.pos, a.ori, a.rep, a.rx))
    if csi is None:
        print(f"CSI ausente: {chave} r{a.rx}")
        return
    t = np.arange(len(csi)) / FS
    dur = t[-1]
    amp = np.abs(csi[:, :, 0])                      # (pacotes, 30), antena 0
    amp_h, frac = hampel(amp)
    amp_f = passa_baixas(amp_h)
    dfa = dif_fase(csi)
    dfa_f = passa_baixas(hampel(dfa)[0])
    print(f"\n[Figura 1] {chave} ({GESTOS[a.gesto]}), receptor r{a.rx}: "
          f"{len(csi)} pacotes = {dur:.2f} s")
    print(f"  Hampel trocou {100 * frac:.2f}% dos pontos da amplitude")

    fig, ax = plt.subplots(4, 1, figsize=(12, 12))
    # Uma coluna para a barra de cores ao lado de cada painel. No painel (a) ela fica
    # invisivel, so para manter os 4 eixos de tempo alinhados.
    barras = [make_axes_locatable(e).append_axes("right", size="2%", pad=0.15) for e in ax]
    barras[0].axis("off")

    s = SUB_EXEMPLO
    ax[0].plot(t, amp[:, s], color="0.7", lw=0.8, label="bruta")
    ax[0].plot(t, amp_h[:, s], color="tab:blue", lw=0.8, label="Hampel")
    ax[0].plot(t, amp_f[:, s], color="tab:red", lw=1.2,
               label=f"Hampel + passa-baixas {CORTE_HZ:.0f} Hz")
    ax[0].set_title(f"(a) {chave} ({GESTOS[a.gesto]}), r{a.rx}: amplitude da "
                    f"subportadora {s} (antena 0)")
    ax[0].set_ylabel("Amplitude (u.a.)")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_xlim(0, dur)

    ext = [0, dur, -0.5, 29.5]                      # cada linha = uma subportadora (0 a 29)
    im = ax[1].imshow(amp_f.T, aspect="auto", origin="lower", extent=ext, cmap="viridis")
    fig.colorbar(im, cax=barras[1], label="Amplitude (u.a.)")
    ax[1].set_title("(b) Amplitude filtrada (antena 0), todas as subportadoras")

    vmin, vmax = escala(dfa)
    im = ax[2].imshow(dfa.T, aspect="auto", origin="lower", extent=ext,
                      cmap="RdBu_r", vmin=vmin, vmax=vmax)
    fig.colorbar(im, cax=barras[2], extend="both", label="Δφ − média (rad)")
    ax[2].set_title("(c) Diferença de fase entre as antenas 0 e 1, desembrulhada e sem a média "
                    "(antes do filtro)")

    vmin, vmax = escala(dfa_f)
    im = ax[3].imshow(dfa_f.T, aspect="auto", origin="lower", extent=ext,
                      cmap="RdBu_r", vmin=vmin, vmax=vmax)
    fig.colorbar(im, cax=barras[3], extend="both", label="Δφ − média (rad)")
    ax[3].set_title("(d) A mesma diferença de fase depois de Hampel + passa-baixas")

    for i in (1, 2, 3):
        ax[i].set_ylabel("Índice da subportadora")
    for e in ax:
        e.set_xlabel("Tempo (s)")
    fig.text(0.5, 0.003, "u.a. = unidades arbitrárias (a amplitude do CSI não é calibrada). "
             "Em (c) e (d), a escala de cores satura em ±percentil 99 (setas nas barras).",
             ha="center", fontsize=8, color="0.3")
    plt.tight_layout(rect=(0, 0.015, 1, 1))
    caminho = os.path.join(FIG_DIR, f"csi_filtragem_{chave}-r{a.rx}.png")
    plt.savefig(caminho, dpi=120)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def atividade_execucao(user, g, p, o, r):
    """Atividade media dos receptores (amplitude e diferenca de fase), cada uma
    dividida pela propria mediana. Retorna (t, at_amp, at_fase) ou None."""
    curvas_a, curvas_f = [], []
    for rx in range(1, 7):
        csi = carregar_csi(caminho_csi(user, g, p, o, r, rx))
        if csi is None:
            continue
        amp = passa_baixas(hampel(np.abs(csi))[0])
        fas = passa_baixas(hampel(dif_fase(csi))[0])
        aa, af = janela_std(amp), janela_std(fas)
        curvas_a.append(aa / max(np.median(aa), 1e-9))
        curvas_f.append(af / max(np.median(af), 1e-9))
    if not curvas_a:
        return None
    n = min(len(c) for c in curvas_a)              # receptores podem diferir em 1-2 pacotes
    at_a = np.mean([c[:n] for c in curvas_a], axis=0)
    at_f = np.mean([c[:n] for c in curvas_f], axis=0)
    return np.arange(n) / FS, at_a, at_f


def razoes(at):
    n = len(at)
    i, f = int(0.1 * n), int(0.9 * n)
    meio = max(at[i:f].mean(), 1e-9)
    return at[:i].mean() / meio, at[f:].mean() / meio


def figura_atividade(a):
    print(f"\n[Figura 2] 4 usuarios x 6 gestos | posicao {a.pos}, orientacao {a.ori}, "
          f"repeticao {a.rep}")
    print(f"{'execucao':16s} {'dur (s)':>7s} | {'amp ini/meio':>12s} {'amp fim/meio':>12s}"
          f" | {'fase ini/meio':>13s} {'fase fim/meio':>13s}")
    fig, ax = plt.subplots(4, 6, figsize=(20, 11), sharey=True)
    todas = []
    for i, user in enumerate(USUARIOS):
        for j, g in enumerate(range(1, 7)):
            res = atividade_execucao(user, g, a.pos, a.ori, a.rep)
            eixo = ax[i, j]
            if res is None:
                eixo.set_title(f"{user} {GESTOS[g]}: ausente", fontsize=8)
                continue
            t, at_a, at_f = res
            eixo.plot(t, at_a, lw=0.9, label="amplitude")
            eixo.plot(t, at_f, lw=0.9, label="dif. fase")
            eixo.axhline(1, color="0.6", lw=0.6, ls="--")
            eixo.set_title(f"{user} {GESTOS[g]}", fontsize=9)
            ra, rf = razoes(at_a), razoes(at_f)
            todas.append(ra + rf)
            print(f"{user + '-' + str(g):16s} {t[-1]:7.2f} | {ra[0]:12.2f} {ra[1]:12.2f}"
                  f" | {rf[0]:13.2f} {rf[1]:13.2f}")
    for i in range(4):
        ax[i, 0].set_ylabel("Atividade / mediana")
    for j in range(6):
        ax[3, j].set_xlabel("Tempo (s)")
    ax[0, 0].legend(fontsize=7)
    plt.tight_layout()
    caminho = os.path.join(FIG_DIR, f"csi_atividade_P{a.pos}-O{a.ori}-R{a.rep}.png")
    plt.savefig(caminho, dpi=110)
    plt.close(fig)
    if todas:
        m = np.median(np.array(todas), axis=0)
        print(f"\nMEDIANA das razoes ({len(todas)} execucoes): "
              f"amplitude ini/meio {m[0]:.2f}, fim/meio {m[1]:.2f} | "
              f"fase ini/meio {m[2]:.2f}, fim/meio {m[3]:.2f}")
        print("(razao ~1: sem repouso nas bordas; razao bem abaixo de 1: ha repouso)")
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
    figura_filtragem(a)
    figura_atividade(a)


if __name__ == "__main__":
    main()