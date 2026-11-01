"""Prepara a marcacao MANUAL do inicio e do fim do gesto (referencia da tarefa c).

Sorteia 30 execucoes (5 por gesto, usuarios/posicoes/orientacoes variados, semente
fixa) e gera, para cada uma, uma figura em resultados/figuras/marcacao/ com:
  (1) atividade da diferenca de fase e da amplitude (media dos 6 receptores);
  (2) diferenca de fase filtrada do receptor mais "movimentado";
  (3) amplitude filtrada (sem a media) do mesmo receptor.
Linhas de grade a cada 0,05 s para facilitar a leitura do tempo.

Tambem cria a planilha resultados/metricas/marcacoes_manuais.csv, com as colunas
ini_s e fim_s vazias, para voce preencher olhando as figuras.
Se a planilha ja existir, ela NAO e sobrescrita (protege as suas marcacoes).

IMPORTANTE: faca as marcacoes ANTES de rodar o algoritmo de segmentacao, para que
a referencia nao seja influenciada pelo resultado do algoritmo.

Uso (da raiz do projeto):
  python codigo/gera_marcacao.py
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from compara_csi_bvp import caminho_csi, carregar_csi, GESTOS, FS
from explora_csi import hampel, passa_baixas, dif_fase, janela_std

FIG_DIR = "resultados/figuras/marcacao"
CSV_MARC = "resultados/metricas/marcacoes_manuais.csv"
USUARIOS = ["user3", "user7", "user8", "user9"]
N_POR_GESTO = 5
SEED = 2026


def completa(u, g, p, o, r):
    """True se a execucao tem os 6 receptores com arquivo nao vazio."""
    for rx in range(1, 7):
        c = caminho_csi(u, g, p, o, r, rx)
        if not os.path.exists(c) or os.path.getsize(c) == 0:
            return False
    return True


def escolher_execucoes():
    rng = np.random.default_rng(SEED)
    escolhidas = []
    for g in range(1, 7):
        cands = [(u, g, p, o, r) for u in USUARIOS for p in range(1, 6)
                 for o in range(1, 6) for r in range(1, 6) if completa(u, g, p, o, r)]
        idx = rng.choice(len(cands), N_POR_GESTO, replace=False)
        escolhidas += [cands[i] for i in sorted(idx)]
    return escolhidas


def processar(u, g, p, o, r):
    sinais = []
    for rx in range(1, 7):
        csi = carregar_csi(caminho_csi(u, g, p, o, r, rx))
        if csi is not None:
            amp = passa_baixas(hampel(np.abs(csi))[0])          # (n, 30, 3)
            fas = passa_baixas(hampel(dif_fase(csi))[0])        # (n, 30)
            sinais.append((rx, amp, fas))
    n = min(len(s[1]) for s in sinais)
    ats_a, ats_f, contraste = [], [], []
    for rx, amp, fas in sinais:
        aa, af = janela_std(amp[:n]), janela_std(fas[:n])
        ats_a.append(aa / max(np.median(aa), 1e-9))
        af_n = af / max(np.median(af), 1e-9)
        ats_f.append(af_n)
        contraste.append(np.percentile(af_n, 95))
    k = int(np.argmax(contraste))                            # receptor mais movimentado
    rx_k, amp_k, fas_k = sinais[k]
    return (np.arange(n) / FS, np.mean(ats_a, axis=0), np.mean(ats_f, axis=0),
            rx_k, amp_k[:n, :, 0], fas_k[:n])


def figura(chave, g, t, at_a, at_f, rx, amp, fas):
    dur = t[-1]
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    ax[0].plot(t, at_f, color="tab:orange", lw=1.1, label="dif. fase")
    ax[0].plot(t, at_a, color="tab:blue", lw=0.9, label="amplitude")
    ax[0].axhline(1, color="0.6", lw=0.6, ls="--")
    ax[0].set_ylabel("Atividade / mediana")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title(f"{chave} ({GESTOS[g]}) | duracao {dur:.2f} s")
    ext = [0, dur, 0, 29]
    lim = np.percentile(np.abs(fas), 99)
    ax[1].imshow(fas.T, aspect="auto", origin="lower", extent=ext,
                 cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[1].set_title(f"Diferenca de fase filtrada (r{rx}, Rx0-Rx1)")
    a = amp - amp.mean(axis=0, keepdims=True)
    lim = np.percentile(np.abs(a), 99)
    ax[2].imshow(a.T, aspect="auto", origin="lower", extent=ext,
                 cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[2].set_title(f"Amplitude filtrada, sem a media (r{rx}, antena 0)")
    ax[2].set_xlabel("Tempo (s)")
    for e in ax:
        e.xaxis.set_major_locator(MultipleLocator(0.1))
        e.xaxis.set_minor_locator(MultipleLocator(0.05))
        e.grid(which="major", axis="x", color="k", alpha=0.35, lw=0.6)
        e.grid(which="minor", axis="x", color="k", alpha=0.15, lw=0.4)
        e.set_xlim(0, dur)
    for e in (ax[1], ax[2]):
        e.set_ylabel("Subportadora")
    plt.tight_layout()
    caminho = os.path.join(FIG_DIR, f"{chave}.png")
    plt.savefig(caminho, dpi=110)
    plt.close(fig)
    return dur


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CSV_MARC), exist_ok=True)
    escolhidas = escolher_execucoes()
    linhas = []
    for (u, g, p, o, r) in escolhidas:
        chave = f"{u}-{g}-{p}-{o}-{r}"
        t, at_a, at_f, rx, amp, fas = processar(u, g, p, o, r)
        dur = figura(chave, g, t, at_a, at_f, rx, amp, fas)
        linhas.append({"chave": chave, "gesto": GESTOS[g], "duracao_s": f"{dur:.2f}",
                       "ini_s": "", "fim_s": "", "obs": ""})
        print(f"  {chave:16s} {GESTOS[g]:16s} {dur:.2f} s  (receptor mostrado: r{rx})")
    if os.path.exists(CSV_MARC):
        print(f"\nA planilha {CSV_MARC} ja existe e NAO foi alterada.")
    else:
        with open(CSV_MARC, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
            w.writeheader()
            w.writerows(linhas)
        print(f"\nPlanilha criada: {CSV_MARC}")
    print(f"Figuras em: {FIG_DIR}/ ({len(linhas)} execucoes)")


if __name__ == "__main__":
    main()