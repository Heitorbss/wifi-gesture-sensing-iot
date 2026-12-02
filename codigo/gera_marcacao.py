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

As figuras tem barras de cores com unidade: diferenca de fase em rad e
amplitude em u.a. (unidades arbitrarias), ambas sem a media.

Uso (da raiz do projeto):
  python codigo/gera_marcacao.py                      # 30 figuras + planilha
  python codigo/gera_marcacao.py --guia user3-1-1-3-4 # so a figura-guia anotada
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
import argparse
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


def figura(chave, g, t, at_a, at_f, rx, amp, fas, guia=None, caminho=None):
    """Figura de marcacao. Se guia for um dict {ini, fim, pausa=(a, b)}, desenha
    tambem as anotacoes didaticas (inicio, fim, repouso, pausa) usadas no slide."""
    dur = t[-1]
    fig, ax = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True)
    # Coluna para a barra de cores; invisivel no painel de cima (so para alinhar o tempo)
    barras = [make_axes_locatable(e).append_axes("right", size="1.8%", pad=0.12) for e in ax]
    barras[0].axis("off")

    ax[0].plot(t, at_f, color="tab:orange", lw=1.1, label="dif. fase")
    ax[0].plot(t, at_a, color="tab:blue", lw=0.9, label="amplitude")
    ax[0].axhline(1, color="0.6", lw=0.6, ls="--")
    ax[0].set_ylabel("Atividade / mediana\n(adimensional)")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title(f"{chave} ({GESTOS[g]}) | duração {dur:.2f} s")

    ext = [0, dur, -0.5, 29.5]
    lim = np.percentile(np.abs(fas), 99)
    im = ax[1].imshow(fas.T, aspect="auto", origin="lower", extent=ext,
                      cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(im, cax=barras[1], extend="both", label="Δφ − média (rad)")
    ax[1].set_title(f"Diferença de fase filtrada (r{rx}, antenas 0 e 1)")

    a = amp - amp.mean(axis=0, keepdims=True)
    lim = np.percentile(np.abs(a), 99)
    im = ax[2].imshow(a.T, aspect="auto", origin="lower", extent=ext,
                      cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(im, cax=barras[2], extend="both", label="Amplitude − média (u.a.)")
    ax[2].set_title(f"Amplitude filtrada, sem a média (r{rx}, antena 0)")
    ax[2].set_xlabel("Tempo (s)")

    for e in ax:
        e.xaxis.set_major_locator(MultipleLocator(0.1))
        e.xaxis.set_minor_locator(MultipleLocator(0.05))
        e.grid(which="major", axis="x", color="k", alpha=0.35, lw=0.6)
        e.grid(which="minor", axis="x", color="k", alpha=0.15, lw=0.4)
        e.set_xlim(0, dur)
    for e in (ax[1], ax[2]):
        e.set_ylabel("Índice da subportadora")

    if guia is not None:
        anotar(ax, guia, dur)

    fig.text(0.5, 0.004, "Vermelho = acima da média; azul = abaixo; branco = perto da média. "
             "u.a. = unidades arbitrárias (o CSI não é calibrado). "
             "Cores saturam em ±percentil 99 (setas nas barras).",
             ha="center", fontsize=8, color="0.3")
    plt.tight_layout(rect=(0, 0.015, 1, 1))
    if caminho is None:
        caminho = os.path.join(FIG_DIR, f"{chave}.png")
    plt.savefig(caminho, dpi=110)
    plt.close(fig)
    return dur


def anotar(ax, guia, dur):
    """Anotacoes didaticas: repouso (cinza), inicio/fim (linhas), pausa (caixa)."""
    ini, fim = guia["ini"], guia["fim"]
    for e in ax:
        e.axvline(ini, color="green", lw=2)
        e.axvline(fim, color="red", lw=2)
    ax[0].axvspan(0, ini, color="0.5", alpha=0.3)
    ax[0].axvspan(fim, dur, color="0.5", alpha=0.3)
    caixa = dict(boxstyle="round", fc="lightyellow", ec="0.4", lw=0.6)
    ax[0].text(ini, 1.02, f"INÍCIO = {ini:.2f}", transform=ax[0].get_xaxis_transform(),
               ha="center", va="bottom", color="white", fontweight="bold", fontsize=9,
               bbox=dict(boxstyle="round", fc="green", ec="green"))
    ax[0].text(fim, 1.02, f"FIM = {fim:.2f}", transform=ax[0].get_xaxis_transform(),
               ha="center", va="bottom", color="white", fontweight="bold", fontsize=9,
               bbox=dict(boxstyle="round", fc="red", ec="red"))
    ax[0].text(0.01, 0.6, "① APOIO: só confirma\n(curvas acima de 1 = movimento)",
               transform=ax[0].transAxes, fontsize=7, bbox=caixa)
    ax[1].text(0.01, 0.6, "② PRINCIPAL: olhe aqui primeiro\n(listras fortes = mão se mexendo)",
               transform=ax[1].transAxes, fontsize=7, bbox=caixa)
    ax[2].text(0.01, 0.6, "③ CONFIRMAÇÃO: faixas de cor\nforte = mão se mexendo",
               transform=ax[2].transAxes, fontsize=7, bbox=caixa)
    # rotulos das fases, logo abaixo do painel de cima
    rot = [(ini / 2, "REPOUSO\n(não marca)", "k"), ((fim + dur) / 2, "REPOUSO\n(não marca)", "k")]
    if "pausa" in guia:
        pa, pb = guia["pausa"]
        rot += [((ini + pa) / 2, "empurrar", "darkgreen"), ((pb + fim) / 2, "puxar", "darkgreen")]
        for e in ax:
            e.axvspan(pa, pb, fill=False, ec="purple", ls="--", lw=1.5)
        ax[0].text((pa + pb) / 2, 0.12, "pausa entre\nempurrar e puxar\n(FAZ PARTE\ndo gesto)",
                   transform=ax[0].get_xaxis_transform(), ha="center", va="bottom",
                   fontsize=7, color="purple", fontweight="bold")
    for x, txt, cor in rot:
        ax[0].text(x, -0.13, txt, transform=ax[0].get_xaxis_transform(), ha="center",
                   va="top", fontsize=7, color=cor, fontweight="bold")


def gerar_guia(chave, ini, fim, pausa):
    """Figura-guia anotada de uma execucao (a mesma usada nos slides e no relatorio)."""
    u, g, p, o, r = chave.split("-")
    g, p, o, r = int(g), int(p), int(o), int(r)
    t, at_a, at_f, rx, amp, fas = processar(u, g, p, o, r)
    caminho = os.path.join(FIG_DIR, f"guia_{chave}.png")
    guia = {"ini": ini, "fim": fim}
    if pausa is not None:
        guia["pausa"] = tuple(pausa)
    figura(chave, g, t, at_a, at_f, rx, amp, fas, guia=guia, caminho=caminho)
    print(f"Figura-guia salva: {caminho}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guia", metavar="CHAVE",
                    help="gera so a figura-guia anotada desta execucao, ex.: user3-1-1-3-4")
    ap.add_argument("--ini", type=float, default=0.45)
    ap.add_argument("--fim", type=float, default=1.45)
    ap.add_argument("--pausa", type=float, nargs=2, default=[0.65, 0.95],
                    help="inicio e fim da pausa a destacar (ou omita com --sem-pausa)")
    ap.add_argument("--sem-pausa", action="store_true")
    a = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    if a.guia:
        gerar_guia(a.guia, a.ini, a.fim, None if a.sem_pausa else a.pausa)
        return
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