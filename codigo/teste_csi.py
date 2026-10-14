import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csiread

FILE_PATH = "dados/csi_bruto/20181211/user3/user3-1-1-1-1-r1.dat"
DATA_DIR = "dados/csi_bruto/20181211"
FS = 1000  # taxa de pacotes do Widar 3.0 (pacotes/s)

os.makedirs("resultados", exist_ok=True)

def inventario(data_dir):
    """Decodifica os nomes: userX-gesto-posicao-orientacao-repeticao-rN.dat"""
    arquivos = glob.glob(os.path.join(data_dir, "**", "*.dat"), recursive=True)
    vazios = [f for f in arquivos if os.path.getsize(f) == 0]
    validos = [f for f in arquivos if os.path.getsize(f) > 0]
    print(f"\n[Inventário] {len(arquivos)} arquivos em {data_dir}")
    print(f"  Vazios (ignorados): {len(vazios)}")
    for f in vazios:
        print(f"    - {os.path.basename(f)}")

    campos = ["user", "gesto", "posição", "orientação", "repetição", "receptor"]
    partes = []
    for f in validos:
        p = os.path.basename(f)[:-4].split("-")
        if len(p) == 6:
            partes.append(p)
    for i, nome in enumerate(campos):
        print(f"  {nome:11s}: {sorted(set(p[i] for p in partes))}")

def carregar_csi(path):
    csidata = csiread.Intel(path)
    csidata.read()
    csi = csidata.get_scaled_csi()  # (pacotes, subportadoras, Rx, Tx)
    return csi

def main():
    if not os.path.exists(FILE_PATH):
        print(f"Erro: arquivo não encontrado em {FILE_PATH}")
        return

    inventario(DATA_DIR)

    csi = carregar_csi(FILE_PATH)
    n_pkt, n_sub, n_rx, n_tx = csi.shape
    print(f"\nFormato: {csi.shape} -> (Pacotes, Subportadoras, Rx, Tx)")
    print(f"Duração aproximada: {n_pkt / FS:.2f} s")

    # Verifica quais Tx têm sinal (o Widar usa 1 antena transmissora ativa)
    for t in range(n_tx):
        print(f"  Tx{t}: amplitude média = {np.abs(csi[..., t]).mean():.3f}")

    tx = 0
    link = csi[:, :, 0, tx]                      # Rx0, Tx0 -> (N, 30)
    amp = np.abs(link)
    fase_bruta = np.angle(link)

    # Diferença de fase entre antenas Rx: cancela offsets comuns (CFO/SFO/STO)
    dif_fase_01 = np.angle(csi[:, :, 0, tx] * np.conj(csi[:, :, 1, tx]))
    dif_fase_02 = np.angle(csi[:, :, 0, tx] * np.conj(csi[:, :, 2, tx]))

    t_seg = np.arange(n_pkt) / FS
    extent = [t_seg[0], t_seg[-1], 0, n_sub - 1]

    # ---------- Figura 1: mapas de calor ----------
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    dados = [amp, fase_bruta, dif_fase_01]
    titulos = ["Amplitude (Rx0, Tx0)", "Fase bruta (Rx0, Tx0)",
               "Diferença de fase Rx0 − Rx1"]
    rotulos = ["Amplitude", "Fase (rad)", "Fase (rad)"]
    for a, d, t, r in zip(ax, dados, titulos, rotulos):
        im = a.imshow(d.T, aspect="auto", origin="lower", cmap="jet",
                      extent=extent)
        a.set_title(t)
        a.set_xlabel("Tempo (s)")
        a.set_ylabel("Subportadora (0 a 29)")
        plt.colorbar(im, ax=a, label=r)
    plt.tight_layout()
    plt.savefig("resultados/csi_heatmaps.png", dpi=150)
    plt.close(fig)

    # ---------- Figura 2: séries temporais ----------
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(t_seg, amp.mean(axis=1))
    ax[0].set_ylabel("Amplitude média")
    ax[0].set_title("Amplitude média das 30 subportadoras")

    sc = n_sub // 2  # subportadora central, só para ilustrar
    ax[1].plot(t_seg, fase_bruta[:, sc], lw=0.8)
    ax[1].set_ylabel("Fase (rad)")
    ax[1].set_title(f"Fase bruta, subportadora {sc} (ruidosa)")

    ax[2].plot(t_seg, dif_fase_01[:, sc], lw=0.8, label="Rx0−Rx1")
    ax[2].plot(t_seg, dif_fase_02[:, sc], lw=0.8, label="Rx0−Rx2")
    ax[2].set_ylabel("Fase (rad)")
    ax[2].set_xlabel("Tempo (s)")
    ax[2].set_title(f"Diferença de fase entre antenas, subportadora {sc}")
    ax[2].legend()
    plt.tight_layout()
    plt.savefig("resultados/csi_series_temporais.png", dpi=150)
    plt.close(fig)

    print("\nGráficos salvos em resultados/: csi_heatmaps.png e csi_series_temporais.png")

if __name__ == "__main__":
    main()