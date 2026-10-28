"""Confere a normalizacao temporal do Widar (modo "widar") antes de treinar.

1) Distribuicao da duracao dos gestos (quadros T) no dataset: justifica t0.
2) Para dois Push&Pull (o mais curto e o mais longo), compara pad, resample e widar:
   - velocidade media (ponderada pela energia) antes e depois;
     no modo widar ela deve ser multiplicada por ~ T/t0;
   - figura com 6 quadros de cada versao:
     resultados/figuras/confere_widar.png

Uso (da raiz do projeto):
  python codigo/confere_widar.py
"""
import os
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataset_bvp import (indexar, reamostra_tempo, normaliza_tempo_widar,
                         T_FIXO, T_REF_WIDAR)

FIG = "resultados/figuras/confere_widar.png"
V = (np.arange(20) - 9.5) * 0.2          # centros das celulas (m/s), suposicao
VX, VY = np.meshgrid(V, V, indexing="ij")
VMOD = np.sqrt(VX ** 2 + VY ** 2)


def ler(path):
    return sio.loadmat(path)["velocity_spectrum_ro"].astype(np.float32)


def vel_media(m):
    """Velocidade media ponderada pela energia, nos quadros com energia."""
    e = m.sum(axis=(0, 1))
    ok = e > 0
    v = (m * VMOD[:, :, None]).sum(axis=(0, 1))
    return float((v[ok] / e[ok]).mean())


def main():
    itens = indexar()
    Ts = np.array([ler(it["path"]).shape[2] for it in itens])
    p = np.percentile(Ts, [0, 10, 50, 90, 100])
    print(f"Duracao dos gestos (quadros) em {len(Ts)} amostras:")
    print(f"  min {p[0]:.0f} | 10% {p[1]:.0f} | mediana {p[2]:.0f} | 90% {p[3]:.0f} | max {p[4]:.0f}")
    print(f"  t0 usado: {T_REF_WIDAR} quadros ({T_REF_WIDAR * 0.1:.1f} s)")
    fat = Ts / T_REF_WIDAR
    print(f"  fator de velocidade T/t0: de {fat.min():.2f} a {fat.max():.2f} "
          f"(80% entre {np.percentile(fat, 10):.2f} e {np.percentile(fat, 90):.2f})")

    pp = [(it, T) for it, T in zip(itens, Ts) if it["gesto"] == 0]
    curto = min(pp, key=lambda x: x[1])
    longo = max(pp, key=lambda x: x[1])

    fig, ax = plt.subplots(6, 6, figsize=(12, 12))
    for bloco, (it, T) in enumerate([curto, longo]):
        m = ler(it["path"])
        nome = os.path.basename(it["path"]).split("-")[:5]
        nome = "-".join(nome)
        pad = np.pad(m, ((0, 0), (0, 0), (0, max(T_FIXO - T, 0))))[:, :, :T_FIXO]
        res = reamostra_tempo(m, T_FIXO)
        wid = normaliza_tempo_widar(m, T_FIXO)
        print(f"\n{nome}: T = {T} quadros ({T * 0.1:.1f} s), fator T/t0 = {T / T_REF_WIDAR:.2f}")
        print(f"  velocidade media original : {vel_media(m):.3f} m/s")
        print(f"  velocidade media resample : {vel_media(res):.3f} m/s (deve ficar igual)")
        print(f"  velocidade media widar    : {vel_media(wid):.3f} m/s "
              f"(esperado ~ {vel_media(m) * T / T_REF_WIDAR:.3f})")
        vmax = m.max()
        for lin, (rot, x) in enumerate([("pad", pad), ("resample", res), ("widar", wid)]):
            linha = 3 * bloco + lin
            for col, q in enumerate(np.linspace(0, T_FIXO - 1, 6).astype(int)):
                e = ax[linha, col]
                e.imshow(x[:, :, q], origin="lower", vmin=0, vmax=vmax)
                e.set_xticks([]); e.set_yticks([])
                if col == 0:
                    e.set_ylabel(f"{rot}", fontsize=9)
                e.set_title(f"{nome}\nquadro {q}" if (lin == 0 and col == 0) else f"quadro {q}",
                            fontsize=7)
    plt.suptitle(f"Push&Pull mais curto (T={curto[1]}) e mais longo (T={longo[1]}): "
                 f"pad x resample x widar (t0 = {T_REF_WIDAR} quadros)", fontsize=10)
    plt.tight_layout()
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    plt.savefig(FIG, dpi=110)
    print(f"\nFigura: {FIG}")


if __name__ == "__main__":
    main()