import os
import glob
import collections

DATA_DIR = "dados/csi_bruto/20181211"

GESTOS = {
    "1": "Push&Pull", "2": "Sweep", "3": "Clap",
    "4": "Slide", "5": "Draw-O(H)", "6": "Draw-Zigzag(H)",
}
# Tabelas do README do Widar 3.0 (Tx em (0,0))
POSICOES = {
    "1": (1.365, 0.455), "2": (0.455, 0.455), "3": (0.455, 1.365),
    "4": (1.365, 1.365), "5": (0.91, 0.91), "6": (2.275, 1.365),
    "7": (2.275, 2.275), "8": (1.365, 2.275),
}
ORIENTACOES = {"1": -90, "2": -45, "3": 0, "4": 45, "5": 90}


def listar(data_dir=DATA_DIR):
    """Retorna amostras: {(user,gesto,pos,ori,rep): {rx: caminho}} e vazios."""
    amostras = collections.defaultdict(dict)
    vazios = []
    for f in glob.glob(os.path.join(data_dir, "**", "*.dat"), recursive=True):
        if os.path.getsize(f) == 0:
            vazios.append(f)
            continue
        p = os.path.basename(f)[:-4].split("-")
        if len(p) != 6:
            continue
        user, g, pos, ori, rep, rx = p
        amostras[(user, g, pos, ori, rep)][rx] = f
    return amostras, vazios


def main():
    amostras, vazios = listar()
    print(f"Amostras (gesto executado): {len(amostras)}")
    print(f"Arquivos vazios ignorados: {len(vazios)}")
    for v in vazios:
        print("  -", os.path.basename(v))

    # receptores por amostra
    cont_rx = collections.Counter(len(v) for v in amostras.values())
    print("\nReceptores disponíveis por amostra:", dict(sorted(cont_rx.items())))
    incompletas = [k for k, v in amostras.items() if len(v) < 6]
    print(f"Amostras com menos de 6 receptores: {len(incompletas)}")

    # usuário x gesto
    print("\nAmostras por usuário x gesto:")
    users = sorted({k[0] for k in amostras})
    print(f"{'':10s}" + "".join(f"{GESTOS.get(g, g):>16s}" for g in sorted(GESTOS)))
    for u in users:
        linha = f"{u:10s}"
        for g in sorted(GESTOS):
            n = sum(1 for k in amostras if k[0] == u and k[1] == g)
            linha += f"{n:16d}"
        print(linha)

    # posições, orientações e repetições
    print("\nPosições:", sorted({k[2] for k in amostras}))
    print("Orientações:", sorted({k[3] for k in amostras}))
    print("Repetições:", sorted({k[4] for k in amostras}, key=int))
    ids_fora = sorted({k[1] for k in amostras} - set(GESTOS))
    if ids_fora:
        print("ATENÇÃO: IDs de gesto fora da tabela:", ids_fora)


if __name__ == "__main__":
    main()
