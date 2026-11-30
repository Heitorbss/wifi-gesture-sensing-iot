"""Resume resultados/metricas/resultados.csv (apenas leitura).

Para cada configuracao (cenario, modelo, modo, norm, epocas) mostra:
  - numero de rodadas, acuracia de teste media e desvio, F1 macro medio;
  - a media por fold (usuario, posicao ou orientacao).
Tambem salva tudo em resultados/metricas/resumo_resultados.txt.

Uso (da raiz do projeto):
  python codigo/resumo_resultados.py
"""
import csv
from collections import defaultdict
from statistics import mean, pstdev

CSV_PATH = "resultados/metricas/resultados.csv"
SAIDA = "resultados/metricas/resumo_resultados.txt"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    with open(CSV_PATH, newline="") as f:
        linhas = list(csv.DictReader(f))
    print(f"Linhas no CSV: {len(linhas)}")
    print(f"Colunas: {list(linhas[0].keys())}\n")

    grupos = defaultdict(list)
    for l in linhas:
        chave = (l.get("cenario"), l.get("modelo"), l.get("modo"),
                 l.get("norm"), l.get("epocas"))
        grupos[chave].append(l)

    saida = []
    for chave in sorted(grupos, key=lambda k: tuple(str(x) for x in k)):
        g = grupos[chave]
        accs = [num(l.get("acc_teste")) for l in g if num(l.get("acc_teste")) is not None]
        f1s = [num(l.get("f1_macro")) for l in g if num(l.get("f1_macro")) is not None]
        if not accs:
            continue
        cen, mod, modo, norm, ep = chave
        txt = (f"{cen:5s} | {mod:22s} | {modo:14s} | {norm:7s} | ep {ep:>3s} | "
               f"{len(accs):2d} rodadas | acc {100 * mean(accs):5.1f} +- "
               f"{100 * pstdev(accs):4.1f} | F1 {mean(f1s) if f1s else float('nan'):.3f}")
        por_fold = defaultdict(list)
        for l in g:
            if num(l.get("acc_teste")) is not None:
                por_fold[l.get("fold")].append(num(l.get("acc_teste")))
        if len(por_fold) > 1:
            folds = "  ".join(f"{fd}: {100 * mean(v):.1f}"
                              for fd, v in sorted(por_fold.items(), key=lambda x: str(x[0])))
            txt += f"\n        folds -> {folds}"
        saida.append(txt)

    texto = "\n".join(saida)
    print(texto)
    with open(SAIDA, "w") as f:
        f.write(texto + "\n")
    print(f"\nResumo salvo em {SAIDA}")


if __name__ == "__main__":
    main()