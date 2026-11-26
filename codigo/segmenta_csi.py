"""Segmentacao automatica do gesto no CSI (tarefa c) e avaliacao contra as
marcacoes manuais (resultados/metricas/marcacoes_manuais.csv).

Algoritmo (por execucao):
  1. curva de atividade = desvio padrao em janela deslizante de 0,1 s
     (Hampel + passa-baixas 80 Hz), media dos 6 receptores, cada receptor
     dividido pela propria mediana (funcao atividade_execucao de explora_csi.py);
  2. limiar = alfa x mediana da curva;
  3. trechos acima do limiar com duracao >= PERSIST_S sao "movimento";
  4. inicio = comeco do primeiro trecho; fim = final do ultimo;
     se nenhum trecho passar, usa o arquivo inteiro.

Avaliacao:
  - erro de inicio e de fim (segundos) e IoU entre os intervalos;
  - referencia trivial: arquivo inteiro (0, duracao);
  - alfa escolhido por validacao cruzada em 2 partes (escolhe numa metade,
    mede na outra), para nao escolher alfa olhando o proprio resultado;
  - sinais comparados: diferenca de fase ("fase") e amplitude ("amp").

Regras de leitura do CSV:
  - a execucao de exemplo (EXEMPLO) fica de fora;
  - fim marcado maior que a duracao e cortado para a duracao;
  - linhas sem a coluna obs sao aceitas.

Saidas:
  resultados/metricas/segmentacao_por_execucao.csv
  resultados/figuras/segmentacao_<sinal>.png

Uso (da raiz do projeto):
  python codigo/segmenta_csi.py
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from explora_csi import atividade_execucao
from compara_csi_bvp import FS, FIG_DIR

CSV_MARC = "resultados/metricas/marcacoes_manuais.csv"
CSV_SAIDA = "resultados/metricas/segmentacao_por_execucao.csv"
EXEMPLO = "user3-1-1-3-4"
PERSIST_S = 0.1                                   # duracao minima de um trecho
ALFAS = np.round(np.arange(0.5, 2.01, 0.1), 2)    # limiares testados
SEED = 2026


def ler_marcacoes():
    itens = []
    with open(CSV_MARC, newline="") as f:
        leitor = csv.reader(f)
        next(leitor)                              # cabecalho
        for lin in leitor:
            if not lin or not lin[0].strip():
                continue
            chave = lin[0].strip()
            if chave == EXEMPLO:
                continue
            dur, ini, fim = float(lin[2]), float(lin[3]), float(lin[4])
            obs = lin[5].strip() if len(lin) > 5 else ""
            itens.append({"chave": chave, "gesto": lin[1].strip(), "dur": dur,
                          "ini": max(0.0, ini), "fim": min(fim, dur), "obs": obs})
    return itens


def segmenta(at, alfa):
    """Retorna (ini_s, fim_s) a partir da curva de atividade."""
    n = len(at)
    acima = at >= alfa * np.median(at)
    d = np.diff(np.concatenate([[0], acima.astype(int), [0]]))
    comecos, finais = np.where(d == 1)[0], np.where(d == -1)[0]
    minimo = int(PERSIST_S * FS)
    validos = [(c, f) for c, f in zip(comecos, finais) if f - c >= minimo]
    if not validos:
        return 0.0, (n - 1) / FS
    return validos[0][0] / FS, (validos[-1][1] - 1) / FS


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    uniao = max(a[1], b[1]) - min(a[0], b[0])
    return inter / uniao if uniao > 0 else 0.0


def avalia(itens, curvas, alfa):
    """Erros absolutos medios de inicio e fim, e IoU medio, para um alfa."""
    e_ini, e_fim, ious = [], [], []
    for it in itens:
        ini, fim = segmenta(curvas[it["chave"]], alfa)
        e_ini.append(abs(ini - it["ini"]))
        e_fim.append(abs(fim - it["fim"]))
        ious.append(iou((ini, fim), (it["ini"], it["fim"])))
    return np.mean(e_ini), np.mean(e_fim), np.mean(ious)


def custo(itens, curvas, alfa):
    e_i, e_f, _ = avalia(itens, curvas, alfa)
    return (e_i + e_f) / 2


def validacao_cruzada(itens, curvas):
    """2 partes: escolhe alfa numa metade, mede na outra. Retorna
    (alfas escolhidos, previsoes fora da amostra {chave: (ini, fim)})."""
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(itens))
    metades = [idx[: len(idx) // 2], idx[len(idx) // 2:]]
    escolhidos, prev = [], {}
    for k in range(2):
        treino = [itens[i] for i in metades[1 - k]]
        teste = [itens[i] for i in metades[k]]
        melhor = min(ALFAS, key=lambda a: custo(treino, curvas, a))
        escolhidos.append(float(melhor))
        for it in teste:
            prev[it["chave"]] = segmenta(curvas[it["chave"]], melhor)
    return escolhidos, prev


def resumo(nome, itens, prev):
    e_ini = np.array([prev[it["chave"]][0] - it["ini"] for it in itens])
    e_fim = np.array([prev[it["chave"]][1] - it["fim"] for it in itens])
    ious = np.array([iou(prev[it["chave"]], (it["ini"], it["fim"])) for it in itens])
    print(f"  {nome:28s} | inicio: erro medio {np.abs(e_ini).mean():.3f} s "
          f"(mediana {np.median(np.abs(e_ini)):.3f}, vies {e_ini.mean():+.3f}) | "
          f"fim: erro medio {np.abs(e_fim).mean():.3f} s "
          f"(mediana {np.median(np.abs(e_fim)):.3f}, vies {e_fim.mean():+.3f}) | "
          f"IoU medio {ious.mean():.3f}")
    return e_ini, e_fim, ious


def figura(itens, curvas, prev, sinal, alfas_cv):
    n = len(itens)
    cols = 5
    linhas = int(np.ceil(n / cols))
    fig, ax = plt.subplots(linhas, cols, figsize=(20, 3 * linhas), squeeze=False)
    for k, it in enumerate(itens):
        a = ax[k // cols, k % cols]
        at = curvas[it["chave"]]
        t = np.arange(len(at)) / FS
        a.plot(t, at, color="tab:orange" if sinal == "fase" else "tab:blue", lw=0.9)
        a.axvspan(it["ini"], it["fim"], color="green", alpha=0.15, label="manual")
        ini, fim = prev[it["chave"]]
        a.axvline(ini, color="k", ls="--", lw=1.2, label="automatico")
        a.axvline(fim, color="k", ls="--", lw=1.2)
        a.set_title(f"{it['chave']} ({it['gesto']})", fontsize=8)
        a.tick_params(labelsize=7)
    for k in range(n, linhas * cols):
        ax[k // cols, k % cols].axis("off")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle(f"Segmentacao automatica ({sinal}) x marcacao manual (verde) | "
                 f"alfas escolhidos na validacao cruzada: {alfas_cv}", fontsize=11)
    plt.tight_layout()
    caminho = os.path.join(FIG_DIR, f"segmentacao_{sinal}.png")
    plt.savefig(caminho, dpi=100)
    plt.close(fig)
    print(f"  Figura salva: {caminho}")


def main():
    itens = ler_marcacoes()
    print(f"Marcacoes usadas na avaliacao: {len(itens)} (exemplo {EXEMPLO} excluido)")
    print("Calculando curvas de atividade (6 receptores por execucao)...")
    curvas = {"fase": {}, "amp": {}}
    for it in itens:
        user, g, p, o, r = it["chave"].split("-")
        res = atividade_execucao(user, int(g), int(p), int(o), int(r))
        if res is None:
            raise RuntimeError(f"CSI ausente para {it['chave']}")
        _, at_a, at_f = res
        curvas["fase"][it["chave"]] = at_f
        curvas["amp"][it["chave"]] = at_a

    linhas_csv = {it["chave"]: dict(it) for it in itens}
    print("\n=== Referencia trivial: arquivo inteiro ===")
    prev_triv = {it["chave"]: (0.0, it["dur"]) for it in itens}
    resumo("arquivo inteiro", itens, prev_triv)

    for sinal in ("fase", "amp"):
        c = curvas[sinal]
        print(f"\n=== Sinal: {sinal} ===")
        print("  Varredura de alfa nas 29 marcacoes (so para visualizar; "
              "NAO e o resultado final):")
        for a in ALFAS:
            e_i, e_f, m_iou = avalia(itens, c, a)
            print(f"    alfa {a:.1f}: erro inicio {e_i:.3f} s | erro fim {e_f:.3f} s "
                  f"| IoU {m_iou:.3f}")
        alfas_cv, prev = validacao_cruzada(itens, c)
        print(f"  Alfas escolhidos na validacao cruzada (metade 1, metade 2): {alfas_cv}")
        print("  RESULTADO (fora da amostra):")
        e_ini, e_fim, ious = resumo(f"automatico ({sinal})", itens, prev)
        for k, it in enumerate(itens):
            linhas_csv[it["chave"]][f"ini_{sinal}"] = round(prev[it["chave"]][0], 3)
            linhas_csv[it["chave"]][f"fim_{sinal}"] = round(prev[it["chave"]][1], 3)
            linhas_csv[it["chave"]][f"iou_{sinal}"] = round(float(ious[k]), 3)
        figura(itens, c, prev, sinal, alfas_cv)

    campos = ["chave", "gesto", "dur", "ini", "fim", "obs",
              "ini_fase", "fim_fase", "iou_fase", "ini_amp", "fim_amp", "iou_amp"]
    with open(CSV_SAIDA, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for it in itens:
            w.writerow({k: linhas_csv[it["chave"]].get(k, "") for k in campos})
    print(f"\nTabela por execucao salva: {CSV_SAIDA}")
    print("Leitura dos numeros: erro medio em segundos (menor e melhor);"
          " vies > 0 = automatico marca depois do manual; IoU de 0 a 1 (maior e melhor).")


if __name__ == "__main__":
    main()