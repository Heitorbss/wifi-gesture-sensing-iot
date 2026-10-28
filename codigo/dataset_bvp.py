"""Dataset do BVP oficial do Widar 3.0 (dia 20181211, Sala 3).

Novidades em relacao a versao anterior:
  - cache em memoria: cada .mat e lido do disco uma unica vez por execucao;
  - separar_validacao: tira um conjunto de validacao do TREINO (estratificado);
  - folds_por: gera os folds leave-one-out (usuario, posicao ou orientacao).
O carregamento (pad / resample) e o split_in_domain sao identicos aos
anteriores, para que os resultados antigos continuem comparaveis.

Duracao (argumento modo):
  "pad"      : completa com quadros vazios ate 22 (ou corta);
  "resample" : estica/comprime o tempo ate 22 quadros, sem ajustar velocidades;
  "widar"    : normalizacao temporal do Widar 3.0: leva o gesto a uma duracao de
               referencia, multiplica as velocidades por t/t0 e reamostra para 22.

Normalizacao (argumento norm):
  "sem"  : nenhuma;
  "norm" : divide a amostra pela soma total (testada na fase 1a);
  "padr" : padronizacao global do SenseFi, (x - 0.0025) / 0.0119.
           Como o BVP oficial tem cada quadro somando ~1 em 400 celulas,
           a media por celula e ~1/400 = 0.0025.
"""
import os
import glob
import time
import numpy as np
import scipy.io as sio
import torch
from scipy.ndimage import map_coordinates
from torch.utils.data import Dataset

BVP_DIR = "dados/bvp_oficial/BVP/20181211-VS/6-link"
T_FIXO = 22
GESTOS = {"1": "Push&Pull", "2": "Sweep", "3": "Clap",
          "4": "Slide", "5": "Draw-O(H)", "6": "Draw-Zigzag(H)"}

NORMS = ("sem", "norm", "padr")
MODOS = ("pad", "resample", "widar")

# Normalizacao temporal do Widar 3.0 (secao 6.1 do artigo): cada gesto e levado a
# uma duracao de referencia t0 e as velocidades sao multiplicadas por t/t0, para que
# a distancia percorrida pela mao se mantenha. t0 = T_REF_WIDAR quadros (x 0,1 s).
T_REF_WIDAR = 16
MEDIA_SF, DESVIO_SF = 0.0025, 0.0119   # constantes do SenseFi (dataset.py)

# Cache: (caminho, t_fixo, modo, norm) -> array (T, 20, 20)
_CACHE = {}


def indexar(bvp_dir=BVP_DIR):
    """Lista amostras validas: dicts com caminho e metadados."""
    itens = []
    for f in sorted(glob.glob(f"{bvp_dir}/user*/*.mat")):
        if os.path.getsize(f) == 0:
            continue
        p = os.path.basename(f).split("-")
        itens.append({"path": f, "user": p[0], "gesto": int(p[1]) - 1,
                      "pos": int(p[2]), "ori": int(p[3]), "rep": int(p[4])})
    return itens


def reamostra_tempo(m, t_fixo):
    """Reamostragem temporal linear de (20, 20, T) para (20, 20, t_fixo)."""
    T = m.shape[2]
    idx = np.linspace(0, T - 1, t_fixo)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (idx - lo).astype(np.float32)
    return m[:, :, lo] * (1 - w) + m[:, :, hi] * w


def escala_velocidade(q, fator):
    """Multiplica as velocidades de um quadro 20x20 por 'fator'.
    A celula de velocidade v' recebe o valor que estava em v'/fator (interpolacao
    bilinear). fator < 1 aproxima a energia do centro (gesto mais lento); fator > 1
    afasta (mais rapido); o que sair da faixa de +-2 m/s e perdido. Depois o quadro
    e renormalizado para somar 1, como no BVP oficial."""
    n = q.shape[0]
    c = (n - 1) / 2.0                        # centro da grade = velocidade zero
    src = c + (np.arange(n) - c) / fator
    yy, xx = np.meshgrid(src, src, indexing="ij")
    r = map_coordinates(q, [yy, xx], order=1, mode="constant", cval=0.0)
    s = r.sum()
    return (r / s if s > 0 else r).astype(np.float32)


def normaliza_tempo_widar(m, t_fixo, t_ref=T_REF_WIDAR):
    """Gesto de T quadros (duracao t) -> duracao de referencia t0 = t_ref quadros:
    velocidades multiplicadas por t/t0 e depois t_fixo quadros por reamostragem."""
    T = m.shape[2]
    fator = T / float(t_ref)
    m = np.stack([escala_velocidade(m[:, :, k], fator) for k in range(T)], axis=2)
    return reamostra_tempo(m, t_fixo)


def carregar(path, t_fixo=T_FIXO, modo="pad", norm="sem"):
    m = sio.loadmat(path)["velocity_spectrum_ro"].astype(np.float32)  # (20,20,T)
    T = m.shape[2]
    if modo == "pad":
        if T >= t_fixo:
            m = m[:, :, :t_fixo]
        else:
            m = np.pad(m, ((0, 0), (0, 0), (0, t_fixo - T)))
    elif modo == "resample":   # reamostragem temporal simples (sem ajuste de velocidade)
        m = reamostra_tempo(m, t_fixo)
    elif modo == "widar":      # normalizacao temporal do Widar (com ajuste de velocidade)
        m = normaliza_tempo_widar(m, t_fixo)
    else:
        raise ValueError(f"modo deve ser um de {MODOS}")
    if norm == "norm":    # A2: soma total da amostra = 1
        s = m.sum()
        if s > 0:
            m = m / s
    elif norm == "padr":  # padronizacao global do SenseFi
        m = (m - MEDIA_SF) / DESVIO_SF
    elif norm != "sem":
        raise ValueError(f"norm deve ser um de {NORMS}")
    return np.ascontiguousarray(np.transpose(m, (2, 0, 1)))  # (T, 20, 20)


def carregar_com_cache(path, t_fixo=T_FIXO, modo="pad", norm="sem"):
    chave = (path, t_fixo, modo, norm)
    if chave not in _CACHE:
        _CACHE[chave] = carregar(path, t_fixo, modo, norm)
    return _CACHE[chave]


class BVPDataset(Dataset):
    """Carrega tudo na criacao (via cache) e guarda como tensores."""
    def __init__(self, itens, t_fixo=T_FIXO, modo="pad", norm="sem"):
        self.itens = itens
        x = np.stack([carregar_com_cache(it["path"], t_fixo, modo, norm)
                      for it in itens])
        self.x = torch.from_numpy(x)
        self.y = torch.tensor([it["gesto"] for it in itens], dtype=torch.long)

    def __len__(self):
        return len(self.itens)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def _estratificado(itens, frac, rng):
    """Separa uma fracao de cada gesto. Retorna (resto, separados)."""
    resto, sep = [], []
    for g in sorted({it["gesto"] for it in itens}):
        grupo = [it for it in itens if it["gesto"] == g]
        rng.shuffle(grupo)
        n = int(len(grupo) * frac)
        sep += grupo[:n]
        resto += grupo[n:]
    return resto, sep


def split_in_domain(itens, frac_teste=0.2, seed=42):
    """Igual a versao anterior: 80/20 estratificado por gesto."""
    return _estratificado(itens, frac_teste, np.random.default_rng(seed))


def separar_validacao(tr, frac_val=0.15, seed=42):
    """Tira validacao do TREINO; o teste nunca e tocado."""
    return _estratificado(tr, frac_val, np.random.default_rng(seed + 1000))


def split_por(itens, campo, valores_teste):
    tr = [it for it in itens if it[campo] not in valores_teste]
    te = [it for it in itens if it[campo] in valores_teste]
    return tr, te


def folds_por(itens, campo):
    """Leave-one-out: um fold para cada valor do campo (como no Widar 3.0)."""
    valores = sorted({it[campo] for it in itens}, key=str)
    return [(v,) + split_por(itens, campo, {v}) for v in valores]


if __name__ == "__main__":
    itens = indexar()
    print("amostras:", len(itens))

    t0 = time.time()
    ds = BVPDataset(itens, modo="pad")
    t1 = time.time()
    BVPDataset(itens, modo="pad")
    t2 = time.time()
    print(f"shape de uma amostra: {tuple(ds[0][0].shape)} | classe: {int(ds[0][1])}")
    print(f"1a carga (disco): {t1 - t0:.1f}s | 2a carga (cache): {t2 - t1:.2f}s")
    print(f"memoria do tensor: {ds.x.element_size() * ds.x.nelement() / 1e6:.1f} MB")
    q = carregar(itens[0]["path"])[0]
    print(f"soma do 1o quadro (BVP oficial): {q.sum():.3f} | "
          f"media por celula: {q.mean():.5f}")

    tr, te = split_in_domain(itens)
    tr2, va = separar_validacao(tr)
    print(f"\nin-domain: {len(tr2)} treino / {len(va)} validacao / {len(te)} teste")
    chaves_te = {it["path"] for it in te}
    print("validacao e teste disjuntos:",
          not any(it["path"] in chaves_te for it in va))

    for campo in ("user", "pos", "ori"):
        print(f"\nleave-one-out por {campo}:")
        for v, a, b in folds_por(itens, campo):
            print(f"  teste = {v}: {len(a)} treino / {len(b)} teste")