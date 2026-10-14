#!/bin/bash
# Fase 1a: escolha do pre-processamento (in-domain, CNN, 3 seeds)
# Combinacoes: pad/resample x sem/norm. Decisao pela acuracia de VALIDACAO.
set -e
set -o pipefail
LOG=resultados/metricas/log_fase1a.txt
for MODO in pad resample; do
  for NORM in sem norm; do
    python codigo/treino.py in cnn $MODO $NORM --seeds 42 43 44 | tee -a $LOG
  done
done
echo "Fase 1a concluida."