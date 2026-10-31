#!/bin/bash
# Fase 5a: triagem dos modelos pre-implementados do SenseFi, sem alteracoes,
# com a receita de treino deles (lote 64; epocas por modelo).
# Pre-processamento igual ao modelo final: Widar + padronizacao. Mesmas condicoes, 3 sementes.
set -e
set -o pipefail
LOG=resultados/metricas/log_fase5a.txt
S="--seeds 42 43 44"
for M in sf_mlp sf_lenet sf_gru sf_lstm sf_bilstm sf_cnngru; do
  python codigo/treino.py in $M widar padr $S | tee -a $LOG
done
echo "Fase 5a concluida."