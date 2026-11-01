#!/bin/bash
# Fase 5b: leave-one-out completo dos melhores modelos do SenseFi (MLP e LeNet),
# com a receita de treino deles e o pre-processamento final (Widar + padronizacao).
# Comparacao: nossa CNN (fases 4 e 4b).
set -e
set -o pipefail
LOG=resultados/metricas/log_fase5b.txt
S="--seeds 42 43 44"
for M in sf_mlp sf_lenet; do
  for CEN in user pos ori; do
    python codigo/treino.py $CEN $M widar padr $S | tee -a $LOG
  done
done
echo "Fase 5b concluida."