#!/bin/bash
# Fase 4b: CNN com normalizacao temporal do Widar e padronizacao,
# leave-one-out por posicao e por orientacao. 3 sementes, 100 epocas.
set -e
set -o pipefail
LOG=resultados/metricas/log_fase4b.txt
S="--seeds 42 43 44 --epocas 100"
for CEN in pos ori; do
  python codigo/treino.py $CEN cnn widar padr $S | tee -a $LOG
done
echo "Fase 4b concluida."