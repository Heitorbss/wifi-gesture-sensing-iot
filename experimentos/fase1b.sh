#!/bin/bash
# Fase 1b: finalistas pad x resample (sem norm), CNN, 3 seeds, 100 epocas.
# In-domain (1 fold) e cross-user leave-one-out (4 folds).
set -e
set -o pipefail
LOG=resultados/metricas/log_fase1b.txt
for CEN in in user; do
  for MODO in pad resample; do
    python codigo/treino.py $CEN cnn $MODO sem --seeds 42 43 44 --epocas 100 | tee -a $LOG
  done
done
echo "Fase 1b concluida."