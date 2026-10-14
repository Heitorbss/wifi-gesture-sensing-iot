#!/bin/bash
# Fase 2: pad, sem norm, 100 epocas, 3 seeds.
# Parte 0: regenera no CSV as linhas da fase 1b (log ja recuperado; saida descartada)
# Parte 1: CNN leave-one-out por posicao e orientacao
# Parte 2: GRU em todos os cenarios
set -e
set -o pipefail
S="--seeds 42 43 44 --epocas 100"

for CEN in in user; do
  for MODO in pad resample; do
    python codigo/treino.py $CEN cnn $MODO sem $S > /dev/null
  done
done
echo "Parte 0 concluida (CSV da fase 1b regenerado)."

LOG=resultados/metricas/log_fase2.txt
for CEN in pos ori; do
  python codigo/treino.py $CEN cnn pad sem $S | tee -a $LOG
done
for CEN in in user pos ori; do
  python codigo/treino.py $CEN gru pad sem $S | tee -a $LOG
done
echo "Fase 2 concluida."