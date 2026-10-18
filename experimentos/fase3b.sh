#!/bin/bash
# Fase 3b: leave-one-out completo (pessoa, posicao, orientacao) dos finalistas
# da triagem, ambos com a padronizacao do SenseFi. 3 seeds, 100 epocas.
set -e
set -o pipefail
LOG=resultados/metricas/log_fase3b.txt
S="--seeds 42 43 44 --epocas 100"
for CEN in user pos ori; do
  python codigo/treino.py $CEN cnngru pad padr $S | tee -a $LOG
done
echo "CNN+GRU concluida."
for CEN in user pos ori; do
  python codigo/treino.py $CEN cnn pad padr $S | tee -a $LOG
done
echo "Fase 3b concluida."