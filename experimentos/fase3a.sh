#!/bin/bash
# Fase 3a: triagem de modelos e normalizacao (in-domain, 3 seeds, 100 epocas).
# Os que se destacarem na VALIDACAO vao para o leave-one-out completo (fase 3b).
set -e
set -o pipefail
LOG=resultados/metricas/log_fase3a.txt
S="--seeds 42 43 44 --epocas 100"
python codigo/treino.py in gru resample sem $S | tee -a $LOG
python codigo/treino.py in cnn pad padr $S | tee -a $LOG
python codigo/treino.py in cnngru pad sem $S | tee -a $LOG
python codigo/treino.py in cnngru resample sem $S | tee -a $LOG
python codigo/treino.py in sf_lenet pad sem $S | tee -a $LOG
python codigo/treino.py in sf_lenet pad padr $S | tee -a $LOG
python codigo/treino.py in sf_cnngru pad sem $S | tee -a $LOG
echo "Fase 3a concluida."