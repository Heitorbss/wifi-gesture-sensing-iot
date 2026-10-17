#!/bin/bash
# Fase 3a (parte 2): configuracoes restantes da triagem (in-domain, 3 seeds, 100 epocas).
# Os modelos do SenseFi sao testados com a padronizacao do proprio SenseFi (padr);
# o sf_lenet tambem sem normalizacao, para ver o efeito.
set -e
set -o pipefail
LOG=resultados/metricas/log_fase3a.txt
S="--seeds 42 43 44 --epocas 100"
python codigo/treino.py in cnngru resample sem $S | tee -a $LOG
python codigo/treino.py in cnngru pad padr $S | tee -a $LOG
python codigo/treino.py in sf_lenet pad sem $S | tee -a $LOG
python codigo/treino.py in sf_lenet pad padr $S | tee -a $LOG
python codigo/treino.py in sf_cnngru pad padr $S | tee -a $LOG
echo "Fase 3a concluida."