#!/bin/bash
# Fase 4: normalizacao temporal do Widar (ajuste de tempo e velocidade).
# CNN com padronizacao, 3 sementes, 100 epocas.
# Comparacao: CNN pad padr (fase 3a: mesmas condicoes; fase 3b: pessoa nova).
set -e
set -o pipefail
LOG=resultados/metricas/log_fase4.txt
S="--seeds 42 43 44 --epocas 100"
python codigo/treino.py in cnn widar padr $S | tee -a $LOG
python codigo/treino.py user cnn widar padr $S | tee -a $LOG
echo "Fase 4 concluida."