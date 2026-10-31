#!/bin/bash
# Fase 5a (ResNet18): triagem da ResNet18 do SenseFi, mesmas condicoes, 3 sementes.
set -e
set -o pipefail
LOG=resultados/metricas/log_fase5a_resnet.txt
python codigo/treino.py in sf_resnet18 widar padr --seeds 42 43 44 | tee -a $LOG
echo "Fase 5a (ResNet18) concluida."