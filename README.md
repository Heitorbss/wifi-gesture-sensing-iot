# Sensoriamento sem toque e controle por gestos para aplicações IoT
Projeto da disciplina **TI0135 – Ações Integradas de Ciência e Tecnologia I** 
(UFC / Centro de Tecnologia / DETI) *OFDM-Based ISAC for FutureG*.

- **Alunos:** Luiz Heitor Barroso Soares e Eduardo Monteiro Nogueira

O objetivo é reconhecer gestos com sinais de Wi-Fi comercial (CSI, sinais OFDM), como base para interfaces sem toque com dispositivos IoT. Os dados são do **Widar 3.0** (dia 20181211: 4 usuários, 6 gestos, 5 posições, 5 orientações, 5 repetições, 6 receptores).

## Estrutura

```
codigo/          scripts Python
experimentos/    scripts de lote (.sh) que rodaram cada fase dos experimentos
resultados/
  figuras/       matrizes de confusão finais (cm_*), filtragem, segmentação
    marcacao/        figuras usadas na marcação manual do início e do fim
    exploratorio/    figuras da exploração inicial dos dados
    intermediarias/  matrizes de confusão das fases de comparação
  metricas/      resultados.csv (todos os treinos), logs, marcações manuais
sensefi/         código original do SenseFi (ver sensefi/LICENSE)
dados/           NÃO incluído no repositório (ver abaixo)
```
## Scripts

| Script | Função |
| `inventario.py`, `confere_bvp_csi.py`, `confere_widar.py` | inventário dos arquivos e conferência entre BVP e CSI |
| `dataset_bvp.py` | carregamento, pré-processamento e divisões do BVP |
| `treino.py`, `modelos_sensefi.py` | modelos e treino com o BVP |
| `explora_csi.py`, `compara_csi_bvp.py` | filtragem (Hampel + passa-baixas 80 Hz) e atividade do CSI |
| `gera_marcacao.py` | figuras e planilha para a marcação manual |
| `segmenta_csi.py` | segmentação automática e avaliação contra a marcação manual |
| `prepara_csi.py` | pré-processamento do CSI para o treino (cache) |
| `treino_csi.py` | treino com o CSI (arquivo inteiro ou segmentado) |


## Referências

- Y. Zhang et al., *Widar3.0: Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi*, IEEE TPAMI.
- J. Yang et al., *SenseFi: A Library and Benchmark on Deep-Learning-Empowered WiFi Human Sensing*, Patterns.
- *AuthIoT*, IEEE Internet of Things Journal, 2022.