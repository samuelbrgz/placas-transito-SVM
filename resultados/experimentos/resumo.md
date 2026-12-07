# Resultados dos experimentos - SVM para placas de trânsito (GTSRB)

Gerado em 06/12/2026 20:32 | modo: completo (busca com validação cruzada de 3 dobras)
Treino: 8330 fotos | Teste: 2150 fotos | 43 placas | 32×32 px

## Experimentos 1 e 2 - kernel × representação

| Representação | Kernel | Dim. | Parâmetros | Acc. CV (%) | Acc. teste (%) | F1-macro | Vet. suporte | Treino (s) | Predição (ms/foto) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pixels | Linear | 3072 | C=0.1 | 57.17 ± 0.81 | 66.14 | 0.660 | 4934 | 55.2 | 10.68 |
| Pixels | RBF | 3072 | C=100, gamma=scale | 46.59 ± 1.16 | 57.63 | 0.573 | 6578 | 95.6 | 18.30 |
| HOG | Linear | 324 | C=0.01 | 73.96 ± 1.90 | 76.70 | 0.769 | 5730 | 2.7 | 1.52 |
| HOG | RBF | 324 | C=100, gamma=scale | 73.99 ± 2.01 | 76.70 | 0.770 | 6864 | 6.8 | 2.99 |
| HOG + cor | Linear | 372 | C=0.01 | 71.80 ± 3.30 | 73.63 | 0.739 | 5867 | 3.2 | 1.71 |
| HOG + cor | RBF | 372 | C=1, gamma=scale | 69.69 ± 2.87 | 73.40 | 0.737 | 7067 | 9.6 | 3.75 |

**Melhor combinação (validação cruzada):** HOG + kernel RBF (76.70% de acurácia, F1-macro 0.770).

## Experimento 3 - robustez (acurácia no teste, %)

### Fotos escurecidas (fator de brilho; 1.0 = original)

| Brilho | Pixels / Linear | Pixels / RBF | HOG / Linear | HOG / RBF | HOG + cor / Linear | HOG + cor / RBF |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 66.1 | 57.6 | 76.7 | 76.7 | 73.6 | 73.4 |
| 0.7 | 64.1 | 54.3 | 76.2 | 76.7 | 72.7 | 71.2 |
| 0.5 | 57.7 | 47.8 | 76.0 | 76.7 | 71.1 | 72.6 |
| 0.3 | 44.7 | 31.7 | 75.5 | 76.0 | 67.0 | 69.3 |
| 0.15 | 22.7 | 17.3 | 75.0 | 75.4 | 63.1 | 62.6 |
| 0.08 | 9.1 | 5.4 | 69.1 | 69.6 | 58.8 | 53.1 |

### Fotos borradas (σ do desfoque gaussiano; 0 = original)

| σ | Pixels / Linear | Pixels / RBF | HOG / Linear | HOG / RBF | HOG + cor / Linear | HOG + cor / RBF |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 66.1 | 57.6 | 76.7 | 76.7 | 73.6 | 73.4 |
| 0.5 | 64.9 | 56.7 | 75.9 | 75.8 | 73.2 | 72.7 |
| 1.0 | 59.8 | 51.6 | 62.6 | 62.5 | 62.6 | 61.3 |
| 1.5 | 50.7 | 43.4 | 42.7 | 42.7 | 42.7 | 43.5 |
| 2.0 | 39.6 | 35.2 | 29.3 | 29.4 | 29.6 | 29.1 |
| 3.0 | 22.9 | 22.2 | 14.7 | 14.0 | 13.9 | 12.9 |

### Escuro + borrado (brilho ×0.3 e σ = 1.0)

| Representação | Kernel | Acurácia (%) |
| --- | --- | --- |
| Pixels | Linear | 35.9 |
| Pixels | RBF | 26.7 |
| HOG | Linear | 61.5 |
| HOG | RBF | 61.1 |
| HOG + cor | Linear | 54.9 |
| HOG + cor | RBF | 54.3 |

## Pares mais confundidos (HOG + RBF)

| Placa real | Prevista como | Erros | % da placa |
| --- | --- | --- | --- |
| 41: Fim proib. ultrapassar | 3: Vel. máx. 60 | 18 | 36.0 |
| 32: Fim das restrições | 3: Vel. máx. 60 | 17 | 34.0 |
| 0: Vel. máx. 20 | 1: Vel. máx. 30 | 16 | 32.0 |
| 27: Pedestres | 25: Obras | 14 | 28.0 |
| 27: Pedestres | 22: Pista irregular | 12 | 24.0 |
| 24: Estreitamento à direita | 18: Atenção | 12 | 24.0 |
| 22: Pista irregular | 23: Pista escorregadia | 10 | 20.0 |
| 30: Gelo/neve | 11: Preferência no cruzamento | 10 | 20.0 |
| 28: Crianças | 29: Ciclistas | 9 | 18.0 |
| 24: Estreitamento à direita | 26: Semáforo | 9 | 18.0 |

## Ambiente

Python 3.12.10 | scikit-learn 1.9.1 | Windows | tempo total 44.8 min
