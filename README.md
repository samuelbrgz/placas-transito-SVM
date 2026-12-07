# placas-transito-SVM
Reconhecimento de placas de transito com Support vector machine.


## Experimentos

```bash
pip install -r requirements.txt
python src/dados.py              # 1ª vez: baixa o GTSRB e gera dados/placas_amostra.npz
python src/experimentos.py       # completo, com busca de parâmetros (~15-40 min)
python src/experimentos.py --rapido   # parâmetros fixos, para um teste rápido
```

| Experimento | Pergunta | Saídas |
| --- | --- | --- |
| 1 | Kernel linear ou RBF? | `tab1_kernel_representacao.csv`, `fig1_heatmap_acuracia.png`, `fig2_heatmap_tempo.png` |
| 2 | Pixels, HOG ou HOG + cor? | (mesma grade 2 × 3 do experimento 1) |
| 3 | O modelo aguenta fotos escuras e borradas? | `tab2_robustez.csv`, `fig3_exemplos_degradacao.png`, `fig4_robustez.png` |
| Análise de erros | Quais placas o melhor modelo confunde? | `tab3_pares_mais_confundidos.csv`, `tab4_por_classe.csv`, `fig5_matriz_confusao.png`, `fig6_erros_exemplos.png` |

Tudo vai para `resultados/experimentos/`. O `registro_execucao.txt` guarda o log completo
(parâmetros testados, acurácia de cada combinação, tempos) e o `resumo.md` traz as tabelas
em Markdown, prontas para o relatório.

Metodologia: a escolha de parâmetros e do melhor modelo usa só validação cruzada de 3 dobras
no treino (semente 42); o conjunto de teste só é usado para a medida final. No experimento 3,
os modelos são treinados com fotos normais e testados com as fotos de teste degradadas
(brilho multiplicado por 0,7 a 0,08; desfoque gaussiano com σ de 0,5 a 3 pixels).
