import os

import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from dados import carregar_amostra, NOMES
from features import extrair_hog

PASTA_RESULTADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados')
os.makedirs(PASTA_RESULTADOS, exist_ok=True)

# Carregar o modelo já treinado e os dados de teste
modelo = joblib.load(os.path.join(PASTA_RESULTADOS, 'modelo_svm_hog.joblib'))
_, _, X_teste, y_teste = carregar_amostra()
print('Extraindo HOG do teste...')
F_teste = extrair_hog(X_teste)

# Prever
y_pred = modelo.predict(F_teste)
print(f'Acurácia no teste: {(y_pred == y_teste).mean() * 100:.2f}%')

# Matriz de confusão: linha = placa verdadeira, coluna = placa prevista
M = confusion_matrix(y_teste, y_pred, labels=range(len(NOMES)))

fig, ax = plt.subplots(figsize=(12, 12))
ConfusionMatrixDisplay.from_predictions(
    y_teste, y_pred,
    labels=range(len(NOMES)),
    normalize='true',        # cada linha vira proporção (0 a 1)
    include_values=False,    # com 43 classes os números viram borrão
    cmap='Blues', ax=ax, colorbar=True,
)
ax.set_xlabel('Placa prevista')
ax.set_ylabel('Placa verdadeira')
ax.set_title('Matriz de confusão (normalizada por linha) - SVM + HOG')
plt.xticks(fontsize=7)
plt.yticks(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, 'matriz_confusao.png'), dpi=150)
plt.show()

# Onde mais erra (parte 1): placas com menor acerto
acerto = M.diagonal() / M.sum(axis=1)
print('\n10 placas com MENOR acerto:')
for classe in np.argsort(acerto)[:10]:
    print(f'  {classe:2d} {NOMES[classe]:30s} {acerto[classe] * 100:6.1f}%')

#  Onde mais erra (parte 2): confusões mais frequentes (real -> previsto)
erros = M.copy()
np.fill_diagonal(erros, 0)  # tira os acertos, sobram só os erros
maiores = np.argsort(erros, axis=None)[::-1][:10]
print('\n10 confusões mais frequentes (real -> previsto):')
for real, previsto in zip(*np.unravel_index(maiores, erros.shape)):
    if erros[real, previsto] == 0:
        break
    print(f'  {NOMES[real]:30s} -> {NOMES[previsto]:30s} {erros[real, previsto]:3d} vezes')

# Ver exemplos de fotos erradas
indices_errados = np.where(y_pred != y_teste)[0]
print(f'\nTotal de erros: {len(indices_errados)} de {len(y_teste)} fotos')

fig, axes = plt.subplots(4, 5, figsize=(12, 10))
for i, ax in zip(indices_errados[:20], axes.flat):
    ax.imshow(X_teste[i])
    ax.set_title(f'Real: {NOMES[y_teste[i]]}\nPrevisto: {NOMES[y_pred[i]]}', fontsize=7)
for ax in axes.flat:
    ax.axis('off')
plt.suptitle('Exemplos de erros do modelo')
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, 'exemplos_erros.png'), dpi=150)
plt.show()

# Relatório completo por placa (precisão, recall, f1)
print('\nRelatório por placa:')
print(classification_report(y_teste, y_pred, labels=range(len(NOMES)),
                            target_names=NOMES, zero_division=0))

print('Figuras salvas em resultados/')
