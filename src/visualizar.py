import os
 
import numpy as np
import matplotlib.pyplot as plt
 
from dados import carregar_amostra, NOMES
 
PASTA_RESULTADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados')
os.makedirs(PASTA_RESULTADOS, exist_ok=True)
 
X_treino, y_treino, X_teste, y_teste = carregar_amostra()
 
# 1. Um exemplo de cada placa
fig, axes = plt.subplots(6, 8, figsize=(14, 11))
for classe, ax in enumerate(axes.flat):
    if classe < len(NOMES) and classe in y_treino:
        idx = np.where(y_treino == classe)[0][0]
        ax.imshow(X_treino[idx])
        ax.set_title(f'{classe}: {NOMES[classe]}', fontsize=7)
    ax.axis('off')
plt.suptitle('Um exemplo de cada uma das 43 placas (32x32 pixels)')
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, 'exemplos_placas.png'), dpi=150)
plt.show()
 
# 2. Amostra aleatória, como no lab do professor
indices = np.random.default_rng(0).choice(len(X_treino), 40, replace=False)
fig, axes = plt.subplots(5, 8, figsize=(12, 8))
for i, ax in zip(indices, axes.flat):
    ax.imshow(X_treino[i])
    ax.set_title(NOMES[y_treino[i]], fontsize=7)
    ax.axis('off')
plt.suptitle('Amostra aleatória de imagens de treino')
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, 'amostra_aleatoria.png'), dpi=150)
plt.show()
 
# 3. Quantas fotos de cada placa
contagem = np.bincount(y_treino, minlength=len(NOMES))
plt.figure(figsize=(14, 4))
plt.bar(range(len(NOMES)), contagem)
plt.xticks(range(len(NOMES)))
plt.xlabel('Número da placa')
plt.ylabel('Nº de fotos')
plt.title('Fotos de treino por placa (amostra)')
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, 'fotos_por_placa.png'), dpi=150)
plt.show()
 
print('Figuras salvas em resultados/')
 