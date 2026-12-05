import os
import time

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dados import carregar_amostra
from features import extrair_hog

PASTA_RESULTADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados')
os.makedirs(PASTA_RESULTADOS, exist_ok=True)

# 1. Dados
X_treino, y_treino, X_teste, y_teste = carregar_amostra()
print('Fotos de treino:', len(X_treino), '| Fotos de teste:', len(X_teste))

# 2. Features (HOG)
print('Extraindo HOG...')
F_treino = extrair_hog(X_treino)
F_teste = extrair_hog(X_teste)
print('Números por foto:', F_treino.shape[1])

# 3. Modelo: normalização + SVM
modelo = Pipeline([
    ('normalizar', StandardScaler()),
    ('svm', SVC(kernel='rbf')),
])

# 4. Busca dos melhores parâmetros
parametros = {
    'svm__C': [0.1, 1, 10, 100],
    'svm__gamma': ['scale', 0.001, 0.01, 0.1],
}
busca = GridSearchCV(modelo, parametros, cv=3, n_jobs=-1, verbose=1)

print('Procurando os melhores parâmetros...')
inicio = time.time()
busca.fit(F_treino, y_treino)
print(f'Tempo da busca: {time.time() - inicio:.1f}s')
print('Melhores parâmetros:', busca.best_params_)
print(f'Acurácia média na validação cruzada: {busca.best_score_:.4f}')

# 5. Avaliação no teste
melhor = busca.best_estimator_
acuracia = melhor.score(F_teste, y_teste)
print(f'Acurácia no teste: {acuracia:.4f} ({acuracia * 100:.2f}%)')
print('Vetores de suporte:', melhor.named_steps['svm'].n_support_.sum())

# 6. Salvar
joblib.dump(melhor, os.path.join(PASTA_RESULTADOS, 'modelo_svm_hog.joblib'))
tabela = pd.DataFrame(busca.cv_results_)[['param_svm__C', 'param_svm__gamma', 'mean_test_score']]
tabela.to_csv(os.path.join(PASTA_RESULTADOS, 'gridsearch_hog.csv'), index=False)
print('Modelo e resultados da busca salvos em resultados/')