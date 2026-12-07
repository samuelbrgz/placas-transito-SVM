"""
Experimentos do trabalho de IA - Reconhecimento de placas de trânsito com SVM.

Experimento 1 + 2 (uma única grade 2 x 3):
    kernel  {linear, RBF}  x  representação  {pixels, HOG, HOG + cor}
    Cada uma das 6 combinações passa por uma busca de C (e gamma, no RBF)
    com validação cruzada de 3 dobras no TREINO. O teste só é usado no final.

Experimento 3 (robustez):
    Os 6 modelos treinados com fotos normais são testados em versões
    ESCURECIDAS e BORRADAS das fotos de teste, em vários níveis de intensidade.

Uso (a partir da raiz do projeto):
    python src/experimentos.py              # completo (pode levar ~15-40 min)
    python src/experimentos.py --rapido     # sem busca de parâmetros (poucos minutos)

Tudo é salvo em resultados/experimentos/:
    registro_execucao.txt          log completo (o "registro das saídas")
    resumo.md                      tabelas em Markdown, prontas para o relatório
    tab1_kernel_representacao.csv  resultado do experimento 1/2
    tab2_robustez.csv              acurácia por degradação e intensidade
    tab3_pares_mais_confundidos.csv
    tab4_por_classe.csv            precisão/revocação/F1 por placa (melhor modelo)
    fig1_heatmap_acuracia.png      kernel x representação (acurácia no teste)
    fig2_heatmap_tempo.png         kernel x representação (tempo de treino)
    fig3_exemplos_degradacao.png   como ficam as fotos escuras/borradas
    fig4_robustez.png              acurácia x intensidade (escuro | borrado)
    fig5_matriz_confusao.png       matriz de confusão do melhor modelo
    fig6_erros_exemplos.png        exemplos de erros do melhor modelo
"""
import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.transforms
import sklearn
from skimage.filters import gaussian
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dados import carregar_amostra, carregar_grupos, NOMES
from features import pixels, extrair_hog, extrair_hog_cor

PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados', 'experimentos')
SEMENTE = 42

REPRESENTACOES = {
    'Pixels': pixels,
    'HOG': extrair_hog,
    'HOG + cor': extrair_hog_cor,
}

# Grade de parâmetros de cada kernel (busca com validação cruzada)
GRADES = {
    'Linear': {'svm__C': [0.01, 0.1, 1]},
    'RBF': {'svm__C': [1, 10, 100], 'svm__gamma': ['scale']},
}
# Parâmetros fixos do modo --rapido (escolhidos a partir do gridsearch_hog.csv do grupo)
FIXOS = {
    'Linear': {'svm__C': 0.1},
    'RBF': {'svm__C': 10, 'svm__gamma': 'scale'},
}

# Níveis de degradação do experimento 3 (o primeiro de cada lista = foto original)
NIVEIS_ESCURO = [1.0, 0.7, 0.5, 0.3, 0.15, 0.08]   # fator de brilho (1 = original)
NIVEIS_BORRAO = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]     # sigma do desfoque gaussiano (pixels)

# Cores (paleta categórica validada, ordem fixa) e textos
COR = {'Pixels': '#257de0', 'HOG': '#f47230', 'HOG + cor': '#00b894'}
TXT1, TXT2, GRADE_COR = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TXT1,
    'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.titleweight': 'bold',
    'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200,
    'savefig.bbox': 'tight',
})


# ----------------------------------------------------------------------------
# Registro: tudo que é impresso também vai para o arquivo de log
# ----------------------------------------------------------------------------
class Registro:
    def __init__(self, caminho):
        self.arquivo = open(caminho, 'w', encoding='utf-8')

    def __call__(self, *partes):
        texto = ' '.join(str(p) for p in partes)
        print(texto, flush=True)
        self.arquivo.write(texto + '\n')
        self.arquivo.flush()


# ----------------------------------------------------------------------------
# Degradações
# ----------------------------------------------------------------------------
def escurecer(X, fator):
    """Multiplica o brilho por 'fator' e arredonda para 0-255 (como uma câmera faria)."""
    return np.clip(np.round(X.astype(np.float32) * fator), 0, 255).astype(np.uint8)


def borrar(X, sigma):
    """Desfoque gaussiano em cada foto (cada canal de cor separadamente)."""
    if sigma == 0:
        return X.copy()
    saida = np.empty_like(X)
    for i, foto in enumerate(X):
        b = gaussian(foto.astype(np.float32), sigma=sigma, channel_axis=-1, preserve_range=True)
        saida[i] = np.clip(np.round(b), 0, 255).astype(np.uint8)
    return saida


# ----------------------------------------------------------------------------
# Experimento 1/2: kernel x representação
# ----------------------------------------------------------------------------
def treinar_combinacao(F_treino, y_treino, grupos, kernel, rapido):
    modelo = Pipeline([
        ('normalizar', StandardScaler()),
        ('svm', SVC(kernel=kernel.lower(), cache_size=1000)),
    ])
    if rapido:
        modelo.set_params(**FIXOS[kernel])
        inicio = time.time()
        modelo.fit(F_treino, y_treino)
        return modelo, FIXOS[kernel], np.nan, np.nan, time.time() - inicio, None

    if grupos is None:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMENTE)
    else:  # quadros da mesma placa física ficam sempre na mesma dobra
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEMENTE)
    busca = GridSearchCV(modelo, GRADES[kernel], cv=cv, n_jobs=-1, refit=False)
    busca.fit(F_treino, y_treino, groups=grupos)
    melhores = busca.best_params_
    i = busca.best_index_
    cv_media, cv_desvio = busca.cv_results_['mean_test_score'][i], busca.cv_results_['std_test_score'][i]

    # Retreina com os melhores parâmetros em todo o treino, medindo o tempo
    modelo.set_params(**melhores)
    inicio = time.time()
    modelo.fit(F_treino, y_treino)
    tempo = time.time() - inicio
    grade = pd.DataFrame(busca.cv_results_)[['params', 'mean_test_score', 'std_test_score']]
    return modelo, melhores, cv_media, cv_desvio, tempo, grade


def experimento_kernel_representacao(feats, y_treino, grupos, y_teste, rapido, log):
    log('\n' + '=' * 78)
    log('EXPERIMENTO 1/2 - Kernel (linear x RBF) x Representação (pixels x HOG x HOG+cor)')
    log('=' * 78)
    linhas, modelos, grades = [], {}, []
    for rep, (F_treino, F_teste) in feats.items():
        for kernel in ['Linear', 'RBF']:
            log(f'\n> {rep} | kernel {kernel} | {F_treino.shape[1]} números por foto')
            modelo, params, cv_m, cv_d, t_treino, grade = treinar_combinacao(F_treino, y_treino, grupos, kernel, rapido)

            inicio = time.time()
            pred = modelo.predict(F_teste)
            t_pred = (time.time() - inicio) / len(F_teste) * 1000  # ms por foto

            acc = accuracy_score(y_teste, pred)
            f1 = f1_score(y_teste, pred, average='macro')
            n_sv = int(modelo.named_steps['svm'].n_support_.sum())
            p_txt = ', '.join(f'{k.replace("svm__", "")}={v}' for k, v in params.items())
            log(f'  parâmetros: {p_txt}')
            if not rapido:
                log(f'  validação cruzada (3 dobras): {cv_m:.4f} ± {cv_d:.4f}')
                for _, g in grade.iterrows():
                    log(f'     {g["params"]} -> {g["mean_test_score"]:.4f}')
                    grades.append({'representacao': rep, 'kernel': kernel,
                                   'parametros': str(g['params']), 'cv_media': g['mean_test_score'],
                                   'cv_desvio': g['std_test_score']})
            log(f'  TESTE: acurácia={acc:.4f} | F1-macro={f1:.4f} | vetores de suporte={n_sv} '
                f'| treino={t_treino:.1f}s | predição={t_pred:.2f} ms/foto')

            linhas.append({
                'representacao': rep, 'kernel': kernel, 'dimensao': F_treino.shape[1],
                'parametros': p_txt, 'cv_media': cv_m, 'cv_desvio': cv_d,
                'acuracia_teste': acc, 'f1_macro_teste': f1, 'vetores_suporte': n_sv,
                'tempo_treino_s': t_treino, 'tempo_predicao_ms_foto': t_pred,
            })
            modelos[(rep, kernel)] = modelo

    tabela = pd.DataFrame(linhas)
    tabela.to_csv(os.path.join(PASTA, 'tab1_kernel_representacao.csv'), index=False)
    if grades:
        pd.DataFrame(grades).to_csv(os.path.join(PASTA, 'tab1b_busca_parametros.csv'), index=False)
    return tabela, modelos


# ----------------------------------------------------------------------------
# Experimento 3: robustez a fotos escuras e borradas
# ----------------------------------------------------------------------------
def experimento_robustez(modelos, X_teste, y_teste, log):
    log('\n' + '=' * 78)
    log('EXPERIMENTO 3 - Robustez: fotos de teste escurecidas e borradas')
    log('(modelos treinados só com fotos normais)')
    log('=' * 78)
    cenarios = [('Escuro', f, escurecer(X_teste, f)) for f in NIVEIS_ESCURO]
    cenarios += [('Borrado', s, borrar(X_teste, s)) for s in NIVEIS_BORRAO[1:]]
    cenarios += [('Escuro + borrado', '0.3 / 1.0', borrar(escurecer(X_teste, 0.3), 1.0))]

    linhas = []
    for degradacao, nivel, Xd in cenarios:
        for rep, extrair in REPRESENTACOES.items():
            Fd = extrair(Xd)
            for kernel in ['Linear', 'RBF']:
                acc = accuracy_score(y_teste, modelos[(rep, kernel)].predict(Fd))
                linhas.append({'degradacao': degradacao, 'nivel': nivel,
                               'representacao': rep, 'kernel': kernel, 'acuracia': acc})
        resumo = ' | '.join(f'{l["representacao"]}/{l["kernel"]}={l["acuracia"]:.3f}'
                            for l in linhas[-6:])
        log(f'  {degradacao:16s} nível {str(nivel):9s}: {resumo}')

    tabela = pd.DataFrame(linhas)
    # O nível 1.0 de "Escuro" é a foto original: replica como sigma 0 de "Borrado" para as curvas
    original = tabela[(tabela.degradacao == 'Escuro') & (tabela.nivel == 1.0)].copy()
    original['degradacao'], original['nivel'] = 'Borrado', 0.0
    tabela = pd.concat([original, tabela], ignore_index=True)
    tabela.to_csv(os.path.join(PASTA, 'tab2_robustez.csv'), index=False)
    return tabela, cenarios


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def _heatmap(matriz, linhas, colunas, titulo, formato, cmap, caminho, legenda_cor):
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    im = ax.imshow(matriz, cmap=cmap, aspect='auto')
    ax.set_xticks(range(len(colunas)), colunas)
    ax.set_yticks(range(len(linhas)), [f'Kernel {l}' for l in linhas])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    vmin, vmax = np.nanmin(matriz), np.nanmax(matriz)
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            v = matriz[i, j]
            escuro = (v - vmin) / (vmax - vmin + 1e-12) > 0.55
            ax.text(j, i, formato(v), ha='center', va='center', fontsize=12, fontweight='bold',
                    color='white' if escuro else TXT1)
    ax.set_xticks(np.arange(-.5, len(colunas)), minor=True)
    ax.set_yticks(np.arange(-.5, len(linhas)), minor=True)
    ax.grid(which='minor', color='white', linewidth=3)
    ax.tick_params(which='minor', length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label(legenda_cor, color=TXT2)
    ax.set_title(titulo, loc='left', color=TXT1)
    fig.savefig(caminho)
    plt.close(fig)


def figuras_exp1(tab):
    reps, kernels = list(REPRESENTACOES), ['Linear', 'RBF']
    acc = np.array([[tab[(tab.kernel == k) & (tab.representacao == r)].acuracia_teste.iloc[0]
                     for r in reps] for k in kernels])
    tempo = np.array([[tab[(tab.kernel == k) & (tab.representacao == r)].tempo_treino_s.iloc[0]
                       for r in reps] for k in kernels])
    _heatmap(acc * 100, kernels, reps, 'Acurácia no teste (%)', lambda v: f'{v:.1f}%',
             'Blues', os.path.join(PASTA, 'fig1_heatmap_acuracia.png'), 'acurácia (%)')
    _heatmap(tempo, kernels, reps, 'Tempo de treino (s)', lambda v: f'{v:.1f} s',
             'Oranges', os.path.join(PASTA, 'fig2_heatmap_tempo.png'), 'segundos')


def figura_exemplos_degradacao(X_teste, y_teste):
    # 3 placas bem diferentes, mostradas em cada nível
    classes = [c for c in [14, 1, 25] if c in y_teste][:3] or list(np.unique(y_teste)[:3])
    idx = [np.where(y_teste == c)[0][0] for c in classes]
    niveis = [('Escuro', f, escurecer(X_teste[idx], f), f'brilho ×{f}') for f in NIVEIS_ESCURO]
    niveis += [('Borrado', s, borrar(X_teste[idx], s), f'σ = {s}') for s in NIVEIS_BORRAO]
    fig, axes = plt.subplots(2 * len(idx), len(NIVEIS_ESCURO),
                             figsize=(1.25 * len(NIVEIS_ESCURO), 1.45 * 2 * len(idx)))
    for col in range(len(NIVEIS_ESCURO)):
        for bloco, (deg_lista) in enumerate([niveis[:len(NIVEIS_ESCURO)], niveis[len(NIVEIS_ESCURO):]]):
            _, _, Xd, rotulo = deg_lista[col]
            for k in range(len(idx)):
                ax = axes[bloco * len(idx) + k, col]
                ax.imshow(Xd[k], interpolation='nearest')
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if k == 0:
                    ax.set_title(rotulo, fontsize=8, color=TXT2, fontweight='normal')
    axes[0, 0].set_ylabel('Escurecidas', fontsize=9, color=TXT1)
    axes[len(idx), 0].set_ylabel('Borradas', fontsize=9, color=TXT1)
    fig.suptitle('Degradações aplicadas às fotos de teste (32×32)', x=0.02, ha='left',
                 fontweight='bold', color=TXT1)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA, 'fig3_exemplos_degradacao.png'))
    plt.close(fig)


def criterio(tab):
    """Escolhe pela validação cruzada (o teste não é usado para escolher);
    no modo --rapido não há CV, então usa o teste."""
    return 'acuracia_teste' if tab.cv_media.isna().all() else 'cv_media'


def figura_robustez(tab_rob, tab1):
    # Para cada representação, mostra o kernel escolhido (melhor na validação cruzada)
    melhor_kernel = {r: g.sort_values(criterio(tab1)).kernel.iloc[-1]
                     for r, g in tab1.groupby('representacao')}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    paineis = [('Escuro', 'Fator de brilho (1 = original)', True, 'Fotos escurecidas'),
               ('Borrado', 'Desfoque gaussiano σ (pixels)', False, 'Fotos borradas')]
    for ax, (deg, xlabel, inverter, titulo) in zip(axes, paineis):
        fins = []
        for rep in REPRESENTACOES:
            d = tab_rob[(tab_rob.degradacao == deg) & (tab_rob.representacao == rep)
                        & (tab_rob.kernel == melhor_kernel[rep])].copy()
            d['nivel'] = d.nivel.astype(float)
            d = d.sort_values('nivel', ascending=not inverter)
            ax.plot(d.nivel, d.acuracia * 100, color=COR[rep], linewidth=2, marker='o',
                    markersize=6, markeredgecolor='white', markeredgewidth=1.5,
                    label=f'{rep} ({melhor_kernel[rep]})')
            fins.append([d.acuracia.iloc[-1] * 100, d.nivel.iloc[-1]])
        # afasta rótulos que ficariam sobrepostos (mínimo 4 pontos percentuais)
        fins.sort()
        pos = [f[0] for f in fins]
        for i in range(1, len(pos)):
            pos[i] = max(pos[i], pos[i - 1] + 4)
        desloc = matplotlib.transforms.ScaledTranslation(6 / 72, 0, fig.dpi_scale_trans)
        for (v, x), yv in zip(fins, pos):
            ax.text(x, yv, f'{v:.0f}%', va='center', ha='left', fontsize=8, color=TXT1,
                    transform=ax.transData + desloc)
        if inverter:
            ax.invert_xaxis()
        ax.set_xlabel(xlabel, color=TXT2)
        ax.set_title(titulo, loc='left', color=TXT1)
        ax.grid(axis='y', color=GRADE_COR, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.margins(x=0.12)
    axes[0].set_ylabel('Acurácia no teste (%)')
    axes[0].set_ylim(0, 102)
    axes[1].legend(frameon=False, loc='lower left', fontsize=9)
    fig.suptitle('Quanto a acurácia cai quando a foto piora (modelos treinados com fotos normais)',
                 x=0.01, ha='left', fontweight='bold', color=TXT1, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA, 'fig4_robustez.png'))
    plt.close(fig)


def analise_melhor_modelo(nome, modelo, F_teste, X_teste, y_teste, log):
    pred = modelo.predict(F_teste)
    classes = np.arange(len(NOMES))
    cm = confusion_matrix(y_teste, pred, labels=classes)

    # Matriz de confusão normalizada por linha (proporção de cada placa real)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(classes, classes, fontsize=6)
    ax.set_yticks(classes, classes, fontsize=6)
    ax.set_xlabel('Placa prevista'); ax.set_ylabel('Placa real')
    ax.set_title(f'Matriz de confusão normalizada - {nome}', loc='left', color=TXT1)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label('proporção da placa real', color=TXT2)
    fig.savefig(os.path.join(PASTA, 'fig5_matriz_confusao.png'))
    plt.close(fig)

    # Pares mais confundidos
    fora = cm.copy(); np.fill_diagonal(fora, 0)
    pares = []
    for i, j in zip(*np.unravel_index(np.argsort(fora, axis=None)[::-1], fora.shape)):
        if fora[i, j] == 0 or len(pares) == 10:
            break
        pares.append({'real': f'{i}: {NOMES[i]}', 'previsto': f'{j}: {NOMES[j]}', 'erros': int(fora[i, j]),
                      'pct_da_placa_real': fora[i, j] / max(cm[i].sum(), 1)})
    pd.DataFrame(pares).to_csv(os.path.join(PASTA, 'tab3_pares_mais_confundidos.csv'), index=False)

    # Métricas por placa
    rel = classification_report(y_teste, pred, labels=classes, target_names=[f'{c}: {n}' for c, n in enumerate(NOMES)],
                                output_dict=True, zero_division=0)
    por_classe = pd.DataFrame(rel).T.iloc[:len(NOMES)][['precision', 'recall', 'f1-score', 'support']]
    por_classe.columns = ['precisao', 'revocacao', 'f1', 'n_teste']
    por_classe.to_csv(os.path.join(PASTA, 'tab4_por_classe.csv'))

    log(f'\nMelhor modelo: {nome}')
    log('  10 pares mais confundidos (real -> previsto):')
    for p in pares:
        log(f'    {p["real"]:35s} -> {p["previsto"]:35s} {p["erros"]:3d} erros ({p["pct_da_placa_real"]:.0%})')
    piores = por_classe.sort_values('f1').head(5)
    log('  5 placas com menor F1:')
    for n, r in piores.iterrows():
        log(f'    {n:40s} F1={r.f1:.3f}')

    # Exemplos de erros
    erros = np.where(pred != y_teste)[0][:16]
    if len(erros):
        fig, axes = plt.subplots(2, 8, figsize=(13, 4.2))
        for ax in axes.flat:
            ax.axis('off')
        for ax, i in zip(axes.flat, erros):
            ax.imshow(X_teste[i], interpolation='nearest')
            ax.set_title(f'real: {NOMES[y_teste[i]]}\nprevisto: {NOMES[pred[i]]}', fontsize=6.5, color=TXT1,
                         fontweight='normal')
        fig.suptitle(f'Exemplos de erros - {nome}', x=0.01, ha='left', fontweight='bold', color=TXT1)
        fig.tight_layout()
        fig.savefig(os.path.join(PASTA, 'fig6_erros_exemplos.png'))
        plt.close(fig)
    return pares, por_classe


# ----------------------------------------------------------------------------
# Resumo em Markdown (para colar no relatório / slides)
# ----------------------------------------------------------------------------
def _md(df):
    cab = '| ' + ' | '.join(df.columns) + ' |'
    sep = '|' + '|'.join([' --- '] * len(df.columns)) + '|'
    return '\n'.join([cab, sep] + ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.values])


def escrever_resumo(tab1, tab_rob, pares, info, rapido):
    t = tab1.copy()
    t1 = pd.DataFrame({
        'Representação': t.representacao, 'Kernel': t.kernel, 'Dim.': t.dimensao,
        'Parâmetros': t.parametros,
        'Acc. CV (%)': ['-' if np.isnan(m) else f'{m * 100:.2f} ± {d * 100:.2f}' for m, d in zip(t.cv_media, t.cv_desvio)],
        'Acc. teste (%)': (t.acuracia_teste * 100).map('{:.2f}'.format),
        'F1-macro': t.f1_macro_teste.map('{:.3f}'.format),
        'Vet. suporte': t.vetores_suporte,
        'Treino (s)': t.tempo_treino_s.map('{:.1f}'.format),
        'Predição (ms/foto)': t.tempo_predicao_ms_foto.map('{:.2f}'.format),
    })

    def tabela_deg(deg, rotulo):
        d = tab_rob[tab_rob.degradacao == deg].copy()
        d['col'] = d.representacao + ' / ' + d.kernel
        p = d.pivot_table(index='nivel', columns='col', values='acuracia', sort=False)
        p = p[[f'{r} / {k}' for r in REPRESENTACOES for k in ['Linear', 'RBF']]]
        p = (p * 100).round(1)
        if deg == 'Escuro':
            p = p.sort_index(ascending=False)
        elif deg == 'Borrado':
            p = p.sort_index()
        p.index.name = rotulo
        return _md(p.reset_index())

    melhor = tab1.sort_values(criterio(tab1), ascending=False).iloc[0]
    linhas = [
        '# Resultados dos experimentos - SVM para placas de trânsito (GTSRB)',
        '',
        f'Gerado em {info["data"]} | modo: {"RÁPIDO (parâmetros fixos)" if rapido else "completo (busca com validação cruzada de 3 dobras)"}',
        f'Treino: {info["n_treino"]} fotos | Teste: {info["n_teste"]} fotos | {info["n_classes"]} placas | 32×32 px',
        '',
        '## Experimentos 1 e 2 - kernel × representação',
        '',
        _md(t1),
        '',
        f'**Melhor combinação ({"validação cruzada" if criterio(tab1) == "cv_media" else "teste"}):** {melhor.representacao} + kernel {melhor.kernel} '
        f'({melhor.acuracia_teste * 100:.2f}% de acurácia, F1-macro {melhor.f1_macro_teste:.3f}).',
        '',
        '## Experimento 3 - robustez (acurácia no teste, %)',
        '',
        '### Fotos escurecidas (fator de brilho; 1.0 = original)',
        '',
        tabela_deg('Escuro', 'Brilho'),
        '',
        '### Fotos borradas (σ do desfoque gaussiano; 0 = original)',
        '',
        tabela_deg('Borrado', 'σ'),
        '',
        '### Escuro + borrado (brilho ×0.3 e σ = 1.0)',
        '',
        _md((tab_rob[tab_rob.degradacao == 'Escuro + borrado']
             .assign(acuracia=lambda d: (d.acuracia * 100).round(1))
             [['representacao', 'kernel', 'acuracia']]
             .rename(columns={'representacao': 'Representação', 'kernel': 'Kernel', 'acuracia': 'Acurácia (%)'}))),
        '',
        f'## Pares mais confundidos ({melhor.representacao} + {melhor.kernel})',
        '',
        _md(pd.DataFrame(pares).assign(pct_da_placa_real=lambda d: (d.pct_da_placa_real * 100).round(1))
            .rename(columns={'real': 'Placa real', 'previsto': 'Prevista como', 'erros': 'Erros',
                             'pct_da_placa_real': '% da placa'})) if pares else '(nenhum erro)',
        '',
        '## Ambiente',
        '',
        f'Python {info["python"]} | scikit-learn {info["sklearn"]} | {info["sistema"]} | tempo total {info["tempo_total_min"]:.1f} min',
    ]
    with open(os.path.join(PASTA, 'resumo.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rapido', action='store_true', help='não faz busca de parâmetros (usa C/gamma fixos)')
    args = ap.parse_args()

    os.makedirs(PASTA, exist_ok=True)
    log = Registro(os.path.join(PASTA, 'registro_execucao.txt'))
    inicio_total = time.time()
    data = datetime.now().strftime('%d/%m/%Y %H:%M')
    log(f'Execução: {data} | modo {"rápido" if args.rapido else "completo"} | semente {SEMENTE}')
    log(f'Python {platform.python_version()} | scikit-learn {sklearn.__version__} | {platform.platform()}')

    X_treino, y_treino, X_teste, y_teste = carregar_amostra()
    log(f'Treino: {X_treino.shape} | Teste: {X_teste.shape} | placas: {len(np.unique(y_treino))}')

    log('\nExtraindo características...')
    feats = {}
    for rep, extrair in REPRESENTACOES.items():
        t = time.time()
        feats[rep] = (extrair(X_treino), extrair(X_teste))
        log(f'  {rep:10s}: {feats[rep][0].shape[1]:5d} números por foto ({time.time() - t:.1f}s)')

    grupos = carregar_grupos()
    if grupos is None:
        log('AVISO: .npz sem as sequências (g_treino) -> validação cruzada com divisão aleatória.')
        log('       Quadros quase idênticos da mesma placa caem em dobras diferentes e a CV fica otimista.')
        log('       Apague dados/placas_amostra.npz e rode "python src/dados.py" para corrigir.')
    else:
        log(f'Validação cruzada agrupada por sequência: {len(np.unique(grupos))} placas físicas distintas no treino')
    tab1, modelos = experimento_kernel_representacao(feats, y_treino, grupos, y_teste, args.rapido, log)
    figuras_exp1(tab1)

    tab_rob, _ = experimento_robustez(modelos, X_teste, y_teste, log)
    figura_exemplos_degradacao(X_teste, y_teste)
    figura_robustez(tab_rob, tab1)

    melhor = tab1.sort_values(criterio(tab1), ascending=False).iloc[0]
    chave = (melhor.representacao, melhor.kernel)
    pares, _ = analise_melhor_modelo(f'{chave[0]} + kernel {chave[1]}', modelos[chave],
                                     feats[chave[0]][1], X_teste, y_teste, log)

    info = {'data': data, 'n_treino': len(X_treino), 'n_teste': len(X_teste),
            'n_classes': len(np.unique(y_treino)), 'python': platform.python_version(),
            'sklearn': sklearn.__version__, 'sistema': platform.system(),
            'tempo_total_min': (time.time() - inicio_total) / 60}
    escrever_resumo(tab1, tab_rob, pares, info, args.rapido)
    with open(os.path.join(PASTA, 'execucao.json'), 'w', encoding='utf-8') as f:
        json.dump({**info, 'modo': 'rapido' if args.rapido else 'completo', 'semente': SEMENTE,
                   'grades': {k: {p: [str(x) for x in v] for p, v in g.items()} for k, g in GRADES.items()},
                   'niveis_escuro': NIVEIS_ESCURO, 'niveis_borrao': NIVEIS_BORRAO}, f, indent=2, ensure_ascii=False)

    log(f'\nTempo total: {info["tempo_total_min"]:.1f} min')
    log(f'Saídas em: {os.path.abspath(PASTA)}')


if __name__ == '__main__':
    main()
