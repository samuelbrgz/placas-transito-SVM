import os
import csv
import sys
import zipfile
import urllib.request

import numpy as np
from PIL import Image

# Pasta 'dados' sempre na raiz do projeto, não importa de onde o script é rodado
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dados')
TAM = 32  # tamanho final das fotos (32x32 pixels)
URL = 'https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/'
ARQUIVOS = ['GTSRB-Training_fixed.zip', 'GTSRB_Final_Test_Images.zip', 'GTSRB_Final_Test_GT.zip']

ARQUIVO_NPZ = os.path.join(PASTA, 'placas_amostra.npz')  # amostra usada no trabalho
N_TREINO = 200  # fotos de cada placa no treino
N_TESTE = 50    # fotos de cada placa no teste
NOMES = [
    'Vel. máx. 20', 'Vel. máx. 30', 'Vel. máx. 50', 'Vel. máx. 60', 'Vel. máx. 70',
    'Vel. máx. 80', 'Fim vel. máx. 80', 'Vel. máx. 100', 'Vel. máx. 120', 'Proibido ultrapassar',
    'Proib. ultrapassar caminhões', 'Preferência no cruzamento', 'Via preferencial', 'Dê a preferência', 'PARE',
    'Proibido veículos', 'Proibido caminhões', 'Sentido proibido', 'Atenção', 'Curva à esquerda',
    'Curva à direita', 'Curva dupla', 'Pista irregular', 'Pista escorregadia', 'Estreitamento à direita',
    'Obras', 'Semáforo', 'Pedestres', 'Crianças', 'Ciclistas',
    'Gelo/neve', 'Animais', 'Fim das restrições', 'Vire à direita', 'Vire à esquerda',
    'Siga em frente', 'Em frente ou direita', 'Em frente ou esquerda', 'Mantenha à direita', 'Mantenha à esquerda',
    'Rotatória', 'Fim proib. ultrapassar', 'Fim proib. ultrap. caminhões',
]


def _progresso_download(blocos, tam_bloco, total):
    feito = blocos * tam_bloco
    if total > 0:
        print(f'\r   {min(feito, total) / 1e6:6.1f} / {total / 1e6:.1f} MB ({min(feito / total, 1):.0%})',
              end='', flush=True)
    else:
        print(f'\r   {feito / 1e6:6.1f} MB', end='', flush=True)


def _zip_ok(caminho):
    """True se o zip existe e está inteiro (um download interrompido deixa um zip quebrado)."""
    try:
        with zipfile.ZipFile(caminho) as z:
            return z.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def baixar():
    """Baixa e descompacta a base GTSRB (só na primeira vez)."""
    os.makedirs(PASTA, exist_ok=True)
    for nome in ARQUIVOS:
        caminho = os.path.join(PASTA, nome)
        if os.path.exists(caminho) and not _zip_ok(caminho):
            print(f'{nome} está incompleto (download interrompido?). Baixando de novo.')
            os.remove(caminho)
        if not os.path.exists(caminho):
            print('Baixando', nome, '...')
            temporario = caminho + '.parcial'
            urllib.request.urlretrieve(URL + nome, temporario, _progresso_download)
            os.replace(temporario, caminho)  # só vira .zip quando o download termina
            print()
        marcador = caminho + '.extraido'
        if not os.path.exists(marcador):
            with zipfile.ZipFile(caminho) as z:
                membros = z.infolist()
                print(f'Descompactando {nome} ({len(membros)} arquivos)...')
                for i, m in enumerate(membros, 1):
                    z.extract(m, PASTA)
                    if i % 2000 == 0 or i == len(membros):
                        print(f'\r   {i}/{len(membros)}', end='', flush=True)
                print()
            open(marcador, 'w').close()


def abrir_imagem(caminho):
    """Abre uma foto, garante 3 cores (RGB), redimensiona e devolve como array."""
    img = Image.open(caminho).convert('RGB').resize((TAM, TAM))
    return np.array(img)


def _procurar(condicao, descricao):
    """Procura dentro de dados/ (a estrutura dos zips pode variar um pouco)."""
    for raiz, pastas, arquivos in os.walk(PASTA):
        if condicao(raiz, pastas, arquivos):
            return raiz
    conteudo = ', '.join(sorted(os.listdir(PASTA)))
    raise FileNotFoundError(f'Não encontrei {descricao} dentro de {os.path.abspath(PASTA)}. '
                            f'Conteúdo da pasta: {conteudo}')


def _pasta_treino():
    padrao = os.path.join(PASTA, 'GTSRB', 'Training')
    if os.path.isdir(padrao):
        return padrao
    # pasta que contém as subpastas 00000 ... 00042
    return _procurar(lambda r, p, a: '00000' in p and '00042' in p, 'a pasta de treino (00000 ... 00042)')


def _csv_teste():
    padrao = os.path.join(PASTA, 'GT-final_test.csv')
    if os.path.exists(padrao):
        return padrao
    raiz = _procurar(lambda r, p, a: 'GT-final_test.csv' in a, 'a planilha GT-final_test.csv')
    return os.path.join(raiz, 'GT-final_test.csv')


def _pasta_teste():
    padrao = os.path.join(PASTA, 'GTSRB', 'Final_Test', 'Images')
    if os.path.isdir(padrao):
        return padrao
    return _procurar(lambda r, p, a: '00000.ppm' in a and '00001.ppm' in a, 'a pasta com as fotos de teste')


def listar_treino():
    """Caminhos e respostas do treino: cada placa tem sua pasta, e o nome da pasta é a resposta."""
    pasta = _pasta_treino()
    print('   treino:', os.path.abspath(pasta))
    caminhos, respostas = [], []
    for classe in sorted(os.listdir(pasta)):
        pasta_classe = os.path.join(pasta, classe)
        if not os.path.isdir(pasta_classe):
            continue
        for arquivo in os.listdir(pasta_classe):
            if arquivo.endswith('.ppm'):
                caminhos.append(os.path.join(pasta_classe, arquivo))
                respostas.append(int(classe))
    return np.array(caminhos), np.array(respostas)


def listar_teste():
    """Caminhos e respostas do teste: todas as fotos numa pasta, respostas na planilha CSV."""
    pasta = _pasta_teste()
    planilha = _csv_teste()
    print('   teste: ', os.path.abspath(pasta))
    caminhos, respostas = [], []
    with open(planilha) as f:
        for linha in csv.DictReader(f, delimiter=';'):
            caminhos.append(os.path.join(pasta, linha['Filename']))
            respostas.append(int(linha['ClassId']))
    return np.array(caminhos), np.array(respostas)


def abrir_varias(caminhos, rotulo):
    fotos = []
    for i, c in enumerate(caminhos, 1):
        fotos.append(abrir_imagem(c))
        if i % 500 == 0 or i == len(caminhos):
            print(f'\r   {rotulo}: {i}/{len(caminhos)} fotos', end='', flush=True)
    print()
    return np.array(fotos)


def amostrar(X, y, n_por_classe):
    """Sorteia até n_por_classe itens de cada placa (sorteio sempre igual: semente 42)."""
    rng = np.random.default_rng(42)
    escolhidos = []
    for classe in np.unique(y):
        indices = np.where(y == classe)[0]
        n = min(n_por_classe, len(indices))
        escolhidos.extend(rng.choice(indices, n, replace=False))
    escolhidos = np.array(escolhidos)
    rng.shuffle(escolhidos)
    return X[escolhidos], y[escolhidos]


def carregar_amostra():
    """Função usada pelo resto do projeto.
    Se o .npz já existe, só abre. Se não, baixa a base, sorteia a amostra e salva o .npz.
    O sorteio é feito sobre a LISTA de arquivos, e só as fotos sorteadas são abertas
    (~10 mil em vez de ~52 mil). A amostra é a mesma que sortear depois de abrir tudo."""
    if os.path.exists(ARQUIVO_NPZ):
        d = np.load(ARQUIVO_NPZ)
        return d['X_treino'], d['y_treino'], d['X_teste'], d['y_teste']

    baixar()
    print('Listando arquivos e sorteando a amostra...')
    c_treino, y_treino = amostrar(*listar_treino(), N_TREINO)
    c_teste, y_teste = amostrar(*listar_teste(), N_TESTE)

    print('Abrindo e redimensionando as fotos sorteadas:')
    X_treino = abrir_varias(c_treino, 'treino')
    X_teste = abrir_varias(c_teste, 'teste ')

    # Sequência ("track") de cada foto de treino: o GTSRB tem ~30 quadros seguidos da MESMA
    # placa física, e o nome do arquivo é <sequência>_<quadro>.ppm. Guardamos isso para a
    # validação cruzada não separar quadros quase idênticos entre treino e validação.
    g_treino = np.array([y * 1000 + int(os.path.basename(c).split('_')[0]) for c, y in zip(c_treino, y_treino)])

    np.savez_compressed(ARQUIVO_NPZ, X_treino=X_treino, y_treino=y_treino,
                        X_teste=X_teste, y_teste=y_teste, g_treino=g_treino)
    return X_treino, y_treino, X_teste, y_teste


def carregar_grupos():
    """Sequência (placa física) de cada foto de treino, ou None se o .npz for de uma versão antiga."""
    d = np.load(ARQUIVO_NPZ)
    return d['g_treino'] if 'g_treino' in d.files else None


if __name__ == '__main__':
    X_treino, y_treino, X_teste, y_teste = carregar_amostra()
    print('Treino:', X_treino.shape, '| Teste:', X_teste.shape)
    print('Fotos por placa no treino: mínimo', np.bincount(y_treino).min(), '| máximo', np.bincount(y_treino).max())
    print('Fotos por placa no teste:  mínimo', np.bincount(y_teste).min(), '| máximo', np.bincount(y_teste).max())
    g = carregar_grupos()
    if g is None:
        print('AVISO: este .npz não tem as sequências (g_treino). Apague-o e rode de novo para gerá-las.')
    else:
        print('Sequências (placas físicas) distintas no treino:', len(np.unique(g)))
    print(f'Tamanho do arquivo: {os.path.getsize(ARQUIVO_NPZ) / 1e6:.1f} MB')
