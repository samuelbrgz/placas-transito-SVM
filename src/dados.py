import os
import csv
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

def baixar():
    """Baixa e descompacta a base GTSRB (só na primeira vez)."""
    os.makedirs(PASTA, exist_ok=True)
    for nome in ARQUIVOS:
        caminho = os.path.join(PASTA, nome)
        if not os.path.exists(caminho):
            print('Baixando', nome, '...')
            urllib.request.urlretrieve(URL + nome, caminho)
            with zipfile.ZipFile(caminho) as z:
                z.extractall(PASTA)


def abrir_imagem(caminho):
    """Abre uma foto, garante 3 cores (RGB), redimensiona e devolve como array."""
    img = Image.open(caminho).convert('RGB').resize((TAM, TAM))
    return np.array(img)


def carregar_treino():
    """Fotos de treino: cada placa tem sua pasta, e o nome da pasta é a resposta."""
    pasta = os.path.join(PASTA, 'GTSRB', 'Training')
    fotos, respostas = [], []
    for classe in sorted(os.listdir(pasta)):
        pasta_classe = os.path.join(pasta, classe)
        if not os.path.isdir(pasta_classe):
            continue
        for arquivo in os.listdir(pasta_classe):
            if arquivo.endswith('.ppm'):
                fotos.append(abrir_imagem(os.path.join(pasta_classe, arquivo)))
                respostas.append(int(classe))
    return np.array(fotos), np.array(respostas)


def carregar_teste():
    """Fotos de teste: todas numa pasta, e as respostas vêm da planilha CSV."""
    pasta = os.path.join(PASTA, 'GTSRB', 'Final_Test', 'Images')
    fotos, respostas = [], []
    with open(os.path.join(PASTA, 'GT-final_test.csv')) as f:
        for linha in csv.DictReader(f, delimiter=';'):
            fotos.append(abrir_imagem(os.path.join(pasta, linha['Filename'])))
            respostas.append(int(linha['ClassId']))
    return np.array(fotos), np.array(respostas)

def amostrar(X, y, n_por_classe):
    """Sorteia até n_por_classe fotos de cada placa (sorteio sempre igual: semente 42)."""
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
    Se o .npz já existe, só abre. Se não, baixa a base, sorteia a amostra e salva o .npz."""
    if os.path.exists(ARQUIVO_NPZ):
        d = np.load(ARQUIVO_NPZ)
        return d['X_treino'], d['y_treino'], d['X_teste'], d['y_teste']

    baixar()
    X_treino, y_treino = carregar_treino()
    X_teste, y_teste = carregar_teste()

    X_treino, y_treino = amostrar(X_treino, y_treino, N_TREINO)
    X_teste, y_teste = amostrar(X_teste, y_teste, N_TESTE)

    np.savez_compressed(ARQUIVO_NPZ, X_treino=X_treino, y_treino=y_treino,
                        X_teste=X_teste, y_teste=y_teste)
    return X_treino, y_treino, X_teste, y_teste

if __name__ == '__main__':
    X_treino, y_treino, X_teste, y_teste = carregar_amostra()
    print('Treino:', X_treino.shape, '| Teste:', X_teste.shape)
    print('Fotos por placa no treino: mínimo', np.bincount(y_treino).min(), '| máximo', np.bincount(y_treino).max())
    print('Fotos por placa no teste:  mínimo', np.bincount(y_teste).min(), '| máximo', np.bincount(y_teste).max())
    print(f'Tamanho do arquivo: {os.path.getsize(ARQUIVO_NPZ) / 1e6:.1f} MB')