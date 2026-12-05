import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog

def pixels(X):
    return X.reshape(len(X), -1) / 255.0

def hog_uma_foto(foto):
    cinza = rgb2gray(foto)
    return hog(cinza,
               orientations=9,
               pixels_per_cell=(8, 8),
               cells_per_block=(2, 2),
               block_norm='L2-Hys')


def extrair_hog(X):
    return np.array([hog_uma_foto(foto) for foto in X])

def cor_uma_foto(foto, n_faixas=16):
    partes = []
    for canal in range(3):
        contagem, _ = np.histogram(foto[:, :, canal], bins=n_faixas, range=(0, 256))
        partes.append(contagem / contagem.sum())
    return np.concatenate(partes)


def extrair_cor(X):
    return np.array([cor_uma_foto(foto) for foto in X])

def extrair_hog_cor(X):
    return np.hstack([extrair_hog(X), extrair_cor(X)])

if __name__ == '__main__':
    import time
    from dados import carregar_amostra

    X_treino, y_treino, X_teste, y_teste = carregar_amostra()
    amostra = X_treino[:100]

    for nome, funcao in [('pixels', pixels), ('HOG', extrair_hog),
                         ('cor', extrair_cor), ('HOG + cor', extrair_hog_cor)]:
        inicio = time.time()
        F = funcao(amostra)
        print(f'{nome:10s} -> {F.shape[1]:5d} números por foto  ({time.time() - inicio:.2f}s para 100 fotos)')