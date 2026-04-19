# pip install scikit-image
# pip install mahotas
# pip install bitdesc

from skimage.feature import graycomatrix, graycoprops
from mahotas.features import haralick   # 13 descripteurs par canal
from BiT import bio_taxo                # 14 descripteurs par canal

import cv2
import numpy as np

# ---------------------------------------------------------------
# Descripteurs RGB : chaque canal (R, G, B) est traité séparément
# et les caractéristiques sont concaténées.
# ---------------------------------------------------------------

def glcm_RGB(chemin):
    """GLCM sur les 3 canaux RGB → 18 caractéristiques (6 x 3)."""
    data = cv2.imread(chemin)
    data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
    list_cara = []
    for i in range(3):
        canal = data[:, :, i]
        co_occurence  = graycomatrix(canal, [1], [np.pi/2], symmetric=False, normed=False)
        contrast      = graycoprops(co_occurence, 'contrast')[0, 0]
        homogeneity   = graycoprops(co_occurence, 'homogeneity')[0, 0]
        energy        = graycoprops(co_occurence, 'energy')[0, 0]
        dissimilarity = graycoprops(co_occurence, 'dissimilarity')[0, 0]
        correlation   = graycoprops(co_occurence, 'correlation')[0, 0]
        ASM           = graycoprops(co_occurence, 'ASM')[0, 0]
        features = [contrast, homogeneity, energy, correlation, dissimilarity, ASM]
        features = [float(x) for x in features]
        list_cara.extend(features)
    return list_cara


def haralick_feat_RGB(chemin):
    """Haralick sur les 3 canaux RGB → 39 caractéristiques (13 x 3)."""
    data = cv2.imread(chemin)
    data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
    list_cara = []
    for i in range(3):
        canal    = data[:, :, i]
        features = haralick(canal).mean(0).tolist()
        features = [float(x) for x in features]
        list_cara.extend(features)
    return list_cara


def bitdesc_feat_RGB(chemin):
    """BiT sur les 3 canaux RGB → 42 caractéristiques (14 x 3)."""
    data = cv2.imread(chemin)
    data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
    list_cara = []
    for i in range(3):
        canal    = data[:, :, i]
        features = bio_taxo(canal)
        features = [float(x) for x in features]
        list_cara.extend(features)
    return list_cara


def concat_rgb(chemin):
    """Concaténation GLCM + Haralick + BiT → 99 caractéristiques."""
    return glcm_RGB(chemin) + haralick_feat_RGB(chemin) + bitdesc_feat_RGB(chemin)
