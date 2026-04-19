import numpy as np
from scipy.spatial import distance

# ---------------------------------------------------------------
# Fonctions de distance (basées sur le code du prof)
# + distance cosinus ajoutée pour le projet CBIR
# ---------------------------------------------------------------

def euclidienne(v1, v2):
    v1 = np.array(v1).astype(float)
    v2 = np.array(v2).astype(float)
    dist = np.sqrt(np.sum((v1 - v2) ** 2))
    return dist


def canberra(v1, v2):
    return distance.canberra(v1, v2)


def cosinus(v1, v2):
    """Distance cosinus : 0 = identiques, 1 = orthogonaux."""
    v1 = np.array(v1).astype(float)
    v2 = np.array(v2).astype(float)
    return distance.cosine(v1, v2)


# ---------------------------------------------------------------
# Recherche CBIR
# ---------------------------------------------------------------

def RechercheImagesSimilaires(bdd_signature, requete, distance_nom='euclidienne',
                               K=10, classe_filtre=None):
    """
    Recherche les K images les plus similaires dans la base de données.

    Paramètres
    ----------
    bdd_signature  : np.array — signatures chargées depuis un fichier .npy
                     Format : [features..., nom_classe, chemin_relatif]
    requete        : list — vecteur de caractéristiques de l'image requête
    distance_nom   : str  — 'euclidienne', 'canberra' ou 'cosinus'
    K              : int  — nombre d'images à retourner
    classe_filtre  : str  — si fourni, limite la recherche à cette classe
                     (amélioration CBIR par prédiction de classe)

    Retourne
    --------
    Liste de tuples (distance, nom_classe, chemin_relatif) triés par distance croissante.
    """
    fonctions_distance = {
        'euclidienne': euclidienne,
        'canberra':    canberra,
        'cosinus':     cosinus,
    }
    calcul_distance = fonctions_distance.get(distance_nom, euclidienne)

    resultats = []
    for signature in bdd_signature:
        # numpy sauvegarde les lignes mixtes comme un tableau 1D d'objets
        ligne      = list(signature)
        class_name = ligne[-2]
        chemin     = ligne[-1]
        carac_bdd  = np.array(ligne[:-2], dtype=float)

        # Filtrer par classe prédite si demandé
        if classe_filtre is not None and class_name != classe_filtre:
            continue

        dist = calcul_distance(requete, carac_bdd)
        resultats.append((dist, class_name, chemin))

    resultats.sort(key=lambda x: x[0])
    return resultats[:K]
