import os
import json
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

# ---------------------------------------------------------------
# Partie 1 : Classification et étude comparative
# Descripteurs : GLCM, Haralick, BiTDesc, Concaténation (RGB)
# Modèles      : Random Forest, Decision Tree, SVM
# ---------------------------------------------------------------

DESCRIPTEURS_FICHIERS = {
    'glcm':     'Signatures_glcm.npy',
    'haralick': 'Signatures_haralick.npy',
    'bitdesc':  'Signatures_bitdesc.npy',
    'concat':   'Signatures_concat.npy',
}


def charger_donnees(fichier_npy):
    """
    Charge le fichier .npy créé par extraction.py.
    Format attendu : [features..., nom_classe, chemin_relatif]
    Retourne X (features), y (labels numériques), classes (liste triée des noms).

    Note : numpy sauvegarde les lignes mixtes (float + str) comme un tableau
    1D d'objets. On itère donc ligne par ligne pour extraire features et labels.
    """
    Signatures = np.load(fichier_npy, allow_pickle=True)

    liste_features   = []
    liste_classes    = []

    for ligne in Signatures:
        # Chaque ligne est une liste Python ou un tableau 1D object
        ligne = list(ligne)
        nom_classe = ligne[-2]       # avant-dernière colonne = nom de la classe
        features   = ligne[:-2]      # toutes les colonnes sauf les 2 dernières
        liste_features.append([float(x) for x in features])
        liste_classes.append(nom_classe)

    X            = np.array(liste_features, dtype=float)
    noms_classes = np.array(liste_classes)

    classes    = sorted(set(noms_classes))
    dict_class = {cls: idx for idx, cls in enumerate(classes)}
    y          = np.array([dict_class[c] for c in noms_classes])

    return X, y, classes


def afficher_et_sauvegarder_matrice(cm, noms_classes, nom_modele, nom_desc):
    """Affiche et sauvegarde la matrice de confusion."""
    plt.figure(figsize=(12, 9))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=noms_classes,
                yticklabels=noms_classes)
    plt.title(f'Matrice de Confusion — {nom_modele} ({nom_desc})')
    plt.ylabel('Classe Réelle')
    plt.xlabel('Classe Prédite')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    nom_fichier = f'confusion_{nom_modele}_{nom_desc}.png'
    plt.savefig(nom_fichier)
    plt.close()
    print(f'Matrice sauvegardée : {nom_fichier}')


def evaluer_modele(modele, X_test, y_test, nom_modele, noms_classes, nom_desc):
    """
    Évalue un modèle entraîné et affiche les métriques.
    Retourne un dictionnaire de résultats.
    """
    y_pred = modele.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    print(f'\n--- {nom_modele} | Descripteur : {nom_desc} ---')
    print(f'  Accuracy  : {acc:.4f}')
    print(f'  Précision : {prec:.4f}')
    print(f'  Recall    : {rec:.4f}')
    print(f'  F1-Score  : {f1:.4f}')

    afficher_et_sauvegarder_matrice(cm, noms_classes, nom_modele, nom_desc)

    return {
        'modele':      nom_modele,
        'descripteur': nom_desc,
        'accuracy':    acc,
        'precision':   prec,
        'recall':      rec,
        'f1':          f1,
        'objet':       modele,
    }


def main():
    tous_resultats = []

    for nom_desc, fichier in DESCRIPTEURS_FICHIERS.items():
        if not os.path.exists(fichier):
            print(f'[ATTENTION] {fichier} introuvable — exécutez extraction.py d\'abord.')
            continue

        print('\n' + '=' * 60)
        print(f'  Descripteur : {nom_desc.upper()}')
        print('=' * 60)

        X, y, noms_classes = charger_donnees(fichier)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f'Train : {len(X_train)} images | Test : {len(X_test)} images')

        # ---- Random Forest ----
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        tous_resultats.append(
            evaluer_modele(rf, X_test, y_test, 'RandomForest', noms_classes, nom_desc)
        )

        # ---- Decision Tree ----
        dt = DecisionTreeClassifier(random_state=42)
        dt.fit(X_train, y_train)
        tous_resultats.append(
            evaluer_modele(dt, X_test, y_test, 'DecisionTree', noms_classes, nom_desc)
        )

        # ---- SVM ----
        svm = SVC(kernel='rbf', random_state=42)
        svm.fit(X_train, y_train)
        tous_resultats.append(
            evaluer_modele(svm, X_test, y_test, 'SVM', noms_classes, nom_desc)
        )

    if not tous_resultats:
        print('Aucun résultat — vérifiez que les fichiers .npy existent.')
        return

    # ---- Tableau comparatif ----
    print('\n' + '=' * 60)
    print('  TABLEAU COMPARATIF')
    print('=' * 60)
    print(f'{"Modèle":<15} {"Descripteur":<12} {"Accuracy":>10} {"Précision":>10} {"Recall":>8} {"F1":>8}')
    print('-' * 65)
    for r in tous_resultats:
        print(f'{r["modele"]:<15} {r["descripteur"]:<12} {r["accuracy"]:>10.4f} '
              f'{r["precision"]:>10.4f} {r["recall"]:>8.4f} {r["f1"]:>8.4f}')

    # ---- Sauvegarder le meilleur modèle ----
    meilleur = max(tous_resultats, key=lambda x: x['accuracy'])

    print('\n' + '=' * 60)
    print('  MEILLEUR MODÈLE')
    print('=' * 60)
    print(f'  Modèle      : {meilleur["modele"]}')
    print(f'  Descripteur : {meilleur["descripteur"]}')
    print(f'  Accuracy    : {meilleur["accuracy"]:.4f}')

    joblib.dump(meilleur['objet'], 'meilleur_modele.pkl')
    print('\nModèle sauvegardé : meilleur_modele.pkl')

    # Sauvegarder les métadonnées (sans l'objet modèle)
    Signatures = np.load(DESCRIPTEURS_FICHIERS[meilleur['descripteur']], allow_pickle=True)
    noms_classes = sorted(set(Signatures[:, -2]))

    infos = {
        'modele':      meilleur['modele'],
        'descripteur': meilleur['descripteur'],
        'accuracy':    meilleur['accuracy'],
        'precision':   meilleur['precision'],
        'recall':      meilleur['recall'],
        'f1':          meilleur['f1'],
        'classes':     noms_classes,
    }
    with open('meilleur_modele_infos.json', 'w') as f:
        json.dump(infos, f, indent=2)
    print('Infos sauvegardées : meilleur_modele_infos.json')


if __name__ == '__main__':
    main()
