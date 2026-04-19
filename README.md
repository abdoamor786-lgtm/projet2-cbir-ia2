# Projet 2 — CBIR avec Classification Automatique
**IA2 : Vision artificielle et reconnaissance de formes**

---

## Structure du projet

```
projet2/
├── dataset/                      ← Dossier des images (fourni)
│   ├── bear/
│   ├── bee/
│   ├── ...
│   └── duck/
├── descripteurs.py               ← Extraction RGB (GLCM, Haralick, BiT, Concat)
├── extraction.py                 ← Génère les fichiers .npy
├── classification.py             ← Entraîne et compare RF / DT / SVM
├── distances.py                  ← Distances + fonction de recherche CBIR
├── app.py                        ← Application Web Streamlit
├── requirements.txt
└── README.md
```

Après exécution :
```
├── Signatures_glcm.npy
├── Signatures_haralick.npy
├── Signatures_bitdesc.npy
├── Signatures_concat.npy
├── meilleur_modele.pkl
├── meilleur_modele_infos.json
└── confusion_*.png               ← Matrices de confusion
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Étapes d'exécution

### Étape 1 — Extraction des caractéristiques

```bash
python extraction.py
```

Génère 4 fichiers `.npy` (un par type de descripteur).
Chaque ligne contient : `[features..., nom_classe, chemin_relatif]`

| Descripteur | Dimensions | Description                    |
|-------------|-----------|-------------------------------|
| GLCM        | 18        | 6 propriétés × 3 canaux RGB   |
| Haralick    | 39        | 13 propriétés × 3 canaux RGB  |
| BiTDesc     | 42        | 14 propriétés × 3 canaux RGB  |
| Concat      | 99        | GLCM + Haralick + BiT combinés|

### Étape 2 — Classification et comparaison des modèles

```bash
python classification.py
```

- Entraîne **Random Forest**, **Decision Tree** et **SVM** sur chacun des 4 descripteurs.
- Affiche le tableau comparatif (accuracy, précision, recall, F1-score).
- Sauvegarde les matrices de confusion en `.png`.
- Sauvegarde le **meilleur modèle** dans `meilleur_modele.pkl`.

### Étape 3 — Lancer l'application Web

```bash
streamlit run app.py
```

---

## Fonctionnement de l'application

1. **Téléverser** une image requête (JPG, PNG, BMP).
2. Le modèle sauvegardé **prédit automatiquement la classe** de l'image.
3. Choisir dans la barre latérale :
   - le **descripteur** (glcm, haralick, bitdesc, concat)
   - la **mesure de distance** (euclidienne, canberra, cosinus)
   - le **nombre K** d'images similaires à afficher
   - activer/désactiver le **filtre par classe** (CBIR hybride)
4. Cliquer sur **Lancer la Recherche**.

---

## Distances implémentées

| Distance     | Formule                                              |
|-------------|------------------------------------------------------|
| Euclidienne  | `√Σ(v1ᵢ − v2ᵢ)²`                                   |
| Canberra     | `Σ |v1ᵢ − v2ᵢ| / (|v1ᵢ| + |v2ᵢ|)`                 |
| Cosinus      | `1 − (v1·v2) / (‖v1‖ × ‖v2‖)`                      |

---

## Classes du dataset (20 animaux)

bear · bee · beetle · bison · boar · butterfly · cat · caterpillar ·
chimpanzee · cockroach · cow · coyote · crab · crow · deer · dog ·
dolphin · donkey · dragonfly · duck
