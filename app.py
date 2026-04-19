import os
import json
import tempfile

import numpy as np
import cv2
import joblib
import streamlit as st
from PIL import Image

from descripteurs import glcm_RGB, haralick_feat_RGB, bitdesc_feat_RGB, concat_rgb
from distances import RechercheImagesSimilaires

# ---------------------------------------------------------------
# Configuration de la page
# ---------------------------------------------------------------
st.set_page_config(
    page_title='CBIR — Recherche d\'Images par le Contenu',
    page_icon='🔍',
    layout='wide',
)

# ---------------------------------------------------------------
# Correspondances descripteurs
# ---------------------------------------------------------------
DESCRIPTEURS_FONCTIONS = {
    'glcm':     glcm_RGB,
    'haralick': haralick_feat_RGB,
    'bitdesc':  bitdesc_feat_RGB,
    'concat':   concat_rgb,
}

DESCRIPTEURS_FICHIERS = {
    'glcm':     'Signatures_glcm.npy',
    'haralick': 'Signatures_haralick.npy',
    'bitdesc':  'Signatures_bitdesc.npy',
    'concat':   'Signatures_concat.npy',
}

DISTANCES = ['euclidienne', 'canberra', 'cosinus']

# ---------------------------------------------------------------
# Chargement mis en cache (évite de recharger à chaque interaction)
# ---------------------------------------------------------------
@st.cache_resource
def charger_modele():
    """Charge le meilleur modèle de classification sauvegardé."""
    modele = joblib.load('meilleur_modele.pkl')
    with open('meilleur_modele_infos.json', 'r') as f:
        infos = json.load(f)
    return modele, infos


@st.cache_resource
def charger_signatures(descripteur):
    """Charge les signatures .npy correspondant au descripteur choisi."""
    fichier = DESCRIPTEURS_FICHIERS[descripteur]
    return np.load(fichier, allow_pickle=True)


# ---------------------------------------------------------------
# Prédiction de la classe d'une image requête
# ---------------------------------------------------------------
def predire_classe(chemin_image, modele, infos_modele):
    """
    Extrait les caractéristiques de l'image avec le descripteur
    utilisé lors de l'entraînement, puis prédit sa classe.
    """
    desc_modele = infos_modele['descripteur']
    fonction    = DESCRIPTEURS_FONCTIONS[desc_modele]
    carac       = fonction(chemin_image)

    X = np.array(carac).reshape(1, -1)
    idx_predit  = modele.predict(X)[0]
    noms_classes = infos_modele['classes']
    classe_predite = noms_classes[idx_predit]

    return classe_predite, carac


# ---------------------------------------------------------------
# Interface — En-tête
# ---------------------------------------------------------------
st.title('🔍 Système CBIR avec Classification Automatique')
st.markdown(
    'Téléversez une image — le système **prédit sa classe** automatiquement, '
    'puis **recherche les images les plus similaires** dans la base de données.'
)
st.markdown('---')

# ---------------------------------------------------------------
# Sidebar — Paramètres
# ---------------------------------------------------------------
st.sidebar.header('⚙️ Paramètres de Recherche')

desc_cbir = st.sidebar.selectbox(
    'Descripteur pour la recherche CBIR',
    list(DESCRIPTEURS_FONCTIONS.keys()),
    help='Descripteur utilisé pour comparer les images lors de la recherche.'
)

distance_choisie = st.sidebar.selectbox(
    'Mesure de distance',
    DISTANCES,
    help='Euclidienne, Canberra ou Cosinus.'
)

K = st.sidebar.slider(
    'Nombre d\'images similaires (K)',
    min_value=1, max_value=20, value=10
)

utiliser_filtre_classe = st.sidebar.checkbox(
    'Filtrer par classe prédite',
    value=True,
    help='Si activé, la recherche est limitée aux images de la classe prédite (CBIR hybride).'
)

st.sidebar.markdown('---')
st.sidebar.info(
    '**Étapes à suivre :**\n'
    '1. Exécuter `extraction.py`\n'
    '2. Exécuter `classification.py`\n'
    '3. Lancer cette application\n'
    '4. Téléverser une image et cliquer sur **Rechercher**'
)

# ---------------------------------------------------------------
# Zone principale — Upload de l'image requête
# ---------------------------------------------------------------
st.subheader('📁 Image Requête')
image_uploadee = st.file_uploader(
    'Choisir une image (JPG, PNG, BMP)',
    type=['jpg', 'jpeg', 'png', 'bmp']
)

if image_uploadee is not None:

    # Sauvegarder l'image dans un fichier temporaire
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
        tmp.write(image_uploadee.read())
        chemin_tmp = tmp.name

    # ---- Affichage de l'image requête + prédiction ----
    col_img, col_pred = st.columns([1, 2])

    with col_img:
        st.subheader('Image téléversée')
        img_pil = Image.open(chemin_tmp)
        st.image(img_pil, use_column_width=True)

    with col_pred:
        st.subheader('🤖 Prédiction de Classe')

        classe_predite = None

        try:
            modele, infos_modele = charger_modele()

            with st.spinner('Classification en cours...'):
                classe_predite, carac_pour_modele = predire_classe(
                    chemin_tmp, modele, infos_modele
                )

            st.success(f'**Classe prédite : {classe_predite.upper()}**')

            # Métriques du modèle
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Modèle',      infos_modele['modele'])
            m2.metric('Accuracy',    f'{infos_modele["accuracy"]:.2%}')
            m3.metric('F1-Score',    f'{infos_modele["f1"]:.2%}')
            m4.metric('Descripteur', infos_modele['descripteur'].upper())

        except FileNotFoundError:
            st.error(
                '⚠️ Fichiers du modèle introuvables. '
                'Exécutez d\'abord `extraction.py` puis `classification.py`.'
            )
        except Exception as e:
            st.error(f'Erreur lors de la classification : {e}')

    # ---- Bouton de recherche CBIR ----
    st.markdown('---')
    st.subheader(
        f'🔎 Recherche CBIR  —  '
        f'Descripteur : `{desc_cbir}` | Distance : `{distance_choisie}` | K = `{K}`'
    )

    if st.button('🚀 Lancer la Recherche', use_container_width=True):

        fichier_sig = DESCRIPTEURS_FICHIERS[desc_cbir]
        if not os.path.exists(fichier_sig):
            st.error(
                f'⚠️ Fichier `{fichier_sig}` introuvable. '
                f'Exécutez `extraction.py` d\'abord.'
            )
        else:
            try:
                # Extraire les features de la requête avec le descripteur CBIR
                with st.spinner('Extraction des caractéristiques de la requête...'):
                    carac_requete = DESCRIPTEURS_FONCTIONS[desc_cbir](chemin_tmp)

                # Charger les signatures de la base de données
                with st.spinner(f'Chargement de {fichier_sig}...'):
                    signatures = charger_signatures(desc_cbir)

                # Définir le filtre de classe
                filtre = classe_predite if utiliser_filtre_classe else None
                if filtre:
                    nb_dans_classe = sum(1 for s in signatures if list(s)[-2] == filtre)
                    st.info(
                        f'Recherche limitée à la classe **{filtre}** '
                        f'({nb_dans_classe} images dans la base).'
                    )
                else:
                    st.info('Recherche sur toute la base de données (sans filtre de classe).')

                # Recherche des images similaires
                with st.spinner('Recherche en cours...'):
                    resultats = RechercheImagesSimilaires(
                        bdd_signature=signatures,
                        requete=carac_requete,
                        distance_nom=distance_choisie,
                        K=K,
                        classe_filtre=filtre,
                    )

                # ---- Affichage des résultats ----
                if resultats:
                    st.success(f'{len(resultats)} images similaires trouvées.')
                    st.markdown('#### Résultats')

                    NB_COLONNES = 5
                    for i in range(0, len(resultats), NB_COLONNES):
                        cols = st.columns(NB_COLONNES)
                        for j, (dist, cls, chemin) in enumerate(resultats[i:i + NB_COLONNES]):
                            with cols[j]:
                                try:
                                    img_res = Image.open(chemin)
                                    st.image(
                                        img_res,
                                        caption=f'{cls}\nDist : {dist:.4f}',
                                        use_column_width=True,
                                    )
                                except Exception:
                                    st.warning(f'Image introuvable :\n{chemin}')
                else:
                    st.warning('Aucun résultat trouvé pour les paramètres sélectionnés.')

            except Exception as e:
                st.error(f'Erreur lors de la recherche : {e}')

    # Nettoyer le fichier temporaire
    try:
        os.unlink(chemin_tmp)
    except Exception:
        pass

else:
    # Message d'accueil si aucune image n'est uploadée
    st.info('👆 Téléversez une image pour commencer la recherche.')
