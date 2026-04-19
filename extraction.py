import os
import numpy as np

from descripteurs import glcm_RGB, haralick_feat_RGB, bitdesc_feat_RGB, concat_rgb

# ---------------------------------------------------------------
# Extraction des caractéristiques de toutes les images du dataset
# et sauvegarde dans des fichiers .npy.
# Format de chaque ligne : [features..., nom_classe, chemin_relatif]
# ---------------------------------------------------------------

def extraction(chemin_dossier, descripteur, nom_fichier):
    """
    Parcourt le dossier dataset, extrait les caractéristiques de chaque image
    avec le descripteur fourni, et sauvegarde le résultat dans un fichier .npy.
    """
    list_carateristique = []

    for root, _, files in os.walk(chemin_dossier):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                path          = os.path.join(root, file)
                path_relative = os.path.relpath(path)
                class_name    = os.path.basename(os.path.dirname(path))

                try:
                    carac = descripteur(path)
                    list_carateristique.append(carac + [class_name, path_relative])
                    print(f'[{class_name}] {file}  →  {len(carac)} features')
                except Exception as e:
                    print(f'ERREUR [{file}] : {e}')

    Signatures = np.array(list_carateristique, dtype=object)
    np.save(nom_fichier, Signatures)
    print(f'\nSauvegardé : {nom_fichier}  ({len(Signatures)} images)\n')


def main():
    print('=' * 50)
    print('Extraction GLCM RGB (18 features)')
    print('=' * 50)
    extraction('dataset', glcm_RGB, 'Signatures_glcm.npy')

    print('=' * 50)
    print('Extraction Haralick RGB (39 features)')
    print('=' * 50)
    extraction('dataset', haralick_feat_RGB, 'Signatures_haralick.npy')

    print('=' * 50)
    print('Extraction BiTDesc RGB (42 features)')
    print('=' * 50)
    extraction('dataset', bitdesc_feat_RGB, 'Signatures_bitdesc.npy')

    print('=' * 50)
    print('Extraction Concaténation RGB (99 features)')
    print('=' * 50)
    extraction('dataset', concat_rgb, 'Signatures_concat.npy')


if __name__ == '__main__':
    main()
