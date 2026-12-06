# Mission 06 — Évaluation et conclusion

Branche : `mission/06-evaluation`

Responsable : AYMRIKNG.

Fichier : `src/emotion_detection/evaluation.py`

Dépend de : 05.

Livrable : y_pred, métriques, figures et analyse.

## Tâches et critères de réussite

- [x] Évaluer le modèle figé sur le jeu de test à la fin.
- [x] Produire accuracy, precision, recall, F1 et matrice de confusion avec les 7 classes.
- [x] Analyser les erreurs et limites en utilisant uniquement les résultats réellement obtenus.
- [x] Vérifier l'exécution complète du projet ; préparer le contenu qui sera transféré plus tard vers Colab.
- [x] Documenter comment exécuter et vérifier la contribution.
- [ ] Faire relire puis intégrer la Pull Request dans main.

Lire [les contrats communs](../CONTRATS.md) et [le guide de contribution](../../CONTRIBUTING.md).

## Ce que contient la mission

| Fichier | Rôle |
| --- | --- |
| `src/emotion_detection/evaluation.py` | Fonctions d'évaluation, figures et bonus. |
| `tests/test_evaluation.py` | 24 tests rapides de l'évaluation, dont 2 lancés seulement si PyTorch est installé. |
| `tests/test_integration.py` | Les missions 02 → 06 enchaînées sur un petit jeu d'images (lancé si PyTorch est installé). |
| `notebooks/Projet_LogReg.ipynb` | Notebook Colab complet, sections 1 à 7, qui appelle les modules de chaque mission. |

Règle suivie partout : **le test n'est utilisé qu'en section 6, une seule fois**, après tous les choix (PCA, C, hyperparamètres des autres modèles). Les autres modèles sont réglés par validation croisée sur le train.

## Fonctions principales

| Fonction | Rôle |
| --- | --- |
| `noms_classes(class_to_idx)` | Émotions en français, dans l'ordre des indices de la mission 02. |
| `evaluer(clf, X_test_pca, y_test)` | `y_pred`, `y_proba` et métriques. |
| `calculer_metriques` | Accuracy, accuracy équilibrée, F1 macro et pondéré, top-2 accuracy. |
| `rapport_classification` | Classification report (précision, rappel, F1, effectif) en tableau. |
| `matrice_confusion`, `tracer_matrices_confusion` | Matrice brute et matrice en % par ligne (la diagonale est le rappel). |
| `principales_confusions` | Les paires d'émotions les plus confondues. |
| `intervalle_bootstrap` | Intervalle de confiance à 95 % de l'accuracy. |
| `test_mcnemar` | Test exact de McNemar entre deux modèles évalués sur les mêmes images. |
| `afficher_erreurs` | Les erreurs les plus « sûres d'elles » du modèle. |
| `resume_resultats` | Résumé chiffré en Markdown pour la conclusion, recalculé à chaque exécution. |

## Bonus du sujet

Le sujet liste trois bonus. Tous sont traités dans la section 6 du notebook.

1. **Ajout de tests supplémentaires** (section 6.6)
   - `tests/test_evaluation.py` : métriques comparées à des valeurs calculées à la main, matrice de confusion cohérente, ligne vide sans NaN, émotion jamais prédite sans avertissement, absence de fuite du test (un modèle naïf appris sur le train), modèle déjà entraîné non réentraîné, bootstrap reproductible, McNemar, figures.
   - Un test mathématique : les cartes de poids ramenées en pixels redonnent **exactement** les scores du modèle.
   - `tests/test_integration.py` : premier test qui enchaîne toutes les missions.
   - Dans le notebook : la suite de tests est lancée (`python -m unittest`), puis des tests de cohérence vérifient les vrais résultats (ensembles disjoints, PCA ajustée sur le train, probabilités, accuracy = diagonale / total).
2. **Comparaison avec un autre modèle simple** (section 6.4)
   - Six modèles sont comparés sur les mêmes 150 composantes et le même test : classe majoritaire, Naive Bayes gaussien, LDA, k plus proches voisins, arbre de décision et forêt aléatoire. La LogReg `class_weight="balanced"` de la mission 05 est ajoutée au tableau.
   - Pour chaque modèle : temps d'entraînement, accuracy de validation et de test, accuracy équilibrée et F1 macro.
   - Le test de McNemar dit si l'écart avec le meilleur modèle d'un autre type est significatif.
3. **Visualisation des premières composantes PCA** (section 6.5)
   - Les 16 premières composantes de la PCA finale (fonction de la mission 04).
   - Les poids de la régression logistique ramenés en pixels : une carte 48 × 48 par émotion.
   - La variance expliquée comparée à l'utilité de chaque composante pour le classifieur.
   - Les visages moyens par émotion.

## Analyses complémentaires (section 6.7)

- **Courbe d'apprentissage** : la validation plafonne-t-elle quand on ajoute des images ?
- **Augmentation par effet miroir** : même C et même PCA, train doublé avec les images retournées. La variante est comparée sur la validation avant le test.
- **Test officiel FER2013** : `charger_test_officiel("data/test")` applique les mêmes transformations aux 7 178 images de `data/test`, jamais utilisées, puis `clf` est évalué sans changement.

## Pourquoi ramener les poids en pixels ?

Pour l'émotion *k*, la régression calcule `score_k = w_k · z + b_k`, avec `z = (x − moyenne) @ composantes.T`.
Donc `score_k = (w_k @ composantes) · (x − moyenne) + b_k`. Le vecteur `w_k @ composantes` a 2304 valeurs : c'est une image 48 × 48 qui montre quels pixels font monter le score de l'émotion. Le test `test_poids_en_pixels_redonnent_les_scores_du_modele` vérifie cette égalité.

## Exécuter

### Dans Colab (rendu)

Ouvrir `notebooks/Projet_LogReg.ipynb` dans Colab, puis **Exécution → Redémarrer et tout exécuter**. Le notebook clone le dépôt, télécharge FER2013 dans `./data` directement depuis l'API de Kaggle (dataset public : ni compte Kaggle ni `kaggle.json`), puis enchaîne les sections 1 à 7. Un processeur suffit ; il faut compter une quinzaine de minutes.

Avant le rendu : renommer le fichier `Projet_LogReg_NomPrenom.ipynb` et partager le lien en lecture seule.

### Depuis une autre mission

```python
from src.emotion_detection import evaluation as ev

noms = ev.noms_classes(class_to_idx)
y_pred, y_proba, metriques = ev.evaluer(clf, X_test_pca, y_test)
ev.rapport_classification(y_test, y_pred, noms)
ev.tracer_matrices_confusion(y_test, y_pred, noms)
```

## Vérifications rapides

```bash
python -m compileall -q src tests
python -m unittest discover -s tests -p "test_*.py" -v
```

Vérifications locales : Python 3.13, scikit-learn 1.9, sans PyTorch. Les 22 tests d'évaluation qui n'utilisent pas PyTorch passent en 2 secondes. Les tests qui demandent PyTorch (test officiel et intégration) passent dans la CI, qui l'installe.

Les sections 4 à 7 du notebook ont été exécutées sur des données simulées de la taille de FER2013 (20 096 / 4 306 / 4 307 images). Tout s'exécute sans erreur, et la section 6 prend moins de 2 minutes sur 2 processeurs. Les **chiffres réels** sont produits par l'exécution dans Colab : la conclusion les reprend automatiquement grâce à `resume_resultats`.

`pandas` a été ajouté à `requirements-dev.txt`. Il est utilisé par les missions 05 et 06, mais il manquait.
