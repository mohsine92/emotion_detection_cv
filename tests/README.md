# Tests rapides

Les tests de la mission 02 sont dans `test_preprocessing.py`, ceux de la mission 03 dans `test_conversion.py`, ceux de la mission 04 dans `test_pca.py` et ceux de la mission 06 dans `test_evaluation.py`. `test_integration.py` enchaîne toutes les missions. Ils utilisent des images temporaires et ne nécessitent pas FER2013. Les autres missions ajouteront leurs tests avec leurs fonctions.

- Mission 02 : image synthétique -> tenseur (1, 48, 48), valeurs [0, 1] ; séparation sans chevauchement et reproductible.
- Mission 03 : petits lots -> X de forme (n, 2304), y de forme (n,), association image/label conservée.
- Mission 04 : données synthétiques -> formes réduites cohérentes ; validation/test ne réajustent pas la PCA. Un petit nombre de composantes suffit pour ce test.
- Mission 05 : petit jeu synthétique multiclasses -> fit/predict fonctionne, probabilités valides. Ne pas imposer un seuil arbitraire d'accuracy sur FER2013.
- Mission 06 : labels connus -> métriques et matrice de confusion cohérentes ; pas de fuite du test ; cartes de poids qui redonnent les scores du modèle ; bootstrap et McNemar ; chargement du test officiel.
- Intégration (`test_integration.py`) : petit dossier d'images -> missions 02 à 06, sans Kaggle ni entraînement complet.

Les tests qui demandent PyTorch sont ignorés (« skipped ») s'il n'est pas installé ; la CI l'installe et les lance.

Commande depuis la racine : `python -m unittest discover -s tests -p "test_*.py" -v`.
Imports : `from src.emotion_detection import conversion`, par exemple.
Déclarer les dépendances des tests dans requirements-dev.txt.
