"""Test d'intégration : les six missions enchaînées sur un petit jeu d'images.

Dossier d'images -> PyTorch (02) -> NumPy (03) -> PCA (04) -> LogReg (05)
-> évaluation (06). Aucune donnée Kaggle, quelques secondes sur un CPU.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

TORCH_DISPONIBLE = importlib.util.find_spec("torch") is not None
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


@unittest.skipUnless(TORCH_DISPONIBLE, "PyTorch n'est pas installé")
class TestPipelineComplet(unittest.TestCase):

    def setUp(self):
        from PIL import Image

        dossier = tempfile.TemporaryDirectory()
        self.addCleanup(dossier.cleanup)
        self.dossier_train = Path(dossier.name) / "data" / "train"
        generateur = np.random.default_rng(0)
        # Chaque émotion = une bande claire à une hauteur différente + du bruit.
        for indice, nom in enumerate(EMOTIONS):
            (self.dossier_train / nom).mkdir(parents=True)
            for numero in range(15):
                image = generateur.normal(60, 15, size=(48, 48))
                image[6 * indice:6 * indice + 6, :] += 120
                image = np.clip(image, 0, 255).astype(np.uint8)
                Image.fromarray(image).save(self.dossier_train / nom / f"{numero}.png")

    def test_pipeline_des_six_missions(self):
        from src.emotion_detection import evaluation as ev
        from src.emotion_detection.conversion import convertir_donnees
        from src.emotion_detection.pca import reduire_donnees
        from src.emotion_detection.preprocessing import preparer_donnees
        from src.emotion_detection.training import entrainer_logreg

        train_ds, val_ds, test_ds, class_to_idx = preparer_donnees(self.dossier_train)
        X_train, y_train, X_val, y_val, X_test, y_test = convertir_donnees(
            train_ds, val_ds, test_ds
        )
        pca, X_train_pca, X_val_pca, X_test_pca = reduire_donnees(
            X_train, X_val, X_test, n_composantes=10
        )
        clf = entrainer_logreg(X_train_pca, y_train, grille_c=[0.1, 1])

        noms = ev.noms_classes(class_to_idx)
        y_pred, y_proba, metriques = ev.evaluer(clf, X_test_pca, y_test)

        # Les trois ensembles sont disjoints et couvrent les 105 images.
        self.assertEqual(len(y_train) + len(y_val) + len(y_test), 105)
        # Le test n'a servi ni à la PCA ni au modèle.
        self.assertEqual(pca.n_samples_, len(X_train))
        self.assertEqual(y_pred.shape, y_test.shape)
        np.testing.assert_allclose(y_proba.sum(axis=1), 1.0, atol=1e-6)
        self.assertEqual(ev.matrice_confusion(y_test, y_pred).sum(), len(y_test))
        self.assertEqual(len(noms), 7)
        # Motifs très faciles : le pipeline doit presque tout reconnaître.
        self.assertGreater(metriques["accuracy"], 0.8)


if __name__ == "__main__":
    unittest.main()
