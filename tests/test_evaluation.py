"""Vérifications rapides de l'évaluation (mission 06), sans télécharger FER2013."""

import importlib.util
import tempfile
import unittest
import warnings
from pathlib import Path

import matplotlib

# Les tests créent les figures en mémoire, sans ouvrir de fenêtre.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.emotion_detection import evaluation as ev

TORCH_DISPONIBLE = importlib.util.find_spec("torch") is not None
CLASS_TO_IDX = {"angry": 0, "disgust": 1, "fear": 2, "happy": 3,
                "neutral": 4, "sad": 5, "surprise": 6}
NOMS = ev.noms_classes(CLASS_TO_IDX)


def creer_images(nombre, graine, n_classes=7):
    """Images fictives 48 x 48 : un motif par classe + du bruit, dans [0, 1]."""
    generateur = np.random.default_rng(graine)
    motifs = np.random.default_rng(0).uniform(0.2, 0.8, size=(n_classes, 2304))
    y = np.arange(nombre) % n_classes
    X = motifs[y] + generateur.normal(0, 0.15, size=(nombre, 2304))
    return np.clip(X, 0, 1).astype(np.float32), y


def preparer_modele(n_composantes=5):
    """Petit pipeline complet : PCA ajustée sur le train + GridSearchCV LogReg."""
    X_train, y_train = creer_images(140, graine=1)
    X_test, y_test = creer_images(70, graine=2)
    pca = PCA(n_components=n_composantes, random_state=0).fit(X_train)
    clf = GridSearchCV(LogisticRegression(max_iter=1000), {"C": [0.1, 1]}, cv=3)
    clf.fit(pca.transform(X_train), y_train)
    return pca, clf, X_train, y_train, X_test, y_test


class TestOutils(unittest.TestCase):

    def test_noms_suivent_class_to_idx_et_sont_traduits(self):
        # Dictionnaire volontairement dans le désordre : seul l'indice compte.
        melange = {"sad": 1, "angry": 2, "joyeux_inconnu": 0}
        self.assertEqual(ev.noms_classes(melange), ["joyeux_inconnu", "tristesse", "colère"])
        self.assertEqual(ev.noms_classes(melange, francais=False),
                         ["joyeux_inconnu", "sad", "angry"])
        self.assertEqual(NOMS, ["colère", "dégoût", "peur", "joie", "neutre",
                                "tristesse", "surprise"])

    def test_extraire_logreg_depuis_gridsearch_et_pipeline(self):
        X, y = creer_images(70, graine=3)
        grille = GridSearchCV(LogisticRegression(max_iter=500), {"C": [1]}, cv=2).fit(X, y)
        pipeline = Pipeline([("pca", PCA(n_components=4)),
                             ("logreg", LogisticRegression(max_iter=500))]).fit(X, y)
        for modele in (grille, pipeline):
            self.assertIsInstance(ev.extraire_logreg(modele), LogisticRegression)
        with self.assertRaises(TypeError):
            ev.extraire_logreg(KNeighborsClassifier().fit(X, y))

    def test_miroir_inverse_les_colonnes_et_se_compense(self):
        X = np.arange(2 * 2304, dtype=np.float32).reshape(2, 2304)
        retourne = ev.miroir(X)
        image, image_retournee = X[0].reshape(48, 48), retourne[0].reshape(48, 48)
        np.testing.assert_array_equal(image_retournee[:, 0], image[:, -1])
        np.testing.assert_array_equal(image_retournee[5], image[5, ::-1])
        np.testing.assert_array_equal(ev.miroir(retourne), X)

    def test_est_entraine(self):
        X, y = creer_images(14, graine=4)
        modele = DummyClassifier()
        self.assertFalse(ev.est_entraine(modele))
        self.assertTrue(ev.est_entraine(modele.fit(X, y)))


class TestMetriques(unittest.TestCase):

    def test_metriques_sur_un_exemple_calcule_a_la_main(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 0])
        m = ev.calculer_metriques(y_true, y_pred, n_classes=3)
        self.assertEqual(m["n"], 6)
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        # Rappels : 1/2, 2/2, 1/2 -> moyenne 2/3.
        self.assertAlmostEqual(m["accuracy_equilibree"], 2 / 3)
        # F1 : 0,5 ; 0,8 ; 2/3.
        self.assertAlmostEqual(m["f1_macro"], (0.5 + 0.8 + 2 / 3) / 3)
        self.assertNotIn("top2_accuracy", m)

    def test_top2_accuracy(self):
        y_true = np.array([0, 1, 2])
        y_proba = np.array([[0.6, 0.3, 0.1],    # 1er choix juste
                            [0.5, 0.4, 0.1],    # 2e choix juste
                            [0.5, 0.4, 0.1]])   # 3e choix : raté
        m = ev.calculer_metriques(y_true, y_proba.argmax(axis=1), y_proba, n_classes=3)
        self.assertAlmostEqual(m["accuracy"], 1 / 3)
        self.assertAlmostEqual(m["top2_accuracy"], 2 / 3)

    def test_predictions_parfaites(self):
        y = np.arange(21) % 7
        m = ev.calculer_metriques(y, y)
        for cle in ("accuracy", "accuracy_equilibree", "f1_macro", "f1_pondere"):
            self.assertAlmostEqual(m[cle], 1.0)

    def test_matrice_de_confusion_coherente(self):
        _, y_true = creer_images(70, graine=5)
        y_pred = np.random.default_rng(0).integers(0, 7, size=70)
        matrice = ev.matrice_confusion(y_true, y_pred)
        self.assertEqual(matrice.shape, (7, 7))
        self.assertEqual(matrice.sum(), 70)
        self.assertEqual(np.trace(matrice), np.sum(y_true == y_pred))
        np.testing.assert_array_equal(matrice.sum(axis=1), np.bincount(y_true, minlength=7))

    def test_matrice_normalisee_lignes_a_un_et_ligne_vide_sans_nan(self):
        y_true = np.array([0, 0, 1, 2, 2, 2])  # aucune image des classes 3 à 6
        y_pred = np.array([0, 1, 1, 2, 0, 2])
        normalisee = ev.matrice_confusion(y_true, y_pred, normaliser=True)
        self.assertFalse(np.isnan(normalisee).any())
        np.testing.assert_allclose(normalisee[:3].sum(axis=1), 1.0)
        np.testing.assert_array_equal(normalisee[3:], 0.0)
        self.assertAlmostEqual(normalisee[2, 2], 2 / 3)

    def test_rapport_avec_emotion_jamais_predite_sans_avertissement(self):
        y_true = np.arange(70) % 7
        y_pred = np.where(y_true == 1, 0, y_true)  # « dégoût » jamais prédit
        with warnings.catch_warnings():
            warnings.simplefilter("error", UndefinedMetricWarning)
            rapport = ev.rapport_classification(y_true, y_pred, NOMS)
        self.assertEqual(rapport.loc["dégoût", "précision"], 0.0)
        self.assertEqual(rapport.loc["dégoût", "rappel"], 0.0)
        self.assertEqual(rapport.loc["joie", "F1"], 1.0)
        self.assertEqual(int(rapport.loc["moyenne macro", "effectif"]), 70)
        self.assertTrue(set(NOMS) <= set(rapport.index))

    def test_principales_confusions_triees_et_hors_diagonale(self):
        y_true = np.array([2] * 10 + [5] * 10 + [0] * 5)
        y_pred = np.array([2] * 4 + [4] * 6 + [4] * 3 + [5] * 7 + [0] * 5)
        tableau = ev.principales_confusions(y_true, y_pred, NOMS)
        self.assertEqual(list(tableau["nombre"]), [6, 3])
        self.assertEqual(tableau.loc[0, "vraie émotion"], "peur")
        self.assertEqual(tableau.loc[0, "prédite comme"], "neutre")
        self.assertAlmostEqual(tableau.loc[0, "% de la vraie émotion"], 60.0)
        self.assertTrue((tableau["vraie émotion"] != tableau["prédite comme"]).all())
        self.assertEqual(len(ev.principales_confusions(y_true, y_true, NOMS)), 0)


class TestStatistiques(unittest.TestCase):

    def test_bootstrap_reproductible_et_encadre_la_valeur(self):
        generateur = np.random.default_rng(1)
        y_true = generateur.integers(0, 7, size=500)
        y_pred = np.where(generateur.random(500) < 0.6, y_true, (y_true + 1) % 7)
        resultat = ev.intervalle_bootstrap(y_true, y_pred, n_tirages=300)
        self.assertEqual(resultat, ev.intervalle_bootstrap(y_true, y_pred, n_tirages=300))
        valeur, basse, haute = resultat
        self.assertLess(basse, valeur)
        self.assertLess(valeur, haute)
        self.assertLess(haute - basse, 0.15)

    def test_bootstrap_cas_parfait_et_autre_metrique(self):
        y = np.arange(70) % 7
        self.assertEqual(ev.intervalle_bootstrap(y, y, n_tirages=50), (1.0, 1.0, 1.0))
        valeur, basse, haute = ev.intervalle_bootstrap(
            y, (y + (y == 3)) % 7, n_tirages=50,
            metrique=lambda a, b: f1_score(a, b, average="macro"),
        )
        self.assertLessEqual(basse, valeur)
        self.assertLessEqual(valeur, haute)

    def test_mcnemar(self):
        y = np.zeros(100, dtype=int)
        identique = ev.test_mcnemar(y, y, y)
        self.assertEqual(identique["p_valeur"], 1.0)
        pred_b = y.copy()
        pred_b[:20] = 1  # B se trompe 20 fois là où A a juste
        resultat = ev.test_mcnemar(y, y, pred_b)
        self.assertEqual(resultat["A juste, B faux"], 20)
        self.assertEqual(resultat["A faux, B juste"], 0)
        self.assertLess(resultat["p_valeur"], 0.001)


class TestComparaisonModeles(unittest.TestCase):

    def test_modeles_ajustes_sur_le_train_uniquement(self):
        # Classe majoritaire : 0 dans le train, 1 dans le test.
        X_train = np.zeros((10, 3))
        y_train = np.array([0] * 7 + [1] * 3)
        X_test = np.zeros((10, 3))
        y_test = np.array([0] * 2 + [1] * 8)
        tableau, predictions = ev.comparer_modeles_test(
            {"Classe majoritaire (référence)": DummyClassifier()},
            X_train, y_train, X_test, y_test, X_test, y_test,
        )
        # Le Dummy prédit 0 (appris sur le train) : 2 bonnes réponses sur 10.
        self.assertAlmostEqual(tableau.loc[0, "accuracy test"], 0.2)
        np.testing.assert_array_equal(predictions["Classe majoritaire (référence)"], 0)

    def test_modele_deja_entraine_non_reentraine(self):
        pca, clf, X_train, y_train, X_test, y_test = preparer_modele()
        Z_train, Z_test = pca.transform(X_train), pca.transform(X_test)
        poids_avant = ev.extraire_logreg(clf).coef_.copy()
        tableau, _ = ev.comparer_modeles_test(
            {"LogReg (clf)": clf}, Z_train[:10], y_train[:10], Z_test, y_test, Z_test, y_test,
        )
        np.testing.assert_array_equal(ev.extraire_logreg(clf).coef_, poids_avant)
        self.assertTrue(np.isnan(tableau.loc[0, "temps d'entraînement (s)"]))

    def test_tous_les_modeles_simples_fonctionnent_et_tableau_trie(self):
        pca, clf, X_train, y_train, X_test, y_test = preparer_modele(n_composantes=10)
        Z_train, Z_test = pca.transform(X_train), pca.transform(X_test)
        modeles = {"LogReg (clf)": clf, **ev.modeles_simples()}
        tableau, predictions = ev.comparer_modeles_test(
            modeles, Z_train, y_train, Z_test, y_test, Z_test, y_test,
        )
        self.assertEqual(set(tableau["modèle"]), set(modeles))
        self.assertEqual(set(predictions), set(modeles))
        self.assertTrue(tableau["accuracy test"].is_monotonic_decreasing)
        for colonne in ("accuracy validation", "accuracy test",
                        "accuracy équilibrée test", "F1 macro test"):
            self.assertTrue(tableau[colonne].between(0, 1).all())
        # Sur ces motifs faciles, la régression logistique bat la référence.
        scores = tableau.set_index("modèle")["accuracy test"]
        self.assertGreater(scores["LogReg (clf)"], scores["Classe majoritaire (référence)"])


class TestInterpretation(unittest.TestCase):

    def test_poids_en_pixels_redonnent_les_scores_du_modele(self):
        pca, clf, X_train, _, X_test, _ = preparer_modele()
        cartes = ev.poids_en_pixels(clf, pca)
        self.assertEqual(cartes.shape, (7, 48, 48))
        logreg = ev.extraire_logreg(clf)
        # Score calculé directement sur les pixels = score du modèle sur la PCA.
        scores_pixels = (X_test - pca.mean_) @ cartes.reshape(7, -1).T + logreg.intercept_
        np.testing.assert_allclose(
            scores_pixels, logreg.decision_function(pca.transform(X_test)), atol=1e-6
        )

    def test_importance_et_courbe_apprentissage(self):
        pca, clf, X_train, y_train, X_test, y_test = preparer_modele()
        self.assertEqual(ev.importance_composantes(clf).shape, (5,))
        Z_train, Z_test = pca.transform(X_train), pca.transform(X_test)
        courbe = ev.courbe_apprentissage(clf, Z_train, y_train, Z_test, y_test,
                                         fractions=(0.5, 1.0))
        self.assertEqual(list(courbe["images d'entraînement"]), [70, 140])
        self.assertTrue(courbe["accuracy validation"].between(0, 1).all())

    def test_variante_miroir_garde_le_meme_c_et_la_pca(self):
        pca, clf, X_train, y_train, X_test, _ = preparer_modele()
        variante = ev.entrainer_avec_miroir(clf, pca, X_train, y_train)
        self.assertEqual(variante.C, ev.extraire_logreg(clf).C)
        self.assertEqual(variante.coef_.shape, (7, 5))
        self.assertEqual(pca.n_samples_, len(X_train))  # PCA non réajustée
        self.assertEqual(variante.predict(pca.transform(X_test)).shape, (len(X_test),))


class TestFiguresEtResume(unittest.TestCase):

    def setUp(self):
        self.addCleanup(plt.close, "all")
        self.pca, self.clf, self.X_train, self.y_train, self.X_test, self.y_test = (
            preparer_modele()
        )
        self.Z_train = self.pca.transform(self.X_train)
        self.Z_test = self.pca.transform(self.X_test)
        self.y_pred, self.y_proba, self.metriques = ev.evaluer(
            self.clf, self.Z_test, self.y_test
        )
        # On force quelques erreurs pour les figures qui les montrent.
        self.y_pred_erreurs = (self.y_pred + (np.arange(len(self.y_pred)) % 5 == 0)) % 7

    def test_figures_creees(self):
        rapport = ev.rapport_classification(self.y_test, self.y_pred, NOMS)
        tableau, _ = ev.comparer_modeles_test(
            {"LogReg (clf)": self.clf, "Classe majoritaire (référence)": DummyClassifier()},
            self.Z_train, self.y_train, self.Z_test, self.y_test, self.Z_test, self.y_test,
        )
        courbe = ev.courbe_apprentissage(self.clf, self.Z_train, self.y_train,
                                         self.Z_test, self.y_test, fractions=(0.5, 1.0))
        figures = [
            (ev.tracer_matrices_confusion(self.y_test, self.y_pred, NOMS), 4),
            (ev.tracer_scores_par_emotion(rapport, NOMS), 1),
            (ev.afficher_erreurs(self.X_test, self.y_test, self.y_pred_erreurs,
                                 self.y_proba, NOMS, nombre=8), 8),
            (ev.tracer_comparaison_modeles(tableau), 1),
            (ev.afficher_poids_emotions(self.clf, self.pca, NOMS), 7),
            (ev.tracer_importance_composantes(self.clf, self.pca, self.Z_train), 2),
            (ev.afficher_visages_moyens(self.X_train, self.y_train, NOMS), 14),
            (ev.tracer_courbe_apprentissage(courbe), 1),
        ]
        for figure, nombre_axes in figures:
            self.assertIsInstance(figure, plt.Figure)
            self.assertEqual(len(figure.axes), nombre_axes)

    def test_resume_utilise_les_vrais_chiffres(self):
        rapport = ev.rapport_classification(self.y_test, self.y_pred_erreurs, NOMS)
        confusions = ev.principales_confusions(self.y_test, self.y_pred_erreurs, NOMS)
        metriques = ev.calculer_metriques(self.y_test, self.y_pred_erreurs, self.y_proba)
        tableau, predictions = ev.comparer_modeles_test(
            {"LogReg (clf)": self.clf, "Classe majoritaire (référence)": DummyClassifier()},
            self.Z_train, self.y_train, self.Z_test, self.y_test, self.Z_test, self.y_test,
        )
        mcnemar = ev.test_mcnemar(self.y_test, predictions["LogReg (clf)"],
                                  predictions["Classe majoritaire (référence)"])
        texte = ev.resume_resultats(
            metriques, ev.intervalle_bootstrap(self.y_test, self.y_pred_erreurs),
            rapport, confusions, tableau, NOMS, mcnemar=mcnemar,
            nom_concurrent="Classe majoritaire (référence)", metriques_officiel=metriques,
        )
        accuracy = f"{100 * metriques['accuracy']:.1f} %".replace(".", ",")
        self.assertIn(f"Accuracy sur le test : {accuracy}", texte)
        self.assertIn("McNemar", texte)
        self.assertIn(f"({len(self.y_test)} images", texte)
        self.assertIn("Rang de la régression logistique parmi les 2 modèles", texte)


@unittest.skipUnless(TORCH_DISPONIBLE, "PyTorch n'est pas installé")
class TestTestOfficiel(unittest.TestCase):
    """Chargement du dossier data/test de Kaggle, avec de petites images créées."""

    def setUp(self):
        from PIL import Image

        dossier = tempfile.TemporaryDirectory()
        self.addCleanup(dossier.cleanup)
        self.dossier_test = Path(dossier.name) / "test"
        for nom, indice in CLASS_TO_IDX.items():
            (self.dossier_test / nom).mkdir(parents=True)
            for numero in range(2):
                Image.new("L", (48, 48), 20 + 30 * indice).save(
                    self.dossier_test / nom / f"{numero}.png"
                )

    def test_chargement_formes_et_labels(self):
        X, y = ev.charger_test_officiel(self.dossier_test, CLASS_TO_IDX)
        self.assertEqual(X.shape, (14, 2304))
        np.testing.assert_array_equal(np.bincount(y), [2] * 7)
        self.assertTrue(((X >= 0) & (X <= 1)).all())

    def test_classes_differentes_refusees(self):
        autre = dict(CLASS_TO_IDX, angry=6, surprise=0)
        with self.assertRaises(ValueError):
            ev.charger_test_officiel(self.dossier_test, autre)


if __name__ == "__main__":
    unittest.main()
