"""Mission 06 : évaluation finale, analyse des erreurs et bonus.

Entrées (voir docs/CONTRATS.md) :
- clf : modèle final de la mission 05 (GridSearchCV déjà réajusté sur le train) ;
- pca : PCA de la mission 04, ajustée sur le train uniquement ;
- X_*_pca, y_* : données réduites ; X_* : pixels bruts (pour les figures) ;
- class_to_idx : correspondance émotion -> indice de la mission 02.

Règle d'or : le jeu de test n'est utilisé qu'ici, une seule fois, après
tous les choix (PCA, C, modèles). Aucun réglage n'est fait sur le test.

Contenu :
- métriques, classification report et matrices de confusion ;
- intervalle de confiance (bootstrap) et test de McNemar ;
- bonus « autre modèle simple » : comparaison de plusieurs modèles sur le test ;
- bonus « composantes PCA » : poids de la régression logistique ramenés en
  pixels, importance des composantes, visages moyens ;
- analyses : erreurs les plus confiantes, courbe d'apprentissage,
  augmentation par effet miroir, test officiel FER2013 ;
- resume_resultats : résumé chiffré pour la conclusion du notebook.

Les figures sont renvoyées sans plt.show() : c'est le notebook qui l'appelle.
Aucun téléchargement ni entraînement n'est lancé à l'import.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

TAILLE_IMAGE = 48
GRAINE = 42
N_PLIS = 3

# Noms des dossiers FER2013 (anglais) -> noms affichés dans le rapport.
NOMS_FR = {
    "angry": "colère",
    "disgust": "dégoût",
    "fear": "peur",
    "happy": "joie",
    "neutral": "neutre",
    "sad": "tristesse",
    "surprise": "surprise",
}


# ---------------------------------------------------------------------------
# Outils généraux
# ---------------------------------------------------------------------------

def noms_classes(class_to_idx, francais=True):
    """Liste des émotions rangées par indice (0, 1, ..., 6).

    On suit la correspondance class_to_idx de la mission 02 : on ne réordonne
    jamais les classes nous-mêmes (voir docs/CONTRATS.md).
    """
    noms = sorted(class_to_idx, key=class_to_idx.get)
    if francais:
        noms = [NOMS_FR.get(nom, nom) for nom in noms]
    return noms


def extraire_logreg(modele):
    """Renvoie la régression logistique ajustée contenue dans `modele`.

    Accepte un GridSearchCV (clf de la mission 05), un Pipeline (schéma strict
    de la mission 04) ou directement une LogisticRegression.
    """
    if hasattr(modele, "best_estimator_"):
        modele = modele.best_estimator_
    if hasattr(modele, "steps"):
        modele = modele.steps[-1][1]
    if not hasattr(modele, "coef_"):
        raise TypeError(
            "Le modèle ne contient pas de poids linéaires (coef_) : "
            "une régression logistique ajustée est attendue."
        )
    return modele


def est_entraine(modele):
    """Vrai si le modèle scikit-learn a déjà été ajusté."""
    try:
        check_is_fitted(modele)
        return True
    except NotFittedError:
        return False


def miroir(X):
    """Retourne horizontalement des images aplaties (n, 2304).

    Un visage vu dans un miroir exprime la même émotion : c'est une
    augmentation de données sans risque pour FER2013.
    """
    X = np.asarray(X)
    images = X.reshape(len(X), TAILLE_IMAGE, TAILLE_IMAGE)
    return images[:, :, ::-1].reshape(len(X), -1).copy()


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------

def calculer_metriques(y_true, y_pred, y_proba=None, n_classes=7):
    """Métriques globales du modèle sur un ensemble.

    - n : nombre d'images évaluées ;
    - accuracy : part d'images bien classées ;
    - accuracy équilibrée : moyenne des rappels, chaque émotion compte pareil ;
    - F1 macro : moyenne des F1 des émotions, sensible aux classes rares ;
    - F1 pondéré : moyenne des F1 pondérée par les effectifs ;
    - top-2 : la bonne émotion fait partie des deux plus probables.
    """
    etiquettes = np.arange(n_classes)
    metriques = {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "accuracy_equilibree": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro",
                             labels=etiquettes, zero_division=0),
        "f1_pondere": f1_score(y_true, y_pred, average="weighted",
                               labels=etiquettes, zero_division=0),
    }
    if y_proba is not None:
        metriques["top2_accuracy"] = top_k_accuracy_score(
            y_true, y_proba, k=2, labels=etiquettes
        )
    return metriques


def rapport_classification(y_true, y_pred, noms):
    """Classification report sous forme de tableau (une ligne par émotion).

    zero_division=0 : une émotion jamais prédite a une précision de 0
    (au lieu d'un avertissement), ce qui arrive souvent pour « dégoût ».
    """
    rapport = classification_report(
        y_true, y_pred, labels=np.arange(len(noms)), target_names=noms,
        output_dict=True, zero_division=0,
    )
    # La ligne « accuracy » est déjà donnée par calculer_metriques : on la retire.
    rapport.pop("accuracy", None)
    tableau = pd.DataFrame(rapport).T
    tableau["support"] = tableau["support"].astype(int)
    tableau = tableau.rename(columns={
        "precision": "précision", "recall": "rappel", "f1-score": "F1",
        "support": "effectif",
    })
    return tableau.rename(index={"macro avg": "moyenne macro",
                                 "weighted avg": "moyenne pondérée"})


def matrice_confusion(y_true, y_pred, n_classes=7, normaliser=False):
    """Matrice de confusion : ligne = vraie émotion, colonne = émotion prédite.

    normaliser=True divise chaque ligne par son effectif : la diagonale donne
    alors le rappel de chaque émotion. Une ligne vide reste à zéro.
    """
    matrice = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    if not normaliser:
        return matrice
    totaux = matrice.sum(axis=1, keepdims=True)
    return np.divide(matrice, totaux, out=np.zeros(matrice.shape),
                     where=totaux > 0)


def principales_confusions(y_true, y_pred, noms, nombre=6):
    """Les confusions les plus fréquentes (hors diagonale), triées."""
    brute = matrice_confusion(y_true, y_pred, len(noms))
    normalisee = matrice_confusion(y_true, y_pred, len(noms), normaliser=True)
    lignes = []
    for vrai in range(len(noms)):
        for predit in range(len(noms)):
            if vrai != predit and brute[vrai, predit] > 0:
                lignes.append({
                    "vraie émotion": noms[vrai],
                    "prédite comme": noms[predit],
                    "nombre": int(brute[vrai, predit]),
                    "% de la vraie émotion": 100 * normalisee[vrai, predit],
                })
    if not lignes:
        return pd.DataFrame(columns=["vraie émotion", "prédite comme", "nombre",
                                     "% de la vraie émotion"])
    tableau = pd.DataFrame(lignes).sort_values("nombre", ascending=False, kind="stable")
    return tableau.head(nombre).reset_index(drop=True)


def intervalle_bootstrap(y_true, y_pred, metrique=accuracy_score,
                         n_tirages=1000, niveau=0.95, graine=GRAINE):
    """Intervalle de confiance d'une métrique par bootstrap.

    On retire n_tirages fois des images du test avec remise et on recalcule la
    métrique : l'intervalle contient `niveau` des valeurs obtenues.
    Renvoie (valeur sur le test complet, borne basse, borne haute).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    generateur = np.random.default_rng(graine)
    indices = generateur.integers(0, len(y_true), size=(n_tirages, len(y_true)))
    if metrique is accuracy_score:
        # Calcul vectorisé, beaucoup plus rapide pour l'accuracy.
        valeurs = (y_true == y_pred)[indices].mean(axis=1)
    else:
        valeurs = np.array([metrique(y_true[i], y_pred[i]) for i in indices])
    alpha = (1 - niveau) / 2
    basse, haute = np.quantile(valeurs, [alpha, 1 - alpha])
    return float(metrique(y_true, y_pred)), float(basse), float(haute)


def test_mcnemar(y_true, y_pred_a, y_pred_b):
    """Test de McNemar (exact) : les deux modèles ont-ils la même accuracy ?

    On ne regarde que les images où un seul des deux modèles se trompe :
    b = A juste et B faux, c = A faux et B juste. Sous l'hypothèse « même
    accuracy », b suit une loi binomiale(b + c, 1/2).
    Une p-valeur < 0,05 indique une différence significative.
    """
    juste_a = np.asarray(y_pred_a) == np.asarray(y_true)
    juste_b = np.asarray(y_pred_b) == np.asarray(y_true)
    b = int(np.sum(juste_a & ~juste_b))
    c = int(np.sum(~juste_a & juste_b))
    p_valeur = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"A juste, B faux": b, "A faux, B juste": c, "p_valeur": float(p_valeur)}


def evaluer(modele, X, y, n_classes=7):
    """Prédit un ensemble et calcule ses métriques.

    Renvoie (y_pred, y_proba, metriques). y_proba vaut None si le modèle
    ne fournit pas de probabilités.
    """
    y_pred = modele.predict(X)
    y_proba = modele.predict_proba(X) if hasattr(modele, "predict_proba") else None
    return y_pred, y_proba, calculer_metriques(y, y_pred, y_proba, n_classes)


# ---------------------------------------------------------------------------
# Bonus : comparaison avec d'autres modèles simples
# ---------------------------------------------------------------------------

def modeles_simples(graine=GRAINE):
    """Modèles simples à comparer à la régression logistique (non entraînés).

    Les hyperparamètres sont choisis par validation croisée sur le train
    (GridSearchCV, cv=3), comme pour la mission 05 : jamais sur le test.
    """
    return {
        "Classe majoritaire (référence)": DummyClassifier(strategy="most_frequent"),
        "Naive Bayes gaussien": GaussianNB(),
        "Analyse discriminante linéaire (LDA)": LinearDiscriminantAnalysis(),
        "k plus proches voisins": GridSearchCV(
            KNeighborsClassifier(), {"n_neighbors": [5, 11, 21, 41]},
            cv=N_PLIS, n_jobs=-1,
        ),
        "Arbre de décision": GridSearchCV(
            DecisionTreeClassifier(random_state=graine),
            {"max_depth": [5, 10, 15, 20]}, cv=N_PLIS, n_jobs=-1,
        ),
        "Forêt aléatoire (200 arbres)": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=graine,
        ),
    }


def comparer_modeles_test(modeles, X_train, y_train, X_val, y_val, X_test, y_test,
                          n_classes=7):
    """Entraîne (si besoin) puis évalue plusieurs modèles sur la validation et le test.

    `modeles` : dictionnaire nom -> modèle. Un modèle déjà entraîné (par
    exemple clf de la mission 05) n'est pas réentraîné ; son temps
    d'entraînement est alors laissé vide.
    Renvoie (tableau trié par accuracy de test, prédictions de test par modèle).
    """
    lignes = []
    predictions = {}
    for nom, modele in modeles.items():
        duree = np.nan
        if not est_entraine(modele):
            debut = time.perf_counter()
            modele.fit(X_train, y_train)  # train uniquement
            duree = time.perf_counter() - debut
        y_pred_test = modele.predict(X_test)
        predictions[nom] = y_pred_test
        lignes.append({
            "modèle": nom,
            "temps d'entraînement (s)": duree,
            "accuracy validation": accuracy_score(y_val, modele.predict(X_val)),
            "accuracy test": accuracy_score(y_test, y_pred_test),
            "accuracy équilibrée test": balanced_accuracy_score(y_test, y_pred_test),
            "F1 macro test": f1_score(y_test, y_pred_test, average="macro",
                                      labels=np.arange(n_classes), zero_division=0),
        })
    tableau = pd.DataFrame(lignes).sort_values("accuracy test", ascending=False)
    return tableau.reset_index(drop=True), predictions


def tracer_comparaison_modeles(tableau, modele_principal="LogReg (clf)"):
    """Barres horizontales : accuracy et F1 macro de test de chaque modèle."""
    tableau = tableau.sort_values("accuracy test")
    positions = np.arange(len(tableau))
    figure, axe = plt.subplots(figsize=(9, 0.55 * len(tableau) + 1.5))
    axe.barh(positions + 0.2, tableau["accuracy test"] * 100, height=0.4,
             color="#1f4e79", label="accuracy test")
    axe.barh(positions - 0.2, tableau["F1 macro test"] * 100, height=0.4,
             color="#f2a541", label="F1 macro test")
    for position, valeur in zip(positions, tableau["accuracy test"] * 100):
        axe.text(valeur + 0.5, position + 0.2, f"{valeur:.1f} %".replace(".", ","),
                 va="center", fontsize=8)
    axe.set_yticks(positions)
    axe.set_yticklabels(tableau["modèle"])
    for etiquette in axe.get_yticklabels():
        if etiquette.get_text() == modele_principal:
            etiquette.set_fontweight("bold")
    axe.set_xlabel("Score sur le test (%)")
    axe.set_xlim(0, max(100 * tableau["accuracy test"].max() + 12, 50))
    axe.set_title("Comparaison des modèles sur le même jeu de test")
    axe.legend(loc="lower right")
    axe.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Figures de l'évaluation
# ---------------------------------------------------------------------------

def _annoter(axe, matrice, format_texte, seuil):
    """Écrit la valeur de chaque case, en blanc sur les cases foncées."""
    for i in range(matrice.shape[0]):
        for j in range(matrice.shape[1]):
            axe.text(j, i, format_texte(matrice[i, j]), ha="center", va="center",
                     fontsize=8, color="white" if matrice[i, j] > seuil else "black")


def tracer_matrices_confusion(y_true, y_pred, noms, titre="Matrice de confusion (test)"):
    """Deux matrices côte à côte : effectifs bruts et pourcentages par ligne.

    À droite, chaque ligne est divisée par l'effectif de la vraie émotion :
    la diagonale est le rappel, le reste montre où partent les erreurs.
    """
    brute = matrice_confusion(y_true, y_pred, len(noms))
    normalisee = matrice_confusion(y_true, y_pred, len(noms), normaliser=True)

    figure, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for axe, matrice, sous_titre in (
        (axes[0], brute, "Nombre d'images"),
        (axes[1], normalisee * 100, "% de chaque vraie émotion (diagonale = rappel)"),
    ):
        image = axe.imshow(matrice, cmap="Blues")
        figure.colorbar(image, ax=axe, fraction=0.046, pad=0.04)
        axe.set_xticks(range(len(noms)))
        axe.set_yticks(range(len(noms)))
        axe.set_xticklabels(noms, rotation=45, ha="right")
        axe.set_yticklabels(noms)
        axe.set_xlabel("Émotion prédite")
        axe.set_ylabel("Vraie émotion")
        axe.set_title(sous_titre)
    _annoter(axes[0], brute, lambda v: f"{int(v)}", brute.max() / 2)
    _annoter(axes[1], normalisee * 100, lambda v: f"{v:.0f}", 50)
    figure.suptitle(titre)
    figure.tight_layout()
    return figure


def tracer_scores_par_emotion(rapport, noms):
    """Précision, rappel et F1 de chaque émotion, avec l'effectif en légende."""
    lignes = rapport.loc[noms]
    positions = np.arange(len(noms))
    figure, axe = plt.subplots(figsize=(10, 4.5))
    for decalage, colonne, couleur in ((-0.27, "précision", "#7fa7c9"),
                                       (0.0, "rappel", "#1f4e79"),
                                       (0.27, "F1", "#f2a541")):
        axe.bar(positions + decalage, lignes[colonne] * 100, width=0.27,
                color=couleur, label=colonne)
    axe.set_xticks(positions)
    axe.set_xticklabels([f"{nom}\n(n={effectif})"
                         for nom, effectif in zip(noms, lignes["effectif"])])
    axe.set_ylabel("Score (%)")
    axe.set_ylim(0, 112)
    axe.set_yticks(range(0, 101, 20))
    axe.set_title("Scores par émotion sur le test")
    axe.legend(ncol=3, loc="upper center")
    axe.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    return figure


def afficher_erreurs(X, y_true, y_pred, y_proba, noms, nombre=16):
    """Montre les erreurs les plus « sûres d'elles » du modèle.

    On trie les images mal classées par la probabilité donnée à la mauvaise
    émotion : ce sont les erreurs les plus instructives (ambiguïtés,
    étiquettes discutables, visages mal cadrés...).
    """
    erreurs = np.flatnonzero(np.asarray(y_true) != np.asarray(y_pred))
    if len(erreurs) == 0:
        raise ValueError("Aucune erreur à afficher.")
    confiance = y_proba[erreurs, np.asarray(y_pred)[erreurs]]
    choisies = erreurs[np.argsort(-confiance)][:nombre]

    colonnes = 8
    lignes = int(np.ceil(len(choisies) / colonnes))
    figure, axes = plt.subplots(lignes, colonnes, figsize=(colonnes * 1.7, lignes * 2.4),
                                squeeze=False)
    for axe in axes.flat:
        axe.set_xticks([])
        axe.set_yticks([])
        axe.set_visible(False)
    for axe, indice in zip(axes.flat, choisies):
        axe.set_visible(True)
        axe.imshow(np.asarray(X[indice]).reshape(TAILLE_IMAGE, TAILLE_IMAGE),
                   cmap="gray", vmin=0, vmax=1)
        axe.set_title(f"vrai : {noms[y_true[indice]]}\n"
                      f"prédit : {noms[y_pred[indice]]} "
                      f"({100 * y_proba[indice, y_pred[indice]]:.0f} %)", fontsize=7)
    figure.suptitle("Erreurs les plus confiantes du modèle (test)")
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Bonus : composantes PCA et interprétation des poids
# ---------------------------------------------------------------------------

def poids_en_pixels(modele, pca):
    """Ramène les poids de la régression logistique dans l'espace des pixels.

    Le modèle calcule pour l'émotion k : score_k = w_k · z + b_k, avec
    z = (x - moyenne) @ composantes.T (projection PCA). Donc
    score_k = (w_k @ composantes) · (x - moyenne) + b_k : le vecteur
    w_k @ composantes (2304 valeurs) est une « carte » 48 x 48 qui dit quels
    pixels poussent vers l'émotion k.
    Renvoie un tableau (n_classes, 48, 48).
    """
    logreg = extraire_logreg(modele)
    cartes = logreg.coef_ @ pca.components_
    return cartes.reshape(-1, TAILLE_IMAGE, TAILLE_IMAGE)


def afficher_poids_emotions(modele, pca, noms):
    """Affiche, pour chaque émotion, la carte des poids ramenée en pixels.

    Rouge : un pixel plus clair que le visage moyen augmente le score de
    l'émotion. Bleu : un pixel plus sombre l'augmente.
    """
    cartes = poids_en_pixels(modele, pca)
    figure, axes = plt.subplots(1, len(noms), figsize=(2.1 * len(noms), 2.8))
    for axe, carte, nom in zip(np.atleast_1d(axes), cartes, noms):
        limite = np.abs(carte).max()
        axe.imshow(carte, cmap="RdBu_r", vmin=-limite, vmax=limite)
        axe.set_title(nom)
        axe.set_xticks([])
        axe.set_yticks([])
    figure.suptitle("Ce que « regarde » la régression logistique : poids ramenés en pixels")
    figure.tight_layout()
    return figure


def importance_composantes(modele):
    """Norme des poids de chaque composante PCA sur les 7 émotions.

    Pour comparer des composantes d'amplitudes différentes, on multiplie
    ensuite par leur écart-type (voir tracer_importance_composantes).
    """
    logreg = extraire_logreg(modele)
    return np.linalg.norm(logreg.coef_, axis=0)


def tracer_importance_composantes(modele, pca, X_train_pca, nombre=150):
    """Variance expliquée (PCA) face à l'utilité pour classer (régression).

    En haut : la part de variance de chaque composante. En bas : l'effet sur
    les scores d'un écart-type de la composante. Si les deux profils
    diffèrent, c'est que les directions qui varient le plus (éclairage, pose)
    ne sont pas celles qui séparent le mieux les émotions.
    """
    nombre = min(nombre, pca.n_components_)
    effet = importance_composantes(modele) * X_train_pca.std(axis=0)
    indices = np.arange(1, nombre + 1)

    figure, (haut, bas) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    haut.bar(indices, pca.explained_variance_ratio_[:nombre] * 100, color="#7fa7c9")
    haut.set_ylabel("Variance\nexpliquée (%)")
    haut.set_title("Composantes PCA : variance expliquée vs utilité pour la classification")
    bas.bar(indices, effet[:nombre], color="#1f4e79")
    bas.set_ylabel("Effet sur les scores\n(1 écart-type)")
    bas.set_xlabel("Numéro de la composante")
    for axe in (haut, bas):
        axe.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    return figure


def afficher_visages_moyens(X, y, noms):
    """Visage moyen de chaque émotion, puis son écart au visage moyen global.

    Ligne du bas : rouge = plus clair que la moyenne, bleu = plus sombre.
    Cela aide à lire les cartes de poids (bouche ouverte, sourcils...).
    """
    X = np.asarray(X)
    moyenne_globale = X.mean(axis=0)
    figure, axes = plt.subplots(2, len(noms), figsize=(2.1 * len(noms), 4.6))
    ecarts = [X[y == k].mean(axis=0) - moyenne_globale for k in range(len(noms))]
    limite = max(np.abs(e).max() for e in ecarts)
    for k, nom in enumerate(noms):
        axes[0, k].imshow(X[y == k].mean(axis=0).reshape(TAILLE_IMAGE, TAILLE_IMAGE),
                          cmap="gray", vmin=0, vmax=1)
        axes[0, k].set_title(f"{nom} (n={int(np.sum(y == k))})", fontsize=9)
        axes[1, k].imshow(ecarts[k].reshape(TAILLE_IMAGE, TAILLE_IMAGE),
                          cmap="RdBu_r", vmin=-limite, vmax=limite)
    for axe in axes.flat:
        axe.set_xticks([])
        axe.set_yticks([])
    axes[0, 0].set_ylabel("visage moyen")
    axes[1, 0].set_ylabel("écart à la\nmoyenne")
    figure.suptitle("Visages moyens par émotion (train)")
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Analyses complémentaires
# ---------------------------------------------------------------------------

def courbe_apprentissage(modele, X_train_pca, y_train, X_val_pca, y_val,
                         fractions=(0.1, 0.25, 0.5, 0.75, 1.0), graine=GRAINE):
    """Accuracy train et validation selon la quantité d'images d'entraînement.

    On garde la même régression (même C que clf) et on l'entraîne sur une
    part croissante du train. Si la validation plafonne, ajouter des images
    n'aidera plus : la limite vient du modèle (linéaire) ou des données.
    """
    base = clone(extraire_logreg(modele))
    ordre = np.random.default_rng(graine).permutation(len(y_train))
    lignes = []
    for fraction in fractions:
        taille = max(int(fraction * len(y_train)), 2)
        indices = ordre[:taille]
        regression = clone(base).fit(X_train_pca[indices], y_train[indices])
        lignes.append({
            "images d'entraînement": taille,
            "accuracy train": regression.score(X_train_pca[indices], y_train[indices]),
            "accuracy validation": regression.score(X_val_pca, y_val),
        })
    return pd.DataFrame(lignes)


def tracer_courbe_apprentissage(tableau):
    """Trace la courbe d'apprentissage renvoyée par courbe_apprentissage."""
    figure, axe = plt.subplots(figsize=(7, 4))
    taille = tableau["images d'entraînement"]
    axe.plot(taille, tableau["accuracy train"] * 100, "o-", label="train")
    axe.plot(taille, tableau["accuracy validation"] * 100, "o-", label="validation")
    axe.set_xlabel("Nombre d'images d'entraînement")
    axe.set_ylabel("Accuracy (%)")
    axe.set_title("Courbe d'apprentissage de la régression logistique")
    axe.legend()
    axe.grid(alpha=0.3)
    figure.tight_layout()
    return figure


def entrainer_avec_miroir(modele, pca, X_train, y_train):
    """Variante : même régression (même C), entraînée sur train + train miroir.

    La PCA de la mission 04 n'est pas réajustée : les images miroirs sont
    seulement projetées. Renvoie la nouvelle régression ajustée, qui attend
    des données PCA comme clf.
    """
    Z = np.vstack([pca.transform(X_train), pca.transform(miroir(X_train))])
    y = np.concatenate([y_train, y_train])
    return clone(extraire_logreg(modele)).fit(Z, y)


def charger_test_officiel(dossier="data/test", class_to_idx=None):
    """Charge le test officiel de FER2013 (dossier data/test de Kaggle).

    Mêmes transformations que la mission 02 et même conversion que la
    mission 03. Ces 7 178 images n'ont jamais servi : c'est un second test,
    indépendant du découpage de data/train.
    """
    # Imports ici : PyTorch n'est utile que pour cette fonction.
    from torchvision import datasets

    from src.emotion_detection.conversion import dataset_vers_numpy, verifier_numpy
    from src.emotion_detection.preprocessing import creer_transformations

    dataset = datasets.ImageFolder(dossier, transform=creer_transformations())
    if class_to_idx is not None and dataset.class_to_idx != class_to_idx:
        raise ValueError(
            f"Classes différentes du train : {dataset.class_to_idx} "
            f"au lieu de {class_to_idx}."
        )
    X, y = dataset_vers_numpy(dataset)
    verifier_numpy(X, y, "test officiel")
    return X, y


# ---------------------------------------------------------------------------
# Résumé chiffré pour la conclusion
# ---------------------------------------------------------------------------

def _pct(valeur):
    """0.3691 -> '36,9 %' (format français)."""
    return f"{100 * valeur:.1f} %".replace(".", ",")


def resume_resultats(metriques, intervalle, rapport, confusions, tableau_modeles,
                     noms, modele_principal="LogReg (clf)", mcnemar=None,
                     nom_concurrent=None, metriques_officiel=None):
    """Rédige en Markdown les résultats clés, à partir des chiffres obtenus.

    Toutes les valeurs viennent des résultats réellement calculés : le texte
    reste juste après chaque « Restart and run all ».
    """
    lignes_emotions = rapport.loc[noms]
    reference = tableau_modeles.loc[
        tableau_modeles["modèle"].str.startswith("Classe majoritaire"), "accuracy test"
    ]
    meilleures = lignes_emotions["F1"].sort_values(ascending=False)
    rang = int(np.flatnonzero(tableau_modeles["modèle"] == modele_principal)[0]) + 1

    texte = [
        "### Résultats clés (calculés automatiquement)",
        "",
        f"- **Accuracy sur le test : {_pct(metriques['accuracy'])}** "
        f"(intervalle de confiance à 95 % : {_pct(intervalle[1])} – "
        f"{_pct(intervalle[2])}).",
    ]
    if len(reference):
        ref = float(reference.iloc[0])
        rapport_ref = f"{metriques['accuracy'] / ref:.2f}".replace(".", ",")
        texte.append(
            f"- Un modèle qui répond toujours la classe majoritaire obtient "
            f"{_pct(ref)} : la régression logistique fait {rapport_ref} fois mieux."
        )
    texte += [
        f"- Accuracy équilibrée : {_pct(metriques['accuracy_equilibree'])} ; "
        f"F1 macro : {_pct(metriques['f1_macro'])}.",
    ]
    if "top2_accuracy" in metriques:
        texte.append(f"- La bonne émotion est dans les deux choix les plus probables "
                     f"pour {_pct(metriques['top2_accuracy'])} des images (top-2).")
    texte += [
        f"- Émotions les mieux reconnues (F1) : {meilleures.index[0]} "
        f"({_pct(meilleures.iloc[0])}), {meilleures.index[1]} "
        f"({_pct(meilleures.iloc[1])}).",
        f"- Émotions les moins bien reconnues (F1) : {meilleures.index[-1]} "
        f"({_pct(meilleures.iloc[-1])}), {meilleures.index[-2]} "
        f"({_pct(meilleures.iloc[-2])}).",
    ]
    if len(confusions):
        details = [
            f"{ligne['vraie émotion']} → {ligne['prédite comme']} "
            f"({int(ligne['nombre'])} images, {ligne['% de la vraie émotion']:.0f} %)"
            for _, ligne in confusions.head(3).iterrows()
        ]
        texte.append("- Confusions les plus fréquentes (vraie → prédite) : "
                     + " ; ".join(details) + ".")
    texte.append(f"- Rang de la régression logistique parmi les "
                 f"{len(tableau_modeles)} modèles comparés : {rang}.")
    if mcnemar is not None and nom_concurrent is not None:
        significatif = mcnemar["p_valeur"] < 0.05
        p_valeur = f"{mcnemar['p_valeur']:.3g}".replace(".", ",")
        texte.append(
            f"- Face au meilleur modèle d'un autre type (« {nom_concurrent} »), test de "
            f"McNemar : p = {p_valeur} → différence "
            f"{'significative' if significatif else 'non significative'} au seuil de 5 %."
        )
    if metriques_officiel is not None:
        texte.append(f"- Sur le test officiel FER2013 ({metriques_officiel['n']} images "
                     f"jamais vues) : accuracy {_pct(metriques_officiel['accuracy'])}, "
                     f"F1 macro {_pct(metriques_officiel['f1_macro'])}.")
    return "\n".join(texte)
