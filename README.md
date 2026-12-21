# Segmentation de clients et prédiction de la réponse à une campagne marketing

Projet du module **Machine Learning** (« Techniques d'apprentissage artificiel »),
Master 1 Informatique et Ingénierie des Données, Université Paris 8.

Auteur : Youssef Kassou

## Problématique

Quels profils de clients peut-on identifier dans la base d'une entreprise, et lesquels
ont le plus de chances de répondre à une campagne marketing ?

Objectifs :

1. **Segmenter** les clients en groupes homogènes (apprentissage non supervisé : ACP, K-means, CAH).
2. **Prédire** si un client va répondre à la campagne (apprentissage supervisé : arbre de décision
   et Random Forest).
3. **Proposer** des actions marketing adaptées à chaque segment.

## Correspondance avec l'énoncé

| Tâche demandée | Où la trouver |
|---|---|
| 1. Problématique et objectifs | README (ci-dessus), rapport chapitre 1 |
| 2. Identification et collecte des données (Kaggle) | `marketing_campaign.csv`, partie « DONNÉES » de `projet.py`, rapport chapitre 2 |
| 3. Préparation et division entraînement / validation / test | Section 3 de `projet.py`, dossier `donnees/`, rapport chapitre 3 |
| 4. Méthodes d'apprentissage (K-means, CAH, arbre de décision, Random Forest) | Section 4 de `projet.py`, dossier `modeles/`, rapport chapitres 4 et 5 |
| 5. Évaluation (accuracy, précision, rappel, F1, AUC, silhouette, inertie) | Section 5 de `projet.py`, rapport chapitres 4 et 5 |
| 6. Discussion des résultats et pistes d'amélioration | Rapport chapitre 6, README (ci-dessous) |

## Données

Jeu de données *Customer Personality Analysis* (Kaggle) :
<https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis>

- Fichier : `marketing_campaign.csv` (séparateur : tabulation)
- 2 240 clients, 29 variables (profil, dépenses, achats par canal, réponses aux campagnes)
- Variable cible : `Response` (1 = le client a répondu à la dernière campagne, environ 15 %)

## Organisation des fichiers

```
Projet ML/
├── marketing_campaign.csv     données brutes (Kaggle)
├── projet.py                  script complet : exploration, nettoyage, segmentation, modèles
├── requirements.txt           bibliothèques Python nécessaires
├── README.md                  ce fichier
├── donnees/                   données préparées (générées par projet.py)
│   ├── train.csv              fichier d'apprentissage (60 %)
│   ├── validation.csv         fichier de validation (20 %)
│   └── test.csv               fichier de test (20 %)
├── modeles/                   modèles entraînés (générés par projet.py, format joblib)
│   ├── kmeans_segmentation.joblib
│   ├── scaler_segmentation.joblib
│   ├── arbre_decision.joblib
│   └── random_forest.joblib
├── figures/                   graphiques (générés par projet.py)
└── rapport/
    ├── rapport.pdf            rapport du projet
    └── main.tex               source LaTeX du rapport
```

## Installation et exécution

Python 3.10 ou plus récent.

```bash
pip install -r requirements.txt
python3 projet.py
```

Le script lit `marketing_campaign.csv` dans son propre dossier, affiche les résultats dans le
terminal, affiche les graphiques (fermer chaque fenêtre pour continuer) et enregistre les
dossiers `donnees/`, `modeles/` et `figures/`.

## Démarche

1. **Exploration** : statistiques descriptives, histogrammes, comparaison des clients qui ont
   répondu ou non.
2. **Préparation** : suppression des revenus manquants (24), des âges impossibles (3) et d'un
   revenu aberrant (666 666) ; création des variables `Age`, `Depense_totale` et `Anciennete` ;
   seules les variables numériques sont utilisées ; division stratifiée 60 / 20 / 20
   (1 326 / 443 / 443 clients).
3. **Segmentation** : standardisation, ACP, choix de K (coude et silhouette), K-means et CAH (Ward).
4. **Classification** : arbre de décision et Random Forest, avec `class_weight="balanced"`,
   réglés et comparés sur la validation.
5. **Évaluation finale** du meilleur modèle sur le test.

## Résultats

### Segmentation (K = 3)

| Segment | Clients | Profil | Taux de réponse |
|---|---|---|---|
| 0 | 634 | Jeunes familles à petit budget | 9,3 % |
| 1 | 335 | Clients aisés et gros acheteurs | 28,7 % |
| 2 | 357 | Familles établies, chasseuses de promotions | 12,3 % |

K-means : silhouette 0,224 ; 87,5 % d'accord avec la CAH (Ward).

### Classification (validation)

| Modèle | Accuracy | Précision | Rappel | F1 | AUC |
|---|---|---|---|---|---|
| Arbre de décision (profondeur 3) | 0,632 | 0,274 | 0,866 | 0,416 | 0,780 |
| Random Forest (200 arbres, profondeur 7) | **0,824** | **0,443** | 0,642 | **0,524** | **0,876** |

Modèle retenu (meilleure AUC) : **Random Forest**.

### Test (Random Forest)

Accuracy 0,844 · Précision 0,489 · Rappel 0,642 · F1 0,555 · **AUC 0,875**

En ciblant les clients signalés par le modèle, la campagne toucherait 64 % des clients
intéressés avec un taux de réponse de 49 %, contre 15 % pour un envoi à tous les clients.

## Pistes d'amélioration

- Rééquilibrer les classes (SMOTE) ou ajuster le seuil de décision.
- Régler les hyperparamètres par validation croisée.
- Tester le gradient boosting.
- Ajouter le segment comme variable des modèles supervisés.
