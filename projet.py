from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (silhouette_score, accuracy_score, precision_score,recall_score, f1_score, roc_auc_score, confusion_matrix)
from scipy.cluster.hierarchy import linkage, dendrogram

#Dossier où sont enregistrés les graphiques

dossier = Path(__file__).parent
dossier_fig = dossier / "figures"
dossier_fig.mkdir(exist_ok=True)
#Chargement des données (fichier séparé par des tabulations)
 
data = pd.read_csv(dossier / "marketing_campaign.csv", sep="\t")
#Exploration
print(data.shape)
print(data.head())
print(data.dtypes)
print(data.isnull().sum())
print(data["Response"].value_counts())
# Création de 2 variables utiles

data["Age"] = 2014 - data["Year_Birth"]
data["Depense_totale"] = (data["MntWines"] + data["MntFruits"] + data["MntMeatProducts"]+ data["MntFishProducts"] + data["MntSweetProducts"] + data["MntGoldProds"])

# 3. Nettoyage des données
# a) Valeurs manquantes : on supprime les clients sans revenu

data = data.dropna(subset=["Income"])
# b) Colonnes inutiles : l'identifiant et les 2 colonnes constantes

print(data.nunique()[data.nunique() == 1])
data = data.drop(columns=["ID", "Z_CostContact", "Z_Revenue"])
# c) Valeurs aberrantes

print(data[data["Age"] > 100][["Year_Birth", "Age"]])
print(data.sort_values("Income", ascending=False)["Income"].head())
data = data[data["Age"] <= 100]           # âges impossibles (erreurs de saisie)
data = data[data["Income"] < 200000]      # revenu isolé, très au-dessus des autres

# d) Date d'inscription : texte → date
data["Dt_Customer"] = pd.to_datetime(data["Dt_Customer"], dayfirst=True)
# e) Vérification
print(data.shape)
print("Valeurs manquantes :", data.isnull().sum().sum())
print(data[["Age", "Income"]].describe())
#Histogrammes des principales variables
colonnes = ["Age", "Income", "Depense_totale", "Recency","NumWebPurchases", "NumStorePurchases"]
data[colonnes].hist(figsize=(12, 8), bins=30, edgecolor="black")
plt.suptitle("Distribution des principales variables")
plt.tight_layout()
plt.savefig(dossier_fig / "histogrammes.png", dpi=200, bbox_inches="tight")
plt.show()

#Revenu selon la réponse à la campagne

plt.hist(data[data["Response"] == 0]["Income"], bins=30, alpha=0.5, label="N'a pas répondu (0)")
plt.hist(data[data["Response"] == 1]["Income"], bins=30, alpha=0.5, label="A répondu (1)")
plt.xlabel("Revenu annuel")
plt.ylabel("Nombre de clients")
plt.title("Revenu selon la réponse à la campagne")
plt.legend()
plt.savefig(dossier_fig / "revenu_response.png", dpi=200, bbox_inches="tight")
plt.show()
#Profil des clients selon leur réponse à la campagne

variables = ["Age", "Income", "Kidhome", "Teenhome", "Recency","MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts","MntSweetProducts", "MntGoldProds","NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases","NumStorePurchases", "NumWebVisitsMonth"]
moyennes = data.groupby("Response")[variables].mean()
print(moyennes.T.round(1))
moyennes_std = (moyennes - data[variables].mean()) / data[variables].std()
moyennes_std.index = ["N'a pas répondu (0)", "A répondu (1)"]
moyennes_std.T.plot(kind="barh", figsize=(10, 8))
plt.axvline(0, color="black")
plt.xlabel("Écart à la moyenne générale (en écarts-types)")
plt.title("Profil des clients selon leur réponse à la campagne")
plt.tight_layout()
plt.savefig(dossier_fig / "profil_response.png", dpi=200, bbox_inches="tight")
plt.show()

#Préparation de X et y

# Ancienneté du client (en jours) à la date de la dernière inscription
data["Anciennete"] = (data["Dt_Customer"].max() - data["Dt_Customer"]).dt.days
# X = les caractéristiques numériques, y = la cible
# (les variables texte Education et Marital_Status ne sont pas utilisées)
y = data["Response"]
X = data.drop(columns=["Response", "Dt_Customer", "Year_Birth", "Education", "Marital_Status"])
#Division en train (60 %) / validation (20 %) / test (20 %)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=1, stratify=y_temp)
print(X_train.shape, X_val.shape, X_test.shape)
print(y_train.mean(), y_val.mean(), y_test.mean())

#SEGMENTATION (non supervisé), sur le train

# Étape 1 : les variables de segmentation

vars_seg = ["Age", "Income", "Kidhome", "Teenhome", "Recency", "Anciennete","MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts","MntSweetProducts", "MntGoldProds","NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases","NumStorePurchases", "NumWebVisitsMonth"]
X_seg = X_train[vars_seg]
# Étape 2 : standardisation

scaler_seg = StandardScaler()
X_seg_std = scaler_seg.fit_transform(X_seg)

# Étape 3 : ACP

pca = PCA()
X_seg_pca = pca.fit_transform(X_seg_std)
print(np.cumsum(pca.explained_variance_ratio_).round(2))
plt.scatter(X_seg_pca[:, 0], X_seg_pca[:, 1], s=10)
plt.xlabel("CP1")
plt.ylabel("CP2")
plt.title("Clients projetés sur les 2 premiers axes de l'ACP")
plt.savefig(dossier_fig / "acp.png", dpi=200, bbox_inches="tight")
plt.show()

# Étape 4 : choix de K (silhouette et coude)

inerties = []
silhouettes = []
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=0)
    clustering = kmeans.fit_predict(X_seg_std)
    inerties.append(kmeans.inertia_)
    silhouettes.append(silhouette_score(X_seg_std, clustering))
    print(k, "clusters : silhouette =", round(silhouettes[-1], 3))

plt.plot(range(2, 11), inerties, marker="o")
plt.xlabel("Nombre de clusters K")
plt.ylabel("Inertie intra-classe")
plt.title("Méthode du coude")
plt.savefig(dossier_fig / "coude.png", dpi=200, bbox_inches="tight")
plt.show()
plt.plot(range(2, 11), silhouettes, marker="o")
plt.xlabel("Nombre de clusters K")
plt.ylabel("Silhouette")
plt.title("Silhouette selon K")
plt.savefig(dossier_fig / "silhouette.png", dpi=200, bbox_inches="tight")
plt.show()

# Étape 5 : K-means final

K = 3   # choisi avec la méthode du coude et la silhouette

kmeans = KMeans(n_clusters=K, n_init=10, random_state=0)
clusters = kmeans.fit_predict(X_seg_std)
print("Inertie :", round(kmeans.inertia_, 1))
print("Silhouette :", round(silhouette_score(X_seg_std, clusters), 3))
for c in range(K):
    plt.scatter(X_seg_pca[clusters == c, 0], X_seg_pca[clusters == c, 1], s=10, label="Segment " + str(c))
plt.xlabel("CP1")
plt.ylabel("CP2")
plt.title("Segments K-means (K = " + str(K) + ")")
plt.legend()
plt.savefig(dossier_fig / "kmeans.png", dpi=200, bbox_inches="tight")
plt.show()

# Étape 6 : comparaison avec la CAH 

Z = linkage(X_seg_std, method="ward")
dendrogram(Z, truncate_mode="lastp", p=20)
plt.title("Dendrogramme (méthode de Ward)")
plt.ylabel("Distance de fusion")
plt.savefig(dossier_fig / "dendrogramme.png", dpi=200, bbox_inches="tight")
plt.show()

cah = AgglomerativeClustering(n_clusters=K, linkage="ward")
clusters_cah = cah.fit_predict(X_seg_std)
print("Silhouette CAH :", round(silhouette_score(X_seg_std, clusters_cah), 3))
print(pd.crosstab(clusters, clusters_cah, rownames=["K-means"], colnames=["CAH"]))

# Étape 7 : description des segments
profils = X_seg.copy()
profils["Cluster"] = clusters
profils["Response"] = y_train.values
print(profils.groupby("Cluster").mean().round(1).T)
print(profils["Cluster"].value_counts().sort_index())
print("Taux de réponse par segment (%) :")
print((profils.groupby("Cluster")["Response"].mean() * 100).round(1))


# 10. PRÉDICTION (supervisé) : arbre de décision

#Étape 1 : un arbre sans limite de profondeur
arbre = DecisionTreeClassifier(class_weight="balanced", random_state=0)
arbre.fit(X_train, y_train)
print("Profondeur :", arbre.get_depth())
print("Accuracy train :", round(accuracy_score(y_train, arbre.predict(X_train)), 3))
print("Accuracy validation :", round(accuracy_score(y_val, arbre.predict(X_val)), 3))


#Étape 2 : choisir la profondeur maximale sur la validation
for d in range(1, 11):
    arbre = DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=0)
    arbre.fit(X_train, y_train)
    y_pred = arbre.predict(X_val)
    y_proba = arbre.predict_proba(X_val)[:, 1]
    print("Profondeur", d,": F1 =", round(f1_score(y_val, y_pred), 3),"| AUC =", round(roc_auc_score(y_val, y_proba), 3))
    

# Étape 3 : l'arbre retenu, évalué sur la validation
profondeur = 3
arbre = DecisionTreeClassifier(max_depth=profondeur, class_weight="balanced", random_state=0)
arbre.fit(X_train, y_train)
y_pred = arbre.predict(X_val)
y_proba = arbre.predict_proba(X_val)[:, 1]
print("ARBRE DE DÉCISION (validation)")
print(confusion_matrix(y_val, y_pred))
print("Accuracy  :", round(accuracy_score(y_val, y_pred), 3))
print("Précision :", round(precision_score(y_val, y_pred), 3))
print("Rappel    :", round(recall_score(y_val, y_pred), 3))
print("F1        :", round(f1_score(y_val, y_pred), 3))
print("AUC       :", round(roc_auc_score(y_val, y_proba), 3))

# Étape 4 : dessiner l'arbre
plt.figure(figsize=(16, 8))
plot_tree(arbre, feature_names=X_train.columns, class_names=["Non", "Oui"],
          filled=True, fontsize=8)
plt.title("Arbre de décision (profondeur " + str(profondeur) + ")")
plt.savefig(dossier_fig / "arbre.png", dpi=200, bbox_inches="tight")
plt.show()

# 11. PRÉDICTION (supervisé) : Random Forest

# Étape 1 : une forêt avec les réglages par défaut
foret = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=0)
foret.fit(X_train, y_train)
print("Accuracy train :", round(accuracy_score(y_train, foret.predict(X_train)), 3))
print("Accuracy validation :", round(accuracy_score(y_val, foret.predict(X_val)), 3))
# Étape 2 : choisir la profondeur maximale des arbres sur la validation
for d in [3, 5, 7, 10, None]:
    foret = RandomForestClassifier(n_estimators=200, max_depth=d,class_weight="balanced", random_state=0)
    foret.fit(X_train, y_train)
    y_pred = foret.predict(X_val)
    y_proba = foret.predict_proba(X_val)[:, 1]
    print("Profondeur", d,": F1 =", round(f1_score(y_val, y_pred), 3),"| AUC =", round(roc_auc_score(y_val, y_proba), 3))

# Étape 3 : la forêt retenue, évaluée sur la validation
profondeur_rf = 7

foret = RandomForestClassifier(n_estimators=200, max_depth=profondeur_rf,class_weight="balanced", random_state=0)
foret.fit(X_train, y_train)
y_pred = foret.predict(X_val)
y_proba = foret.predict_proba(X_val)[:, 1]

print("RANDOM FOREST (validation)")
print(confusion_matrix(y_val, y_pred))
print("Accuracy  :", round(accuracy_score(y_val, y_pred), 3))
print("Précision :", round(precision_score(y_val, y_pred), 3))
print("Rappel    :", round(recall_score(y_val, y_pred), 3))
print("F1        :", round(f1_score(y_val, y_pred), 3))
print("AUC       :", round(roc_auc_score(y_val, y_proba), 3))

import joblib

# 13. COMPARAISON DES MODÈLES (validation)
# Chaque modèle avec les données de validation qui lui correspondent
modeles = {
    "Arbre de décision": (arbre, X_val, X_test),
    "Random Forest": (foret, X_val, X_test),
}

resultats = {}
for nom, (modele, Xv, Xt) in modeles.items():
    y_pred = modele.predict(Xv)
    y_proba = modele.predict_proba(Xv)[:, 1]
    resultats[nom] = {
        "Accuracy": accuracy_score(y_val, y_pred),
        "Précision": precision_score(y_val, y_pred),
        "Rappel": recall_score(y_val, y_pred),
        "F1": f1_score(y_val, y_pred),
        "AUC": roc_auc_score(y_val, y_proba),
    }

tableau = pd.DataFrame(resultats).T.round(3)
print("COMPARAISON DES MODÈLES (validation)")
print(tableau)

# Le meilleur modèle = la meilleure AUC sur la validation
meilleur = tableau["AUC"].idxmax()
print("Meilleur modèle :", meilleur)

#ÉVALUATION FINALE DU MEILLEUR MODÈLE SUR LE TEST
modele_final, _, X_test_final = modeles[meilleur]
y_pred = modele_final.predict(X_test_final)
y_proba = modele_final.predict_proba(X_test_final)[:, 1]

print("ÉVALUATION FINALE SUR LE TEST :", meilleur)
print(confusion_matrix(y_test, y_pred))
print("Accuracy  :", round(accuracy_score(y_test, y_pred), 3))
print("Précision :", round(precision_score(y_test, y_pred), 3))
print("Rappel    :", round(recall_score(y_test, y_pred), 3))
print("F1        :", round(f1_score(y_test, y_pred), 3))
print("AUC       :", round(roc_auc_score(y_test, y_proba), 3))

dossier_donnees = dossier / "donnees"
dossier_modeles = dossier / "modeles"
dossier_donnees.mkdir(exist_ok=True)
dossier_modeles.mkdir(exist_ok=True)

pd.concat([X_train, y_train], axis=1).to_csv(dossier_donnees / "train.csv", index=False)
pd.concat([X_val, y_val], axis=1).to_csv(dossier_donnees / "validation.csv", index=False)
pd.concat([X_test, y_test], axis=1).to_csv(dossier_donnees / "test.csv", index=False)
joblib.dump(arbre, dossier_modeles / "arbre_decision.joblib")
joblib.dump(foret, dossier_modeles / "random_forest.joblib")
joblib.dump(kmeans, dossier_modeles / "kmeans_segmentation.joblib")
joblib.dump(scaler_seg, dossier_modeles / "scaler_segmentation.joblib")
print("Fichiers enregistrés dans", dossier_donnees, "et", dossier_modeles)