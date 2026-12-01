# %% [markdown]
# # PROJET : Analyse de données · régression linéaire, ANOVA, khi-2
# Nom, prénom : OTHMAN HADDAJI
# Bibliothèques : pandas, numpy, scipy, matplotlib, seaborn (statsmodels autorisé en option).
# Complétez les zones "# TODO". Commentez vos choix et interprétez TOUS vos résultats par écrit.
# %%
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
#import statsmodels.api as sm 
#import statsmodels.api as sm 
sns.set_theme(style="whitegrid")
ALPHA = 0.05

# %% PARTIE 0 : chargement et nettoyage (2 pts)
df = pd.read_csv("donnees_projet.csv")
print(df.head(5))
# TODO 0.1 : dimensions, types, valeurs manquantes par variable
#dimention du dataset 
print(df.shape)
#type des variable et information generale 
df.info()
#nombre des valeur manquantes par variable
print("Nombre de valeurs manquantes par variable:")
print(df.isnull().sum())
# TODO 0.2 : repérer une valeur aberrante dans heures_etude (describe, boxplot). Que faites-vous ? Justifiez.
print("l'étude descriptive de la variable heures_etude :")
print(df["heures_etude"].describe())
plt.figure(figsize=(8,5))
sns.boxplot(x=df["heures_etude"])
plt.title("Boxplot de la variable heures_etude")
plt.show()
# le describe et le boxplot montrent une valeur extremes et aberrante : un etudiant avec 95 heures d'etude 
#je supprime cette ligne de tableau de données 
#car c'est une erreur de saisie et elle peut fausser les résultats de l'analyse
df=df[df["heures_etude"]!=95].copy()
print("nouvelle valeur maximal ",df["heures_etude"].max())
# TODO 0.3 : construire le tableau d'analyse "d" sans valeurs manquantes sur les variables utilisées
variable_util = ["filiere","sexe","logement","assiduite","moyenne_bac","heures_etude","note_stat"]
d = df.dropna(subset=variable_util).copy()
print("Dimensions du tableau d'analyse d :", d.shape)
print(d.isnull().sum())
# %% PARTIE 1 : analyse descriptive (2 pts)
# TODO 1.1 : moyenne, écart-type, min, max de moyenne_bac, heures_etude, note_stat
print("l'analyse statistique:")
#print(d[["heures_etude","moyenne_bac","note_stat"]].describe())
print(d[["moyenne_bac", "heures_etude", "note_stat"]].agg(["mean", "std", "min", "max"]))
# TODO 1.2 : moyenne de note_stat par filière ; effectifs de chaque modalité qualitative
print("moyenne de note_stat par filière :")
print(d.groupby("filiere")["note_stat"].mean())

variables_qualitatives = ["filiere", "sexe", "logement", "assiduite"]
for vq in variables_qualitatives:
    print("Effectifs de chaque modalité de :",vq)
    print(d[vq].value_counts())
# TODO 1.3 : 2 graphiques commentés (histogramme et boxplot par exemple)
plt.figure(figsize=(8, 5))
plt.hist(d["note_stat"], bins=10)
plt.xlabel("Note de statistique")
plt.ylabel("Fréquence")
plt.title("Distribution des notes de statistique")
plt.show()
#L'histogramme montre que la majorité des étudiants ont des notes de statistique comprises entre 8 et 14.
# Les notes sont principalement concentrées autour de 10 à 12. 
# On remarque également que les notes très faibles et très élevées sont moins fréquentes.
# La distribution présente une forme globalement en cloche,
#ce qui suggère une répartition approximativement symétrique des notes.
plt.figure(figsize=(8, 5))
sns.boxplot(x="filiere", y="note_stat", data=d)
plt.xlabel("Filière")
plt.ylabel("Note de statistique")
plt.title("Boxplot des notes de statistique par filière")
plt.show()
# Les étudiants en Informatique ont les notes
# les plus élevées, avec une médiane proche de 13
# La Biologie présente une médiane proche de 11.
# La Chimie a la médiane la plus faible, proche de 10
# On observe quelques valeurs atypiques.

# %% PARTIE 2 : régression linéaire simple, note_stat ~ heures_etude (6 pts)
# TODO 2.1 : nuage de points. La relation semble-t-elle linéaire ?
plt.figure(figsize=(8, 5))
plt.scatter(d["heures_etude"], d["note_stat"])
plt.xlabel("Heures d'étud par semaine")
plt.ylabel("Note de statistique")
plt.title("Nuage de points : note_stat et heures_etud")
plt.show()
# Le nuage de points montre une relation positive entre
# les heures d'étude et la note de statistique.
# Plus les heures d'étude augmentent, plus la note
# a tendance à augmenter
# Les points suivent une tendance approximativement linéaire,
# mais restent dispersés.
# Une régression linéaire semble donc adaptée.
# TODO 2.2 : coefficient de corrélation r et son test
r, p_value = stats.pearsonr(d["heures_etude"], d["note_stat"])
print("Coefficient de corrélation r : ", r)
print("p-value du test de corrélation : ", p_value)
# Le coefficient r = 0.680 indique une corrélation
# positive assez forte entre les heures d'étude
# et les notes de statistique.
# La p-value est inférieure à 0.05
# On rejette H0 : la corrélation est significative.
# TODO 2.3 : estimer la droite (stats.linregress) ; écrire l'équation ; interpréter pente et ordonnée
res = stats.linregress(d["heures_etude"], d["note_stat"])
print("La pente est de : ", res.slope)
print("L'ordonnée à l'origine est de : ", res.intercept)
print("L'equation de la droite de régression est: note_stat = ", res.slope, " * heures_etude", " + ", res.intercept)
#Chaque heure d'étude supplémentaire par semaine est associée à une augmentation moyenne de la note de statistique de res.slope points,
# un etudiant qui etude 0 heures par semaine est prévu d'avoir une note de statistique de res.intercept points
# TODO 2.4 : R², p-value de la pente, intervalle de confiance de la pente
print("R²:", res.rvalue**2)
print("p-value de la pente :", res.pvalue)
# Intervalle de confiance de la pente
alpha = 0.05
ddl = len(d) - 2  # degré de liberté
val_crit = stats.t.ppf(1 - alpha / 2, ddl)
err_str = res.stderr
born_inf = res.slope-val_crit* err_str
born_sup = res.slope+val_crit* err_str
print("L'intervalle de confiance de la pente est:[", born_inf, ", ",born_sup, "]")
# TODO 2.5 : retrouver pente et ordonnée "à la main" (formules du cours) et comparer
x=d["heures_etude"]
y=d["note_stat"]
xbar=x.mean()
ybar=y.mean()
print("la moyenne de x :",xbar)
print("la moyenne de y :",ybar)
amanual=(((x-xbar)*(y-ybar)).sum()/((x-xbar)**2).sum())
print("la pente calculer a la main",amanual)
bmanual=ybar-amanual*xbar
print("y manual est:",bmanual)
print("comparaison")
print("pent manual est:",amanual)
print("pent manual est:",res.slope)

print("bmanual manual est:",bmanual)
print("pent manual est:",res.intercept)
#on observe que les valeur de pente et l'ordonnée calculée manualement sont identiques,a l'arrondi prés, a celles obtenues avec status.lineregress() 
# TODO 2.6 : prédire la note pour 10 h d'étude par semaine ; peut-on prédire pour 40 h ? pourquoi ?

note10heures = res.slope*10+res.intercept
print("Note predite pour 10 heures d'etude :", note10heures)
note40heures=res.slope*40+res.intercept
print ("la valeur predit par la 40 heures d'etude :",note40heures)
print("le maximum est :",d["heures_etude"].max())
print("le minimum est :",d["heures_etude"].min())
# La prediction pour 10 heures est une interpolation
# car 10 heures appartient à l'intervalle observé
# Pour 40 heures le calcul est possible,
# mais il s'agit d'une extrapolation
# Cette prédiction est moins fiable car 40 heures
# dépasse le maximum observé de 24,9 heures
# TODO 2.7 : résidus : graphique résidus vs ajustées, QQ-plot, test de Shapiro ; conditions respectées ?
res=stats.linregress(d["heures_etude"],d["note_stat"])
ypredit=res.slope*d["heures_etude"]+res.intercept
residu=d["note_stat"]-ypredit
print("quelque valeur predit ",ypredit.head(7))
print("quelque valeur de resudu ",residu.head(7))
#graphique résidus vs ajustées
plt.figure(figsize=(8,5))
plt.scatter(ypredit,residu)
plt.axhline(0,linestyle="--")
plt.xlabel("les valeur ajustee ")
plt.ylabel("=les valeur de residu")
plt.title("residu en fonction des valeur ajustée")
plt.show()
#QQ-plot, test de Shapiro
plt.figure(figsize=(5,8))
stats.probplot(residu,dist="norm",plot=plt)
plt.title("QQ plot de residu")
plt.show()
#test de Shapiro
shapiro_stat,saphiro_p=stats.shapiro(residu )
print("statistique de shapiro :",shapiro_stat)
print("p-value de shapiro:",saphiro_p)
# BONUS 2.8 : régression multiple (heures_etude + moyenne_bac) avec scikit-learn ou statsmodels ; comparer les R²
X = d[["heures_etude", "moyenne_bac"]].to_numpy()
y = d["note_stat"].to_numpy()
# Ajouter la constante
X = np.column_stack((np.ones(len(X)), X))
# Calculer les coefficients
coefficients = np.linalg.lstsq(X, y, rcond=None)[0]
# Notes prédites
y_predit_multiple = X @ coefficients
# Calcul du R² multiple
SC_res = ((y - y_predit_multiple)**2).sum()
SC_tot = ((y - y.mean())**2).sum()
r2_mult = 1 - SC_res / SC_tot
r2_simple = res.rvalue**2
print("Constante :", coefficients[0])
print("Coefficient heures d'étude :", coefficients[1])
print("Coefficient moyenne du bac :", coefficients[2])
print("R² simple :", r2_simple)
print("R² multiple :", r2_mult)
# %% PARTIE 3 : ANOVA à un facteur, note_stat ~ filiere (5 pts)
# TODO 3.1 : H0 et H1 ; boxplot de la note par filière
# H0: les moyenne des trois filière sont égales 
# H1: au moins une moyenne est différente
# les moyenne des filières
print(d.groupby("filiere")["note_stat"].mean())   
plt.figure (figsize=(8,5))
sns.boxplot(x="filiere",y="note_stat",data=d)
plt.xlabel("la filiere")
plt.ylabel("note statistique")
plt.title("note statistique par filier ")
plt.show()
# TODO 3.2 : vérifier les conditions : normalité par groupe (Shapiro), égalité des variances (Levene)
for filiere, groupe in d.groupby("filiere") :
    stat,p=stats.shapiro(groupe["note_stat"])
    print("filiere:",filiere)
    print("p value",p)
#les p value de troois filiere  est superieur a 0,05 ,on ne rejette pas H0.
#la condition de normalité semble respectée.
bio=d[d["filiere"]=="Biologie"]["note_stat"]
chimie=d[d["filiere"]=="Chimie"]["note_stat"]
info=d[d["filiere"]=="Informatique"]["note_stat"]
stat,p=stats.levene(bio,chimie,info)
print("satistique de lvene:",stat)
print("p-Value",p)
if p < ALPHA:
    print("On rejette H0 : les variances sont différentes.")
else:
    print("On ne rejette pas H0 : aucune différence significative entre les variances.")

# TODO 3.3 : calculer SC_entre, SC_intra, CM, F, ddl à la main puis comparer avec stats.f_oneway
moyenne_generale = d["note_stat"].mean()
moyennes=d.groupby("filiere")["note_stat"].mean()
effectifs=d.groupby("filiere")["filiere"].count()
#SC_entre
SC_entre=(effectifs*(moyennes-moyenne_generale)**2).sum()
print("moyenne generale ",moyenne_generale)
print("SC_entre",SC_entre)
#SC_intra
SC_intra = 0
for filiere, groupe in d.groupby("filiere"):
    moyenne = groupe["note_stat"].mean()
    SC_intra += ((groupe["note_stat"] - moyenne)**2).sum()
print("SC_intra :", SC_intra)
#degrés de liberté
N = len(d)
k = d["filiere"].nunique()

ddl_entre = k - 1
ddl_intra = N - k

print("ddl entre :", ddl_entre)
print("ddl intra :", ddl_intra)
# calcule des carrés moyen
CM_entre = SC_entre / ddl_entre
CM_intra = SC_intra / ddl_intra

print("CM entre :", CM_entre)
print("CM intra :", CM_intra)

F_manuel = CM_entre / CM_intra
print("F manuel :", F_manuel)

# Vérification avec scipy
F_scipy, p_value = stats.f_oneway(bio, chimie, info)

print("F avec scipy :", F_scipy)
print("p-value :", p_value)
# on observe que avec stats.f_oneway nous donne la meme resultats
# TODO 3.4 : F critique (stats.f.ppf) ; décision par comparaison F / F critique ET par la p-value
F_critique = stats.f.ppf(1 - ALPHA, ddl_entre, ddl_intra)

print("F critique :", F_critique)

# Comparaison avec F critique 
if F_manuel > F_critique:
    print("Avec F : on rejette H0")
else:
    print("Avec F : on ne rejette pas H0")
# Comparaison avec la p-value
if p_value < ALPHA:
    print("Avec la p-value : on rejette H0")
else:
    print("Avec la p-value : on ne rejette pas H0")

# TODO 3.5 : taille d'effet η² ; interprétation
SC_totale = SC_entre + SC_intra
eta2 = SC_entre / SC_totale
print("SC totale :", SC_totale)
print("Eta carré :", eta2)
print("Pourcentage :", eta2 * 100, "%")
#16,91% Variation expliquée par la filière
#83,09% variation non expliquee par la filière
# TODO 3.6 : comparaisons par paires (stats.tukey_hsd) : quelles filières diffèrent ?
tukey = stats.tukey_hsd(bio, chimie, info)
print("Résultats du test de Tukey :")
print(tukey)
# Afficher les p-values
print("P-values :")
print(tukey.pvalue)
# Afficher les intervalles de confiance
print("Intervalles de confiance :")
print(tukey.confidence_interval())
filieres = ["Biologie", "Chimie", "Informatique"]
for i in range(3):
    for j in range(i + 1, 3):
        p_tukey = tukey.pvalue[i, j]

        print(filieres[i], "et", filieres[j])
        if p_tukey < ALPHA:
            print("Différence significative")
        else:
            print("Différence non significative")
# BONUS 3.7 : test non paramétrique (stats.kruskal) ; conclusion identique ?

H, p_kruskal = stats.kruskal(bio, chimie, info)

print("Statistique H :", H)
print("p-value :", p_kruskal)

if p_kruskal < ALPHA:
    print("Kruskal : on rejette H0")
else:
    print("Kruskal : on ne rejette pas H0")

# Comparaison des décisions
if (p_value < ALPHA) == (p_kruskal < ALPHA):
    print("Les deux tests donnent la même décision.")
else:
    print("Les deux tests donnent des décisions différentes.")

# %% PARTIE 4 : khi-2 d'indépendance (5 pts)
# Deux couples à tester : (logement, assiduite) et (sexe, filiere)
# Pour CHAQUE couple :
# TODO 4.1 : H0, H1 ; tableau croisé observé (pd.crosstab)
# H0 : logement et assiduite sont independants
# H1 : logement et assiduite sont associés
tableau_observe = pd.crosstab(d["logement"],d["assiduite"])
print("Tableau des effectifs observes:")
print(tableau_observe)
tableau_sexe = pd.crosstab(d["sexe"],d["filiere"])
print("Tableau sexe / filiere :")
print(tableau_sexe)
# TODO 4.2 : tableau des effectifs théoriques calculés avec la formule du cours (ligne x colonne / total)
total_lignes = tableau_observe.sum(axis=1)
total_colonnes = tableau_observe.sum(axis=0)
total_general = tableau_observe.values.sum()

tableau_theorique = pd.DataFrame(
    np.outer(total_lignes, total_colonnes) / total_general,
    index=tableau_observe.index,
    columns=tableau_observe.columns
)
print(tableau_theorique)
lignes = tableau_sexe.sum(axis=1)
colonnes = tableau_sexe.sum(axis=0)
total = tableau_sexe.values.sum()

theorique_sexe = pd.DataFrame(
    np.outer(lignes, colonnes) / total,
    index=tableau_sexe.index,
    columns=tableau_sexe.columns
)

print("Effectifs théoriques sexe / filiere :")
print(theorique_sexe)
# TODO 4.3 : contribution de chaque cellule (O-E)²/E, puis le χ² total
contributions = (tableau_observe - tableau_theorique)**2 / tableau_theorique
print("Contributions de chaque cellule :")
print(contributions)
# Calcul du Khi-deux total
chi2_manuel = contributions.to_numpy().sum()
print("Khi-deux calculé à la main :", chi2_manuel)
contributions_sexe = (tableau_sexe - theorique_sexe)**2 / theorique_sexe
print("Contributions sexe / filière :")
print(contributions_sexe)
chi2_sexe = contributions_sexe.to_numpy().sum()
print("Khi-deux sexe / filière :", chi2_sexe)
# TODO 4.4 : ddl, χ² critique, p-value ; comparer avec stats.chi2_contingency
L, C = tableau_observe.shape
ddl = (L - 1) * (C - 1)
chi2_critique = stats.chi2.ppf(1 - ALPHA, ddl)
p_value_chi2 = stats.chi2.sf(chi2_manuel, ddl)
print("ddl :", ddl)
print("Khi-deux manuel :", chi2_manuel)
print("Khi-deux critique :", chi2_critique)
print("p-value :", p_value_chi2)
# Décision avec Khi-deux critique
if chi2_manuel > chi2_critique:
    print("Avec Khi-deux : on rejette H0")
else:
    print("Avec Khi-deux : on ne rejette pas H0")
# Décision avec p-value
if p_value_chi2 < ALPHA:
    print("Avec p-value : on rejette H0")
else:
    print("Avec p-value : on ne rejette pas H0")
# Comparaison avec scipy
chi2_scipy, p_scipy, ddl_scipy, attendu = stats.chi2_contingency(
    tableau_observe,
    correction=False
)
print("Khi-deux scipy :", chi2_scipy)
print("p-value scipy :", p_scipy)
print("ddl scipy :", ddl_scipy)
L2, C2 = tableau_sexe.shape
ddl_sexe = (L2 - 1) * (C2 - 1)
chi2_critique_sexe = stats.chi2.ppf(1 - ALPHA, ddl_sexe)
p_value_sexe = stats.chi2.sf(chi2_sexe, ddl_sexe)
print("ddl :", ddl_sexe)
print("Khi-deux calculé :", chi2_sexe)
print("Khi-deux critique :", chi2_critique_sexe)
print("p-value :", p_value_sexe)
chi2_auto_sexe, p_auto_sexe, ddl_auto_sexe, attendu_sexe = (
    stats.chi2_contingency(tableau_sexe, correction=False)
)
print("Khi-deux scipy :", chi2_auto_sexe)
print("p-value scipy :", p_auto_sexe)
print("ddl scipy :", ddl_auto_sexe)
# TODO 4.5 : vérifier la condition E >= 5 ; décision ; conclusion en une phrase
print(tableau_theorique)
# Vérifier si toutes les valeurs sont >= 5
condition = (tableau_theorique >= 5).all().all()
if condition:
    print("Condition E >= 5 respectée")
else:
    print("Condition E >= 5 non respectée")
# Conclusion pour logement et assiduité
if condition:
    if p_value_chi2 < ALPHA:
        print("Il existe une association significative entre le logement et l'assiduité.")
    else:
        print("Aucune association significative n'a été détectée entre le logement et l'assiduité.")
else:
    print("La condition des effectifs théoriques n'est pas respectée.")
    print("La conclusion du test du Khi-deux doit être interprétée avec prudence.")
print("Effectifs théoriques sexe / filière :")
print(theorique_sexe)
condition_sexe = (theorique_sexe >= 5).all().all()
if condition_sexe:
    print("Condition E >= 5 respectée")
else:
    print("Condition E >= 5 non respectée")

# Conclusion statistique
if condition_sexe:
    if p_value_sexe < ALPHA:
        print("Il existe une association significative entre le sexe et la filière.")
    else:
        print("Aucune association significative n'a été détectée entre le sexe et la filière.")
else:
    print("La condition des effectifs théoriques n'est pas respectée.")
    print("Il faut vérifier la validité du test avant de conclure.")
# TODO 4.6 : V de Cramér ; graphique en barres empilées en pourcentages
N = tableau_observe.values.sum()
L, C = tableau_observe.shape
v_cramer = np.sqrt(chi2_manuel / (N * min(L - 1, C - 1)))
print("V de Cramer :", v_cramer)
# Tableau des pourcentages par logement
pourcentages = pd.crosstab(
    d["logement"],
    d["assiduite"],
    normalize="index"
) * 100
print(pourcentages)
# Graphique en barres empilées
pourcentages.plot(
    kind="bar",
    stacked=True
)

plt.title("Assiduité selon le logement")
plt.xlabel("Logement")
plt.ylabel("Pourcentage (%)")
plt.legend(title="Assiduité")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# V de Cramér pour sexe et filière

N2 = tableau_sexe.values.sum()
L2, C2 = tableau_sexe.shape

v_cramer_sexe = np.sqrt(
    chi2_sexe / (N2 * min(L2 - 1, C2 - 1))
)

print("V de Cramér sexe / filière :", v_cramer_sexe)

# Graphique en pourcentages

pourcentages_sexe = pd.crosstab(
    d["sexe"],
    d["filiere"],
    normalize="index"
) * 100

pourcentages_sexe.plot(
    kind="bar",
    stacked=True
)

plt.title("Répartition des filières selon le sexe")
plt.xlabel("Sexe")
plt.ylabel("Pourcentage (%)")
plt.legend(title="Filière")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

print("V de Cramér logement / assiduité :", round(v_cramer, 3))
print("V de Cramér sexe / filière :", round(v_cramer_sexe, 3))

# Question de réflexion : pourquoi un khi-2 significatif ne prouve-t-il pas une relation de cause à effet ?
#Un test du Khi-deux significatif montre qu'il existe une association statistique entre deux variables qualitatives, 
# mais ne prouve pas qu'une variable est la cause de l'autre
# %% PARTIE 5 : synthèse (clarté, 0 pt ici, évalué dans le rapport)
# Rédigez dans le rapport une conclusion de 10 lignes reliant les trois méthodes.

