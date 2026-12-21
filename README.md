# TP5 : Classification avec un arbre de décision (Pipeline IRIS)

**Réalisé par :** Bounjoume Oussama

**Module :** Processus Décisionnel en Big Data

**Environnement :** Ubuntu VM · Docker · Apache Spark `3.5.0` (`jupyter/pyspark-notebook:spark-3.5.0`)

## 1. Objectifs du TP

* Construire un **Pipeline** Spark ML complet (`StringIndexer` → `VectorAssembler` → `DecisionTreeClassifier`), l'entraîner avec `.fit()` et prédire avec `.transform()`.
* Évaluer un classifieur multiclasse à l'aide de l'**accuracy**, du score **F1** et de la **matrice de confusion**.
* Régler le **Pipeline** entier par validation croisée avec `ParamGridBuilder` et `CrossValidator`.
* Interpréter l'arbre de décision (importance des variables et règles `toDebugString`), puis sauvegarder et recharger le `PipelineModel`.

## 2. Structure du dossier

```text
tp5_classification_iris/
├── README.md
├── tp5_classification_iris.ipynb
├── data/
│   └── iris.data
├── models/
│   └── iris_dt/
└── screenshots/
    ├── 01_partie0_setup.PNG
    ├── 02_a1_lecture_split.PNG
    ├── 03_a2_pipeline_pred.PNG
    ├── 04_a3_eval_arbre.PNG
    └── 05_a4_tuning_save.PNG
```

## 3. Mise en place (Ubuntu + Docker Spark 3.5.0)

Le TP est exécuté dans le conteneur local `tp4-spark` (`jupyter/pyspark-notebook:spark-3.5.0`) démarré sur le port `8888`.

![Docker Setup](screenshots/docker.PNG)

```bash
mkdir -p ~/Desktop/tp4_transformers_estimators/tp5_classification_iris/{data,models,screenshots}
cd ~/Desktop/tp4_transformers_estimators/tp5_classification_iris

# Téléchargement du jeu de données IRIS
curl -4 -L -o data/iris.data https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data
head -n 5 data/iris.data
wc -l data/iris.data
```

Accès à JupyterLab : `http://localhost:8888` (`work/tp5_classification_iris/tp5_classification_iris.ipynb`).

## 4. Résultats & Captures d'écran

### Partie 0 — Mise en place

* **Version Spark :** `Spark 3.5.0`
* **Fichier de données :** `data/iris.data` détecté (`150` lignes de données, `151` lignes avec ligne vide finale).

```text
Spark 3.5.0
data/iris.data -> présent
```

![Partie 0 - Setup](screenshots/01_partie0_setup.PNG)

---

### A1. Lire et séparer (`train` / `test`)

Répartition équilibrée de $50$ fleurs par espèce, séparées en $80\% / 20\%$ (`seed=42`) : $126$ observations d'entraînement et $24$ de test.

```text
+---------------+-----+
|        Species|count|
+---------------+-----+
|    Iris-setosa|   50|
| Iris-virginica|   50|
|Iris-versicolor|   50|
+---------------+-----+

126 24
A1 OK
```

![A1 - Lecture et séparation](screenshots/02_a1_lecture_split.PNG)

---

### A2. Le Pipeline : `fit()` puis `transform()`

Pipeline en 3 étapes : `StringIndexer` (`Species` → `label`), `VectorAssembler` (4 mesures → `features`), `DecisionTreeClassifier` (`maxDepth=5`, `seed=42`).

```text
+-----------+-----+----------+-------------+
|Species    |label|prediction|probability  |
+-----------+-----+----------+-------------+
|Iris-setosa|2.0  |2.0       |[0.0,0.0,1.0]|
|Iris-setosa|2.0  |2.0       |[0.0,0.0,1.0]|
|Iris-setosa|2.0  |2.0       |[0.0,0.0,1.0]|
|Iris-setosa|2.0  |2.0       |[0.0,0.0,1.0]|
|Iris-setosa|2.0  |2.0       |[0.0,0.0,1.0]|
+-----------+-----+----------+-------------+
only showing top 5 rows

A2 OK
```

![A2 - Pipeline et prédictions](screenshots/03_a2_pipeline_pred.PNG)

---

### A3. Évaluer et lire l'arbre

* **Accuracy test :** `1.0` (**train :** `0.992`)
* **F1 test :** `1.0` (**train :** `0.992`)
* **Matrice de confusion :** aucune erreur sur les $24$ observations du jeu de test ($6 + 7 + 11 = 24$).
* **Importance des variables :** `Petall` (index `2`) domine très largement avec $90.79\%$, suivi de `Petalw` (index `3`) avec $7.60\%$ et `Sepall` (index `0`) avec $1.62\%$.

```text
accuracy test: 1.0 train: 0.992
f1 test: 1.0 train: 0.992
+-----+----------+-----+
|label|prediction|count|
+-----+----------+-----+
|  0.0|       0.0|    6|
|  1.0|       1.0|    7|
|  2.0|       2.0|   11|
+-----+----------+-----+

(4,[0,2,3],[0.016150740242261104,0.9078908877840751,0.07595837197366376])
DecisionTreeClassificationModel: uid=DecisionTreeClassifier_42f2d70e8919, depth=5, numNodes=17, numClasses=3, numFeatures=4
  If (feature 2 <= 2.45)
   Predict: 2.0
  Else (feature 2 > 2.45)
   If (feature 2 <= 4.75)
    If (feature 3 <= 1.65)
     Predict: 0.0
    Else (feature 3 > 1.65)
     Predict: 1.0
   Else (feature 2 > 4.75)
    If (feature 3 <= 1.75)
     If (feature 2 <= 4.95)
      Predict: 0.0
     Else (feature 2 > 4.95)
      If (feature 3 <= 1.55)
       Predict: 1.0
      Else (feature 3 > 1.55)
       Predict: 0.0
    Else (feature 3 > 1.75)
     If (feature 2 <= 4.85)
      If (feature 0 <= 5.95)
       Predict: 0.0
      Else (feature 0 > 5.95)
       Predict: 1.0
     Else (feature 2 > 4.85)
      Predict: 1.0

A3 OK, accuracy test = 1.0
```

![A3 - Évaluation et arbre](screenshots/04_a3_eval_arbre.PNG)

---

### A4. Régler par validation croisée et sauvegarder

Grille de $6$ combinaisons (`maxDepth` $\in [2, 5, 8]$ et `minInstancesPerNode` $\in [1, 5]$) évaluée par `CrossValidator` ($3$ folds, métrique `f1`, `seed=42`).

* **F1 moyens (validation croisée) :** `[0.936, 0.936, 0.925, 0.927, 0.925, 0.927]`
* **Meilleurs paramètres :** `maxDepth = 2`, `minInstancesPerNode = 1`
* **F1 test (meilleur modèle) :** `0.958`
* **F1 test (modèle rechargé depuis `models/iris_dt`) :** `0.958`

```text
F1 moyens (validation): [0.936, 0.936, 0.925, 0.927, 0.925, 0.927]
meilleurs paramètres: maxDepth = 2 minInstancesPerNode = 1
F1 test: 0.958
F1 test (modèle rechargé): 0.958
A4 OK
```

![A4 - Validation croisée et sauvegarde](screenshots/05_a4_tuning_save.PNG)

## 5. Synthèse du workflow Spark ML

| Étape | Code |
| :--- | :--- |
| Lire | `spark.read.csv(chemin, inferSchema=True)` |
| Séparer | `train, test = df.randomSplit([0.8, 0.2], seed=42)` |
| Enchaîner | `Pipeline(stages=[...])` |
| Apprendre | `model = pipeline.fit(train)` |
| Prédire | `pred = model.transform(test)` |
| Mesurer | `MulticlassClassificationEvaluator(metricName=...).evaluate(pred)` |
| Régler | `CrossValidator(estimator, estimatorParamMaps, evaluator, numFolds)` |
| Sauvegarder | `best.write().overwrite().save("models/iris_dt")` puis `PipelineModel.load("models/iris_dt")` |

## 6. Arrêt propre du conteneur

```bash
docker stop tp4-spark
```