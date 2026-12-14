# Guide Kaggle — benchmark courant à 11 modèles

Le notebook de référence de l'exécution Kaggle courante est [`notebooks/phase2_kaggle_11_models.ipynb`](notebooks/phase2_kaggle_11_models.ipynb). Il compare deux baselines et neuf modèles d'apprentissage sur les sorties `AEa`, `AEr`, `Pmax` et `Smax`.

## Préparer l'exécution

1. Importer le notebook dans Kaggle.
2. Ajouter le dataset préparé contenant `sinert_clean.parquet` et `window_index.parquet`.
3. Vérifier les chemins d'entrée des premières cellules et sélectionner l'accélérateur disponible si nécessaire.
4. Exécuter le notebook du début à la fin.
5. Vérifier que les fichiers d'export sont créés dans `/kaggle/working/` et que chacun des 11 modèles apparaît dans les prédictions.

Le benchmark courant utilise un historique de 672 pas de 15 minutes pour prédire le pas suivant. Les prédictions sont ordonnées dans le temps ; ne pas mélanger le jeu courant avec les notebooks natifs à horizon de 96 pas.

## Exports à récupérer

Copier dans `phase2_benchmark_results/` :

- `benchmark_predictions_all_models_kaggle_11.csv`
- `benchmark_resource_usage_kaggle_11.csv`

Le premier fichier doit contenir 11 modèles et les colonnes `real_*` / `pred_*` pour `AEa`, `AEr`, `Pmax` et `Smax`. Le fichier des ressources contient les durées d'entraînement et, lorsque disponibles, les nombres de paramètres.

Les exports actuellement présents sont déjà utilisés par les résultats des Phases 3 et 4. Après avoir remplacé ces entrées par une nouvelle exécution, régénérer les phases dans cet ordre :

```powershell
.\.venv\Scripts\python.exe -m src.phase3_billing
.\.venv\Scripts\python.exe -m src.phase4_evaluation
.\.venv\Scripts\python.exe -m pytest -q
```

## Notebooks historiques

`PHASE2_BENCHMARK_14_MODELS.ipynb`, `phase2_kaggle_benchmark.ipynb` et `PHASE2_REMOTE_EXECUTION_GUIDE.md` décrivent d'autres variantes du benchmark, notamment le pipeline natif à 14 modèles. Leurs sorties ne doivent pas être mélangées avec les exports à 11 modèles qui servent de référence au rapport courant.
