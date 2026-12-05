# Exécution du benchmark natif des 14 modèles sur Kaggle

Le notebook [06_benchmark_native_14_models.ipynb](<C:/Évaluation approfondie2/notebooks/06_benchmark_native_14_models.ipynb>) produit directement 96 prédictions de 15 minutes pour chacun des 14 modèles.

## Sur Kaggle

1. Importer le projet ou le notebook dans Kaggle.
2. Ajouter le fichier `data/processed/sinert_features.csv` comme dataset ou le téléverser dans le notebook.
3. Vérifier que le chemin `ROOT` pointe vers le dossier contenant `data/processed/`.
4. Dans les paramètres Kaggle, sélectionner `GPU` comme accélérateur.
5. Exécuter toutes les cellules du notebook.
6. Vérifier que la configuration affiche :

```text
Modèles programmés : 14
native_15min_predictions: True
interpolation_used: False
```

## Fichiers à récupérer

Copier les fichiers suivants dans `results/resultats_phase2/` du projet local :

- `benchmark_predictions_all_models_15min.csv`
- `benchmark_metrics_all_models_15min.csv`
- `benchmark_resource_usage_15min.csv`
- `benchmark_configuration_15min.json`
- les fichiers `*_native_15min.keras` des modèles profonds

Le fichier de prédictions doit contenir les 14 modèles et les colonnes `real_*`, `pred_*` pour `AEa`, `AEr`, `Pmax` et `Smax`.

## Après le retour dans le projet

Exécuter, dans cet ordre :

1. [07_facturation_native.ipynb](<C:/Évaluation approfondie2/notebooks/07_facturation_native.ipynb>) ;
2. [08_evaluation_multicriteres.ipynb](<C:/Évaluation approfondie2/notebooks/08_evaluation_multicriteres.ipynb>) ;
3. [09_validation_corrections.ipynb](<C:/Évaluation approfondie2/notebooks/09_validation_corrections.ipynb>).

La Phase 3 vérifiera alors `complete_15min_model_predictions=True` pour les 14 modèles, et la Phase 4 recalculera le classement complet avec les temps d’entraînement et les ressources exportés depuis Kaggle.
