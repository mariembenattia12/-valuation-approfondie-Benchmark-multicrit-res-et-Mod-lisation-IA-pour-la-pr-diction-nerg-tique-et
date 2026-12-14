# Organisation des notebooks

## Parcours principal

1. `01_exploration.ipynb` — inspection des données disponibles.
2. `02_pretraitement.ipynb` — nettoyage, différenciation des compteurs et préparation des variables.
3. `03_visualisation.ipynb` — profils, distributions et couverture temporelle.
4. `04_parametres_consommation.ipynb` — totaux, pointes, creux et indicateurs de comportement.
5. `05_structuration_fenetres.ipynb` — exemples historiques de fenêtres.
6. `phase2_kaggle_11_models.ipynb` — benchmark Kaggle courant à 11 modèles ; c'est la source des exports utilisés par les Phases 3 et 4.

Après récupération des exports Kaggle, générer les résultats actuels avec les modules de la racine :

```powershell
.\.venv\Scripts\python.exe -m src.phase3_billing
.\.venv\Scripts\python.exe -m src.phase4_evaluation
```

Le calcul et le classement disposent aussi de notebooks d'exploration (`07_facturation.ipynb`, `08_evaluation_multicriteres.ipynb`), mais les modules Python constituent les commandes reproductibles de référence.

## Variantes historiques

- `06_benchmark.ipynb`, `06_benchmark_complet.ipynb` et `phase2_kaggle_benchmark.ipynb` contiennent des benchmarks antérieurs.
- `PHASE2_BENCHMARK_14_MODELS.ipynb`, `06_benchmark_native_14_models.ipynb`, `06_benchmark_15min.ipynb` et `07_facturation_native.ipynb` décrivent le benchmark natif à 14 modèles ou une prévision multi-horizon. Ils ne produisent pas le jeu à 11 modèles du rapport courant.
- `09_validation_corrections.ipynb` rassemble des vérifications ponctuelles ; les tests automatisés du dossier `tests/` sont la validation de référence pour le code.

Les variantes sont gardées pour la traçabilité des expériences, mais leurs résultats ne doivent pas être fusionnés sans vérifier les modèles, la période, le pas et l'horizon.
