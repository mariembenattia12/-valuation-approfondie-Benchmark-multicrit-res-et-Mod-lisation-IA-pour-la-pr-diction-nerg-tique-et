# Exécution distante du benchmark Phase 2

Le notebook `PHASE2_BENCHMARK_14_MODELS.ipynb` réutilise le pipeline natif
existant. Il refuse de démarrer sur un noyau local et exige un GPU par défaut.
Il n'entraîne aucun modèle tant que l'utilisateur n'exécute pas la cellule de
benchmark.

## Fichiers à fournir au runtime

Préparer cette arborescence d'entrée, sans les données brutes :

```text
phase2_remote_input/
├── data/
│   └── processed/
│       └── sinert_features.csv
├── src/
│   ├── __init__.py
│   ├── benchmark_native_15min.py
│   ├── benchmark_native_all_models.py
│   ├── phase3_billing.py
│   ├── phase3_billing_native.py
│   └── tariff.py
├── config/
│   └── tariff_steg_mt_2026.json
└── requirements-phase2-remote.txt
```

Le CSV `data/processed/sinert_features.csv` est la sortie de Phase 1. Ne
téléverser ni les exports SINERT bruts ni les résultats locaux des trois
modèles : le notebook ne les utilise pas comme résultats complets.

## Google Colab depuis VS Code

1. Installer les extensions VS Code **Python**, **Jupyter** et **Colab** de
   Google :
   - [Google Colab extension](https://marketplace.visualstudio.com/items?itemName=Google.colab)
   - [Guide de l'extension Colab pour VS Code](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)
2. Ouvrir `notebooks/PHASE2_BENCHMARK_14_MODELS.ipynb`.
3. Cliquer sur **Select Kernel** → **Colab** → **Auto Connect**, ou choisir
   **New Colab Server**. Se connecter au compte Google dans le navigateur et
   autoriser le retour vers VS Code. Choisir un runtime avec GPU si proposé.
4. Téléverser l'arborescence `phase2_remote_input/` vers le serveur Colab par
   l'explorateur Colab de VS Code (**Upload to Colab**). Le notebook détecte
   le dossier, ou permet de fixer `INPUT_ROOT` dans la cellule de configuration.
5. Exécuter les cellules de haut en bas. La cellule Drive demande une
   autorisation Google; elle place les checkpoints dans
   `MyDrive/phase2_benchmark_results/` pour qu'ils survivent à la session.
6. Vérifier la cellule d'environnement : elle doit annoncer Colab et un GPU
   TensorFlow. Si aucun GPU n'est disponible, le benchmark s'arrête par défaut.

La connexion est manuelle : l'extension ne sera pas installée ou authentifiée
par le notebook.

## Kaggle

Le sélecteur de noyau Jupyter standard de VS Code ne fournit pas de source de
noyau Kaggle équivalente à l'extension Colab. Pour Kaggle :

1. Importer/téléverser le notebook dans l'interface Kaggle.
2. Ajouter un Dataset contenant l'arborescence `phase2_remote_input/`.
3. Dans les paramètres du notebook Kaggle, activer un accélérateur GPU et
   l'accès Internet si l'installation de dépendances est nécessaire.
4. Exécuter toutes les cellules dans Kaggle. Les résultats sont écrits sous
   `/kaggle/working/phase2_benchmark_results/` et une archive ZIP de checkpoint
   est actualisée après chaque modèle.
5. Télécharger l'archive depuis les sorties du notebook Kaggle.

Le noyau distant Kaggle n'est pas supposé connecté à VS Code. L'édition peut
se faire dans VS Code, mais l'exécution Kaggle se fait dans l'interface Kaggle
(ou avec l'outil officiel [Kaggle CLI](https://github.com/Kaggle/kaggle-cli)).

## Ordre d'exécution

Exécuter les cellules dans l'ordre :

1. Présentation et contrôle strict du runtime distant.
2. Détection/configuration des chemins d'entrée et de sortie.
3. Installation des dépendances manquantes, sans remplacer TensorFlow fourni
   par Colab/Kaggle.
4. Copie en lecture seule des sources et de la sortie Phase 1 vers l'espace
   temporaire de travail.
5. Vérification du prétraitement, des fenêtres continues, du split
   chronologique et des 14 modèles.
6. Lancement explicite du benchmark. Chaque modèle est traité séparément;
   prédictions, métriques, ressources, poids disponibles et manifeste sont
   sauvegardés après chaque modèle. Relancer cette cellule après interruption
   reprend les modèles validés et ignore leurs checkpoints intègres.
7. Validation des horodatages de test communs, métriques, classements,
   graphiques, rapport et archive finale.
8. La facturation est optionnelle et désactivée par défaut; elle ne peut être
   exécutée qu'après la production des 14 modèles.

Le notebook garde les paramètres du script existant : fenêtre 672, horizon
96, stride 96, 12 epochs maximum, batch de 16 et early stopping de patience 3.
Les fenêtres qui traversent un trou de mesures sont exclues; les trous ne sont
pas interpolés.

## Fichiers générés

Le dossier `phase2_benchmark_results/` contient notamment :

- `benchmark_predictions_all_models_15min.csv` — colonnes et nom compatibles
  avec la Phase 3 locale.
- `benchmark_metrics_all_models_15min.csv` et
  `benchmark_resource_usage_15min.csv`.
- `benchmark_metrics_by_target.csv` et `benchmark_metrics_by_month.csv`.
- `benchmark_ranking_global.csv` et `benchmark_ranking_by_target.csv`.
- `benchmark_configuration_15min.json` et `phase2_report.md`.
- `checkpoints/` — sorties individuelles par modèle et manifeste de reprise.
- `models/` — fichiers Keras des architectures profondes, si le modèle les
  produit.
- `figures/` — comparaisons globales, par variable et par période.
- Les fichiers de Phase 3 optionnels si cette cellule a été activée.

L'archive `phase2_benchmark_results.zip` est produite à côté du dossier de
résultats. Une archive de checkpoint est actualisée après chaque modèle.

## Réintégration locale après le benchmark

1. Télécharger puis extraire `phase2_benchmark_results.zip`.
2. Copier les quatre fichiers canoniques ci-dessous dans
   `results/resultats_phase2/` du dépôt local, sans écraser d'autres sources
   ni modifier les données Phase 1 :
   - `benchmark_predictions_all_models_15min.csv`
   - `benchmark_metrics_all_models_15min.csv`
   - `benchmark_resource_usage_15min.csv`
   - `benchmark_configuration_15min.json`
3. Conserver les métriques détaillées, le classement, le rapport et les
   figures dans le dossier d'archive si besoin.
4. Transmettre l'archive ou ces résultats pour contrôler les 14 modèles et
   recalculer ensuite les Phases 3 et 4 localement. Ne considérer aucun
   classement actuel à trois modèles comme définitif.
