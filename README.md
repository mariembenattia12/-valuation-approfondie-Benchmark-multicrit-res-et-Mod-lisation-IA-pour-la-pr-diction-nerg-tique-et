# Projet SINERT — Analyse et prévision énergétique de SUP'COM

Projet d'analyse des mesures énergétiques du compteur virtuel SINERT, de comparaison de modèles de prévision, d'estimation tarifaire et de visualisation des résultats.

## État de référence

- Le benchmark utilisé actuellement par les Phases 3 et 4 est l'export Kaggle à **11 modèles** dans `phase2_benchmark_results/benchmark_predictions_all_models_kaggle_11.csv`.
- Il prédit les quatre cibles `AEa`, `AEr`, `Pmax` et `Smax` au pas suivant, à partir de 672 pas d'historique et 11 variables.
- La période test va du 8 septembre 2025 au 28 février 2026 ; chaque modèle possède 16 585 timestamps.
- La facturation est calculée en mode uniforme à 0,291 TND/kWh. La couverture est inférieure à 100 % et quelques timestamps sont interpolés ; les montants ne sont pas des factures officielles pour chaque mois.
- Le classement multicritère place actuellement XGBoost, Random Forest puis SVR.
- Le benchmark natif historique à 14 modèles et ses notebooks restent des pistes distinctes ; ne pas les mélanger avec les exports Kaggle à 11 modèles.

Le rapport de référence et ses limites sont dans [`FINAL_REPORT/report.pdf`](FINAL_REPORT/report.pdf). Les sources modifiables du rapport sont dans `FINAL_REPORT/`.

## Structure du dépôt

| Dossier | Contenu |
|---|---|
| `app/` | Tableau de bord Streamlit |
| `config/` | Paramètres tarifaires |
| `data/raw/` | Emplacement local des données brutes SINERT (non versionnées) |
| `data/processed/` | Exports préparés locaux (non versionnés) |
| `notebooks/` | Exploration, préparation, benchmark et exécution Kaggle |
| `phase2_benchmark_results/` | Exports de prédictions, ressources et configurations Phase 2 |
| `src/` | Pipelines et modules réutilisables |
| `results/` | Résultats de Phase 1, facturation et classement |
| `tests/` | Tests automatisés |
| `FINAL_REPORT/` | Rapport final PDF et sources |
| `doc/` | Contrat et facture de référence |

Les fichiers bruts SINERT ne sont pas inclus. Il faut les fournir dans `data/raw/SINERT_DATA_CONCENTRATOR/` ou charger les exports préparés attendus avant de rejouer les pipelines.

## Installation locale

Avec PowerShell :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Les entraînements de deep learning sont conçus pour l'environnement Kaggle décrit dans `KAGGLE_GUIDE.md` et les notebooks de `notebooks/`. Le dashboard et le calcul des Phases 3 et 4 utilisent les résultats/exportations disponibles localement.

## Exécution des résultats actuels

Après avoir placé l'export Kaggle à 11 modèles et les données préparées dans leurs emplacements attendus :

```powershell
.\.venv\Scripts\python.exe -m src.phase3_billing
.\.venv\Scripts\python.exe -m src.phase4_evaluation
```

Les résultats sont écrits dans `results/resultats_phase3/` et `results/resultats_phase4/`. Les modules vérifient que l'ensemble des modèles est cohérent entre les phases.

Lancer les tests :

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Lancer le tableau de bord :

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

Régénérer le rapport PDF :

```powershell
.\.venv\Scripts\python.exe FINAL_REPORT\build_pdf.py
```

## Livrables et précautions d'interprétation

- `results/resultats_phase3/phase3_facturation_resume.csv` : montants recalculés depuis les mesures et les prévisions. Le libellé « Réelle » dans l'application désigne les mesures réelles, pas une facture STEG officielle de chaque mois.
- `results/resultats_phase4/phase4_classement.csv` : classement à sept critères de poids égal ; le nombre de paramètres est exclu quand il n'est pas comparable/disponible.
- La facture de référence septembre 2026 permet de vérifier la formule tarifaire, mais ce mois n'est pas présent dans la période de test.
- `results/donnees_manquantes_detaillees_phase1.csv` et `results/jours_avec_mesures_manquantes_phase1.pdf` recensent les trous de l'export préparé de Phase 1 ; ils ne prouvent pas à eux seuls que les mesures manquaient dans les fichiers bruts.
