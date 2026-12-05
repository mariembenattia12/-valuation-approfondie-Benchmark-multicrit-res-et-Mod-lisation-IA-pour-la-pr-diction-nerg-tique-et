# Rapport d’audit — Projet 2

Date de l’audit : 24 novembre 2026

Référentiel utilisé : `projet2.pdf`.

## Conclusion générale

Le projet est **substantiellement implémenté, mais non complet au sens strict du cahier des charges**.

Les phases techniques 1 à 5 sont représentées par du code, des notebooks et, pour les phases 1 à 4, des artefacts de calcul présents dans le workspace. Cependant :

- la Phase 0 (étude de l’art, analyse du besoin et revue bibliographique) n’est pas livrée sous forme de document ;
- la facturation prédite repose sur 199 points espacés d’environ 24 heures, soit seulement **1,0417 %** de la couverture 15 minutes ; elle ne constitue donc pas une facture mensuelle complète ;
- les critères « volume de paramètres » et « temps d’entraînement » ne sont pas intégrés au classement multi-critères ;
- le parsing des dates mixtes a été corrigé dans `pipeline.py` et `src/preprocessing.py` ;
- la Phase 1 a ensuite été rejouée intégralement le 24 novembre 2026 avec les données brutes actuelles : les sorties principales ont été régénérées et contrôlées ;
- la Phase 2 a ensuite été recalculée avec les nouvelles fenêtres ; les phases 3 et 4 doivent maintenant être recalculées à partir de ses nouvelles prédictions.

### État actualisé de la Phase 1

La Phase 1 est **terminée à 100 % sur son périmètre technique**. Les cinq notebooks ont été exécutés jusqu’à la dernière cellule, sans sortie de type erreur :

- 808 fichiers bruts SINERT détectés, 152 872 lignes chargées et 148 994 horodatages uniques ;
- 144 513 lignes conservées pour la modélisation après traitement des trous longs ; le fichier traité ne contient ni doublon d’horodatage ni valeur manquante ;
- visualisations, agrégations journalières/hebdomadaires/mensuelles/annuelles et paramètres de consommation régénérés ;
- calendrier SUP’COM chargé depuis `data/raw/calendrier_complete_SUPCOM_2022-2027.xlsx`, avec 10 périodes universitaires configurées ;
- fenêtres finales `X = (1322, 672, 11)` et `y = (1322,)`, sans valeur NaN.

## Légende

- **Réalisé** : exigence implémentée et étayée par du code ou un résultat présent.
- **Partiel** : une partie existe, mais une limite importante empêche de considérer l’exigence comme entièrement satisfaite.
- **Non réalisé / non vérifiable** : aucun livrable suffisant ou impossibilité de démontrer l’exigence dans l’état actuel du projet.

## Matrice de conformité

| Exigence du PDF | État | Éléments vérifiés | Écart ou réserve |
|---|---|---|---|
| Phase 0 — étude du contexte, problématique, objectifs, revue bibliographique et installation | **Partiel** | `README.md`, notebooks, `requirements.txt`, contrats et facture STEG dans `doc/` | Aucun rapport d’étude de l’art, aucune bibliographie et aucune analyse formelle du besoin n’ont été trouvés. |
| Phase 1 — chargement/concaténation des exports SINERT | **Réalisé** | `src/data_loader.py`, `pipeline.py`, `notebooks/01_exploration.ipynb` | 808 fichiers bruts détectés, 152 872 lignes chargées, 148 994 horodatages uniques, période du 2022-06-01 au 2026-09-01. |
| Phase 1 — nettoyage et imputation selon la durée des trous | **Réalisé** | `src/preprocessing.py`, `pipeline.py`, `notebooks/02_pretraitement.ipynb`, `data/processed/sinert_features.csv` | Les trous courts sont interpolés ; les trous longs sont exclus de la grille de modélisation. Le fichier final contient 144 513 lignes, sans doublon d’horodatage ni valeur manquante. |
| Phase 1 — visualisation | **Réalisé** | `notebooks/03_visualisation.ipynb`, graphiques `results/01_...` à `results/07_...` | Les visualisations ont été régénérées ; 144 513 lignes sont visualisables et 63 jours incomplets sont signalés. |
| Phase 1 — totaux journaliers, hebdomadaires, mensuels, annuels | **Réalisé** | `src/consumption.py`, `notebooks/04_parametres_consommation.ipynb`, `results/consommation_totaux.csv` | Calcul basé sur les différences de compteurs et excluant les ruptures de couverture. |
| Phase 1 — creux, pointes, durée des pics, moyennes et variabilité | **Réalisé** | `src/consumption.py`, `results/parametres_creux_pointe.csv`, `results/episodes_de_pointe.csv`, `results/moyennes_comportement.csv` | La logique d’activation/désactivation est une règle basée sur la moyenne globale ; elle est documentée mais reste une convention de projet. |
| Phase 1 — vacances universitaires et périodes d’études | **Réalisé** | `load_academic_breaks()`, `src/consumption.py`, `notebooks/04_parametres_consommation.ipynb`, `data/raw/calendrier_complete_SUPCOM_2022-2027.xlsx` | Le calendrier SUP’COM est chargé et 10 périodes universitaires sont utilisées dans la classification. |
| Phase 1 — fenêtres de 672 pas et 11 variables | **Réalisé** | `src/windowing.py`, `notebooks/05_structuration_fenetres.ipynb`, `data/processed/sinert_windows_672_spec.json` | La spécification confirme `X = (1322, 672, 11)`, `y = (1322,)`, 7 jours de contexte et aucune valeur NaN. |
| Phase 2 — baselines naïves `t-96` et `t-672` | **Réalisé** | `notebooks/phase2_kaggle_benchmark.ipynb`, artefacts `Naive_t96` et `Naive_t672` | Présentes dans les résultats Phase 2. |
| Phase 2 — SARIMAX avec variables exogènes | **Réalisé** | SARIMAX et variables calendaires dans `notebooks/phase2_kaggle_benchmark.ipynb` | Cinq variables calendaires sont utilisées ; `weather_columns: []` confirme l’absence de données météo, et `Smax` est explicitement modélisé sans exogène. |
| Phase 2 — Random Forest, XGBoost/LightGBM et SVR | **Réalisé** | Notebook Kaggle complet et 14 modèles dans `results/resultats_phase2/` | Les quatre modèles ont été entraînés localement après installation des dépendances optionnelles. |
| Phase 2 — LSTM, Bi-LSTM, GRU | **Réalisé** | Architectures dans le notebook Kaggle et fichiers `.keras` présents | Tête de régression multi-sorties à 4 sorties vérifiée. |
| Phase 2 — CNN-1D, ResNet-1D/TCN avec résidus et BatchNorm | **Réalisé** | Architectures dans le notebook Kaggle et résultats associés | Tête de régression multi-sorties vérifiée. |
| Phase 2 — Transformer et CNN-LSTM | **Réalisé** | Architectures dans le notebook Kaggle et résultats associés | Tête de régression multi-sorties vérifiée. |
| Phase 2 — benchmark complet des six familles | **Réalisé** | `notebooks/phase2_kaggle_benchmark.ipynb`, `results/resultats_phase2/` | 14 modèles entraînés : 2 baselines, SARIMAX, 4 modèles ML et 7 architectures Deep Learning ; sorties multi-cibles `AEa`, `AEr`, `Pmax`, `Smax`. |
| Phase 3 — grille STEG MT, plages horaires, puissance souscrite, facteur de puissance | **Réalisé** | `src/tariff.py`, `config/tariff_steg_mt_2026.json`, `src/phase3_billing.py`, tests de tarification | Les plages sont codées, mais la configuration de facturation utilisée est `uniforme_facture` à 0,291 TND/kWh, conformément à la facture de référence ; les postes horaires du contrat ne sont donc pas appliqués dans ce calcul. |
| Phase 3 — facture réelle/prédite et écarts TND/% | **Partiel** | `results/resultats_phase3/phase3_facturation_resume.csv`, détail mensuel et graphiques | Le calcul fonctionne, mais le fichier indique `billing_scope=phase2_test_predictions_sparse_windows`, 199 points, pas médian 1440 minutes et couverture 1,0417 %. |
| Phase 3 — rapprochement avec la facture STEG | **Réalisé** | `phase3_facture_steg_reconciliation.csv` | Erreur de rapprochement observée : environ -0,000127 TND. Cela valide le modèle sur la facture de référence, pas une facture prédite complète. |
| Phase 4 — MAPE, PDE, ΔFacture, RMSE, MAE, R² | **Réalisé** | `src/phase4_evaluation.py`, `phase4_metriques_detail.csv`, `phase4_classement.csv` | Les métriques sont calculées sur le test et agrégées par modèle. |
| Phase 4 — classement multi-critères | **Partiel** | Classement présent ; LightGBM est premier dans le résultat actuel | Les critères de ressources demandés par le PDF sont exclus du score : `parameter_count` et `training_time_seconds` ne sont pas utilisés. Les paramètres DL sont des estimations d’architecture et les temps d’entraînement sont absents. |
| Phase 5 — module historique | **Réalisé** | `app/dashboard.py` | Profils, évolution temporelle, pic, creux, filtres de dates et métriques historiques. |
| Phase 5 — arène de benchmarking | **Réalisé** | `app/dashboard.py` | Superposition réel/prédit et affichage de la matrice de classement pour les modèles sélectionnés. |
| Phase 5 — module financier | **Réalisé** | `app/dashboard.py` | Factures réelle/prédite, écarts et décomposition mensuelle des coûts. |
| Phase 5 — système d’alerte | **Réalisé** | `app/dashboard.py` | Alertes de dépassement de puissance souscrite et de facteur de puissance inférieur à 0,9, y compris un indicateur sur les prédictions. |
| Phase 5 — validation d’exécution du dashboard | **Non vérifiable complètement** | Compilation Python réussie et Streamlit présent | Aucun test automatisé de l’interface ni test d’acceptation end-to-end n’est fourni dans le projet. |

## Résultats numériques observés

Les artefacts présents donnent notamment :

- Phase 1 après rejouage : 808 fichiers bruts, 144 513 lignes traitées et 1 322 fenêtres de 672 pas avec 11 variables ;

- Phase 2 : 925 fenêtres d’entraînement, 198 de validation et 199 de test ; 14 modèles dans le benchmark complet.
- Phase 3 : facture réelle de test agrégée de 36 806,923829 TND ; meilleur écart absolu actuel pour LightGBM : 5,391206 TND, mais sur une couverture très clairsemée.
- Phase 4 : classement actuel — LightGBM, GRU, CNN-LSTM, XGBoost, LSTM, BiLSTM, puis les autres modèles.
- Phase 4 : le fichier de configuration confirme que les critères de ressources sont exclus du classement.

Les résultats de Phase 1 et de Phase 2 ci-dessus correspondent aux exécutions du 24 novembre 2026 après correction du parsing. Les phases 3 et 4 contiennent encore les anciens résultats et doivent être recalculées avec les nouvelles prédictions de Phase 2.

## Vérifications techniques exécutées

- Compilation des modules Python : **OK** (`compileall`).
- Imports des modules principaux : **OK**.
- `unittest discover -v` : **10 tests exécutés, 10 réussis** pour la suite Phase 1.
- Test de tarification ciblé `tests.test_tariff` : **3 tests réussis**.
- Phase 2 : les 6 cellules de code du notebook complet ont été exécutées avec succès ; `X = (1322, 672, 11)`, `Y = (1322, 4)`, 14 modèles présents dans la configuration et 112 lignes de métriques exportées.
- Le défaut corrigé concernait `2023-11-02`, auparavant interprété comme `2023-02-11` lorsque `dayfirst=True` était appliqué à toute la série. Le parseur distingue maintenant les dates ISO des dates européennes dans `pipeline.py` et `src/preprocessing.py`.
- La vérification ciblée de `combine_date_and_time()` confirme également les résultats `2023-04-03 00:00:00` et `2023-11-02 00:15:00`.
- Environnement courant : `statsmodels`, `tensorflow`, `xgboost` et `lightgbm` sont maintenant installés ; les dépendances du benchmark complet sont également déclarées dans `requirements.txt`.

## Actions prioritaires pour rendre le projet complet

1. Ajouter un document Phase 0 : contexte SUP’COM, problématique, objectifs, état de l’art et bibliographie.
2. Documenter officiellement la source et le format du calendrier SUP’COM déjà utilisé dans `data/raw/`.
3. Relancer la Phase 3 avec les prédictions complètes et actuelles de Phase 2.
4. Relancer la Phase 4 avec ces mêmes prédictions et intégrer les temps d’entraînement et nombres de paramètres au classement multi-critères.
5. Rendre le benchmark complet reproductible depuis le projet local, ou documenter clairement le pipeline Kaggle et ses dépendances obligatoires.
6. Produire des prédictions à chaque pas de 15 minutes avant de présenter une facture mensuelle comme complète.
7. Ajouter des tests d’intégration pour `run_phase3`, `run_phase4` et le dashboard, ainsi qu’un parcours de démarrage propre depuis les données brutes.

