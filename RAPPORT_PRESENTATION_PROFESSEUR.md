# Rapport de présentation — Projet 2 (SUP'COM)

**Intitulé :** Évaluation approfondie, Benchmark multi-critères et Modélisation IA pour la prédiction énergétique et l'estimation de la facturation de SUP'COM
**Date de l'audit :** 26 novembre 2026
**Référentiel :** `projet2.pdf` (pages 5 à 8)

---

## 1. Verdict

**Le projet n'est pas totalement terminé au sens strict du cahier des charges, mais il est techniquement très avancé (environ 85–90 %).**

Les phases 1 à 5 sont toutes représentées par du code exécutable et des résultats calculés. Il reste **quatre écarts réels** :

1. **Phase 0 absente** : aucun document d'étude de l'art / analyse du besoin / bibliographie n'a été livré (seuls le README et les PDF du contrat et de la facture STEG existent).
2. **Benchmark natif 14 modèles non exécuté** : les 14 architectures sont programmées, mais seuls **3 modèles** (2 naïfs + GRU) ont réellement tourné en local. Le notebook `06_benchmark_native_14_models.ipynb` n'a exécuté que sa cellule d'initialisation ; la procédure Kaggle est documentée dans `KAGGLE_GUIDE.md` mais pas encore réalisée.
3. **Phases 3 et 4 à recalculer** après le retour Kaggle : les classements actuels ne contiennent que 3 modèles, pas les 14.
4. **Grille tarifaire uniforme** : les plages horaires (pointe / pleines / creuses) sont codées dans `src/tariff.py` mais **non appliquées** au calcul (`tariff_mode = uniforme_facture`, 0,291 TND/kWh), choix justifié par la facture STEG réelle de septembre 2026. En plus, la décomposition du dashboard est mensuelle par poste de coût, pas par plage horaire.

À cela s'ajoutent deux réserves secondaires : aucun test d'acceptation automatisé de l'interface Streamlit, et les fichiers de `results/` ne sont pas versionnés dans Git (résultats générés localement uniquement).

> Formulation à dire au professeur : *« Toutes les phases techniques sont implémentées et les résultats sont là ; il reste à finaliser la partie documentaire (Phase 0) et à exécuter le benchmark complet des 14 modèles sur Kaggle, puis à recalculer la facturation et le classement. »*

---

## 2. Synthèse des phases

| Phase | État | Livrable principal | Réserve |
|---|---|---|---|
| Phase 0 — Étude de l'art | **Non livrée** | README, contrat/facture STEG dans `doc/` | Pas de rapport bibliographique ni d'analyse formelle du besoin |
| Phase 1 — Ingestion / prétraitement / comportement | **Terminée** | 5 notebooks exécutés, `sinert_features.csv`, `sinert_windows_672.npz`, 7 figures | `quality_report.json` reste celui de l'ancien passage Kaggle (684 fichiers) ; les chiffres retenus ici viennent des notebooks rejoués le 24/11 |
| Phase 2 — Benchmark IA | **Historique terminé (14 modèles) / natif partiel (3 modèles)** | 14 modèles + métriques + `.keras` ; 3 modèles natifs 15 min | Exécution Kaggle des 14 modèles natifs à faire |
| Phase 3 — Tarification / facturation | **Terminée avec réserve** | Grille STEG MT, réconciliation à −0,000127 TND, facture native 21 600 points | Mode uniforme ; tranches horaires non appliquées au calcul |
| Phase 4 — Évaluation multi-critères | **Terminée avec réserve** | Classement à 8 critères (ressources incluses) | Classement actuel limité à 3 modèles natifs |
| Phase 5 — Tableau de bord SCADA | **Terminée (code + démarrage vérifié)** | `app/dashboard.py` : 4 modules, démarrage Streamlit OK | Pas de test UI automatisé ; décomposition financière par mois, pas par tranche horaire |

---

## 3. Phase 1 — Ingestion, prétraitement et paramètres de comportement

### 3.1 Données brutes et nettoyage

- **808 fichiers** SINERT détectés dans `data/raw/SINERT_DATA_CONCENTRATOR/` (CSV `;` et Excel), compteur **EM_VIRTUAL**.
- **152 872 lignes** chargées, **0 horodatage invalide**, **3 878 doublons** supprimés → **148 994 horodatages uniques**.
- Période couverte : **01/06/2022 → 01/09/2026** (1 553 jours), pas dominant **15 minutes**.
- Valeurs manquantes initiales : ≈ **2,37 %** par variable. Trous ≤ 1 h interpolés linéairement ; trous longs exclus de la grille de modélisation.
- Grille régulière : **149 089 points** ; **28 variables retardées** créées (lags 1, 4, 96, 672) ; **144 513 lignes utilisables**, 4 576 lignes écartées (trous longs). Aucune valeur manquante ni doublon dans le fichier traité.
- **63 jours incomplets** signalés dans les visualisations.

### 3.2 Paramètres de consommation et de comportement

| Indicateur | Valeur |
|---|---|
| **Pmax (pointe)** | 332,17 kW — 06/06/2026 à 10:30 |
| **Smax (pointe apparente)** | 347,72 kVA — 06/06/2026 à 10:30 |
| **Pmin (creux)** | 6,30 kW — 25/03/2023 à 07:15 |
| **Smin** | 7,36 kVA — même instant |
| Base load (P05) | 21,82 kW |
| Seuil de pointe (P95) | 130,96 kW |
| Épisodes de pointe | **1 487**, durée totale **1 806,75 h**, épisode max **57,5 h** |
| Activation / désactivation typique | ~08:00 → ~17:00 (≈ 10 h) |
| Puissance active moyenne | 61,72 kW (écart-type 36,46 kW ; CV 0,59) |

Moyennes comparées : jour ouvré **65,47 kW** vs week-end **52,29 kW** ; semaine d'études **64,35 kW** vs vacances **33,47 kW** ; été **87,54 kW**, automne 73,80, printemps 41,53, hiver 39,89 kW.

Consommation annuelle (différences de compteurs) : **326 685 kWh (2022)**, **429 690 (2023)**, **512 487 (2024)**, **581 408 (2025)**, **377 628 (2026, partiel)**.

### 3.3 Structuration

Fenêtres glissantes conformes à l'énoncé : **X = (1 322, 672, 11)** et **y = (1 322,)** — 672 pas = 7 jours × 96 pas/jour, aucune valeur NaN. Les 11 variables = 4 grandeurs physiques (énergie active kWh, énergie réactive kVArh, Pmax kW, Smax kVA) + 7 variables calendaires/cycliques (heure, jour de la semaine, week-end, sin/cos heure, sin/cos jour).

---

## 4. Phase 2 — Panoplie d'algorithmes et moteur de benchmark

**6 familles / 14 modèles** entraînés avec une tête de régression multi-sorties (AEa, AEr, Pmax, Smax) :

- Références : Naive_t96, Naive_t672
- Statistique : SARIMAX (exogènes calendaires ; **aucune donnée météo disponible**)
- ML : Random Forest, XGBoost, LightGBM, SVR
- Deep learning : LSTM, BiLSTM, GRU, CNN-1D, ResNet-1D/TCN, Transformer, CNN-LSTM

Séparation temporelle stricte : **925 train / 198 validation / 199 test**.

### 4.1 Résultats du benchmark historique (split test, moyenne des 4 sorties)

| Modèle | RMSE | MAE | R² |
|---|---:|---:|---:|
| **LightGBM** | **3,179** | **2,012** | **0,931** |
| XGBoost | 3,475 | 2,149 | 0,927 |
| **GRU** | 4,036 | 2,631 | 0,912 |
| BiLSTM | 4,817 | 3,136 | 0,907 |
| CNN_LSTM | 5,208 | 3,381 | 0,907 |
| LSTM | 5,299 | 3,410 | 0,898 |
| Random Forest | 6,815 | 4,193 | 0,852 |
| SVR | 7,015 | 4,539 | 0,847 |
| Naive_t96 | 11,380 | 7,642 | 0,616 |
| ResNet1D_TCN | 14,577 | 9,815 | 0,398 |
| CNN1D | 14,661 | 9,786 | 0,378 |
| Transformer | 15,288 | 10,163 | 0,318 |
| Naive_t672 | 29,725 | 12,830 | −10,525 |
| SARIMAX | 38,956 | 28,418 | −3,905 |

Ressources mesurées : Random Forest 1,7 s ; SVR 14,2 s ; LightGBM 259,8 s ; XGBoost 507,1 s ; LSTM 102 s (23 876 param.) ; GRU 235 s (19 204) ; BiLSTM 1 168 s (15 684) ; CNN1D 16 s (29 956) ; ResNet1D_TCN 190 s (106 052) ; Transformer 167 s (38 660) ; CNN_LSTM 55 s (41 028).

*Remarque méthodologique : le MAPE agrégé est instable sur l'énergie réactive (valeurs proches de zéro), c'est pourquoi RMSE / MAE / R² sont privilégiés dans ce tableau.*

### 4.2 Pipeline natif 15 minutes (exécuté localement)

672 pas d'historique → **96 prédictions directes** (24 h), sans interpolation. Split 1 047 / 225 / 225, **21 600 prédictions par modèle**, période 13/01/2026 → 31/08/2026.

| Modèle | MAPE (%) | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| **GRU natif** | **27,24** | **15,10** | **7,51** | **0,647** |
| Naive quotidienne | 33,40 | 18,77 | 8,54 | 0,455 |
| Naive hebdomadaire | 74,82 | 26,25 | 13,53 | −0,066 |

GRU natif : **130 112 paramètres**, **189 s** d'entraînement. Les 14 modèles natifs sont programmés dans `src/benchmark_native_all_models.py` et prêts pour Kaggle (GPU), mais **non exécutés**.

---

## 5. Phase 3 — Modélisation tarifaire et estimation de facturation

- Grille STEG Moyenne Tension reconstituée depuis `doc/contrat_mt (1).pdf` et `doc/Facture Steg 09-2026 (1).pdf` : TVA 19 %, taxe municipale 0,010 TND/kWh, redevance puissance 5 TND/kW/mois, puissance souscrite **600 kW**, seuil PF **0,9**.
- **Rapprochement avec la facture réelle de septembre 2026** : facture calculée 38 881,992873 TND vs 38 881,993 TND observée → **erreur −0,000127 TND**. La configuration tarifaire est donc validée.
- Facturation native sur **21 637 points réels** à 15 min et **21 600 prédictions par modèle** (couverture réelle **99,829 %**, trous non comblés artificiellement). Facture réelle de la période prédite : **153 857,91 TND**.

| Modèle | Facture prédite (TND) | Écart absolu (TND) | Écart relatif |
|---|---:|---:|---:|
| **Naive quotidienne** | 153 289,16 | **568,75** | **0,370 %** |
| Naive hebdomadaire | 149 172,31 | 4 685,60 | 3,045 % |
| GRU natif | 146 610,07 | 7 247,84 | 4,711 % |

**Limite à annoncer :** le calcul utilise le mode `uniforme_facture` (0,291 TND/kWh) conformément à la facture de référence. Les tranches horaires, la puissance souscrite et la règle PF < 0,9 sont implémentées dans le code mais ne sont pas activées dans cette facture ; le mois de la facture (2026-09) n'est pas non plus couvert par les prédictions (janv.–août 2026).

---

## 6. Phase 4 — Évaluation multi-critères

8 critères demandés sont intégrés au score : **MAPE, PDE (erreur sur Pmax et Smax), ΔFacture, RMSE, MAE, R², nombre de paramètres, temps d'entraînement**. Les ressources sont importées des exports Phase 2 ; aucune imputation n'a été nécessaire pour les 3 modèles actuels (`resource_criteria_excluded = []`).

Classement actuel (`results/resultats_phase4/phase4_classement.csv`) :

| Rang | Modèle | MAPE (%) | PDE (%) | ΔFacture (%) | RMSE | MAE | R² | Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Native_Naive_Daily | 37,05 | 0,00 | 0,370 | 15,34 | 8,54 | 0,483 | **0,889** |
| 2 | GRU_native_15min | 29,77 | 50,97 | 4,711 | 12,35 | 7,51 | 0,663 | 0,500 |
| 3 | Native_Naive_Weekly | 85,69 | 0,00 | 3,045 | 21,49 | 13,53 | −0,027 | 0,423 |

**Interprétation à présenter :** la référence quotidienne arrive première car elle reproduit exactement les pics (PDE = 0) et ne consomme aucun temps d'entraînement, alors que le GRU est meilleur sur MAPE, RMSE et R² mais pénalisé sur les pointes et les ressources. Cela justifie le classement multi-critères au lieu d'un choix sur le seul MAPE. Le classement définitif des 14 modèles sera obtenu après Kaggle.

---

## 7. Phase 5 — Tableau de bord SCADA interactif

Application Streamlit (`app/dashboard.py`, Streamlit 1.67) avec les **4 modules demandés** :

1. **Analyse historique** — profils journaliers, courbe temporelle, pics/creux, filtres de dates et indicateurs (énergie disponible, Pmax, puissance souscrite, PF minimal).
2. **Arène de benchmarking IA** — superposition interactive réel vs prédit pour les 4 sorties et affichage dynamique de la matrice des métriques du classement Phase 4.
3. **Module financier** — factures réelle/prédite par modèle, écarts TND/%, décomposition mensuelle empilée des postes de coût.
4. **Système d'alerte** — dépassement de la puissance souscrite (600 kW), PF < 0,9, liste des 10 événements les plus critiques et indicateur de risque sur les prédictions.

**Vérification :** compilation Python OK, démarrage réel du serveur Streamlit OK (URL locale active, aucune erreur au démarrage). Aucun test d'acceptation automatisé de l'interface n'est fourni.

---

## 8. Réponses aux questions posées dans l'énoncé

**Réduire la consommation de SUP'COM :**
1. Déplacer les charges flexibles hors des heures de pointe et éviter les démarrages simultanés.
2. Écrêter les pointes : Pmax observée 332 kW pour 600 kW souscrits — l'action immédiate est la gestion des pointes opérationnelles et la vérification régulière de l'abonnement.
3. Améliorer le facteur de puissance : surveiller le PF (moyenne ≈ 0,94, minimum observé ≈ 0,60) pour éviter les pénalités MT.
4. Mettre en place un suivi mensuel consommation active/réactive, Pmax et écart facture prévue/réelle.
5. Choisir le modèle selon l'usage : GRU natif pour la prévision multi-horizon, référence quotidienne pour une estimation de facture simple et robuste.

**Réflexion sur les descripteurs :** les 11 variables actuelles mêlent mesures énergétiques, puissances et calendrier. Descripteurs à tester en priorité : lags 15 min / 1 h / 24 h / 7 jours, moyennes mobiles, indicateur de période tarifaire, jours fériés, occupation des locaux, température extérieure (absente aujourd'hui). Retirer tout descripteur redondant, disponible seulement après l'instant prédit, ou qui allonge l'entraînement sans gain stable sur le test temporel. Toute transformation doit être ajustée sur l'entraînement uniquement (pas de fuite d'information).

---

## 9. Vérifications techniques et reproductibilité

- **17 tests unitaires réussis** : 10 tests du pipeline (`test_pipeline.py`) + 7 tests ciblés (tarification, corrections Phase 1/2/4).
- Notebooks Phase 1 exécutés jusqu'à la dernière cellule, **0 sortie d'erreur**.
- `phase2_kaggle_benchmark.ipynb` (14 modèles) entièrement exécuté ; `06_benchmark_complet.ipynb` ne l'est que partiellement (3 cellules sur 6), mais ses résultats sont ceux du notebook Kaggle.
- `06_benchmark_native_14_models.ipynb` : cellule d'initialisation exécutée uniquement ; **exécution complète à faire sur Kaggle** (`KAGGLE_GUIDE.md`), puis relancer dans l'ordre : `07_facturation_native.ipynb` → `08_evaluation_multicriteres.ipynb` → `09_validation_corrections.ipynb`.
- Correction importante déjà apportée : le parseur distingue les dates ISO des dates européennes (bug `2023-11-02` lu comme `2023-02-11`).

---

## 10. Ce qu'il reste à faire (check-list finale)

| # | Action | Priorité |
|---:|---|---|
| 1 | Rédiger le document **Phase 0** : contexte SUP'COM, problématique, objectifs, état de l'art (statistique / ML / deep learning / transformers), bibliographie | Haute |
| 2 | Exécuter le benchmark natif des **14 modèles** sur Kaggle GPU et ramener les 5 fichiers résultats | Haute |
| 3 | Relancer **Phase 3** puis **Phase 4** avec ces prédictions ; vérifier `complete_15min_model_predictions = True` | Haute |
| 4 | Décider et documenter le choix tarifaire : uniforme (validé par la facture) ou tranches horaires (exigence littérale de l'énoncé) | Moyenne |
| 5 | Ajouter un test d'intégration du dashboard et une décomposition des coûts par plage horaire | Moyenne |
| 6 | Versionner ou archiver proprement les artefacts de `results/` pour la reproductibilité | Moyenne |

**Conclusion à retenir :** le travail livré couvre l'essentiel du cahier des charges et produit des résultats chiffrés défendables ; le projet est **fonctionnel et présentable**, mais il n'est **pas totalement achevé** tant que la Phase 0, l'exécution Kaggle des 14 modèles et le recalcul des phases 3–4 ne sont pas finalisés.
