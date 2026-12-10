# Rapport final — Projet 2

> **Addendum de synchronisation — 10 décembre 2026**
>
> Cette section fait foi pour l’état réellement généré par les fichiers de configuration présents dans le workspace. Les tableaux et valeurs historiques plus bas doivent être interprétés avec cette mise à jour.

## État réellement généré

### Phase 2 — benchmark natif

- Le code de génération a été corrigé pour utiliser `stride=1`, soit un point de prédiction toutes les 15 minutes. Les artefacts CSV existants restent ceux de l’exécution précédente jusqu’à la relance du benchmark distant.
- Les **14 modèles** demandés sont marqués comme terminés.
- La configuration utilise une fenêtre de **672 pas**, un horizon de **96 pas**, un pas de **15 minutes** et aucune interpolation.
- Le split contient 912 fenêtres d’entraînement, 195 de validation et 196 de test.
- Chaque modèle fournit 18 816 points de test.
- Source : [benchmark_configuration_15min.json](./phase2_benchmark_results/benchmark_configuration_15min.json).

### Phase 3 — facturation

- Le tarif utilisé pour la facture de référence est uniforme : **0,291 TND/kWh**.
- La puissance souscrite configurée est de **600 kVA**.
- La grille réelle contient 26 621 points, tandis que chaque modèle ne couvre que 18 816 points.
- La couverture effective est donc de **70,68 %** ; la facture ne doit pas être présentée comme une facture mensuelle complète.
- La période prédite va du **15 novembre 2025 au 23 août 2026** et le mois de facture attendu **septembre 2026 n’est pas présent** dans les prédictions.
- La réconciliation avec la facture de référence reste de **-0,000127 TND**, mais elle valide uniquement les paramètres tarifaires, pas la complétude temporelle des prédictions.
- Source : [phase3_facturation_configuration.json](./results/resultats_phase3/phase3_facturation_configuration.json).

### Phase 4 — classement multicritère

- Les critères actuellement utilisés sont : MAPE, PDE, écart de facture, RMSE, MAE, R² et temps d’entraînement.
- Le critère `parameter_count` est exclu du score commun car cinq valeurs sont manquantes.
- Le classement repose donc sur une couverture de facturation de **70,68 %**, et non sur une couverture calendaire complète.
- Source : [phase4_configuration.json](./results/resultats_phase4/phase4_configuration.json) et [phase4_classement.csv](./results/resultats_phase4/phase4_classement.csv).

### Dépendances reproductibles

Les dépendances locales sont maintenant épinglées dans [requirements.txt](./requirements.txt) et détaillées dans [requirements.lock.txt](./requirements.lock.txt). Le benchmark distant utilise [requirements-phase2-remote.txt](./requirements-phase2-remote.txt), avec des versions fixes pour les bibliothèques installées par le projet ; TensorFlow et NumPy restent fournis par l’environnement Colab/Kaggle.

### Conclusion corrigée

Le projet est techniquement exploitable de bout en bout pour l’analyse, le benchmark et l’estimation tarifaire sur les timestamps disponibles. La facturation Phase 3 et le classement Phase 4 restent toutefois **partiels temporellement**. Une facture mensuelle complète nécessitera des prédictions couvrant chaque intervalle de 15 minutes du mois cible, sans trous non documentés.

## Conclusion générale — historique, voir l’addendum de synchronisation

Le projet est maintenant exploitable de bout en bout : exploration, prétraitement, visualisation, structuration des fenêtres, benchmark multi-modèles, facturation STEG MT, évaluation multi-critères, tableau de bord et validations ciblées sont présents.

Le nouveau pipeline natif produit directement 96 valeurs par journée, une pour chaque intervalle de 15 minutes. L’ancienne série interpolée est conservée uniquement pour comparaison historique.

Une réserve reste documentée pour le classement : les modèles classiques n’exportent pas un nombre de paramètres comparable à `count_params()` des réseaux de neurones. Leur valeur est donc remplacée par la médiane des valeurs disponibles et signalée dans le fichier de ressources.

## Vérification par rapport à l’énoncé

| Phase | État | Éléments vérifiés |
|---|---|---|
| Phase 1 — ingestion et analyse | Complète | 808 fichiers, 152 872 lignes chargées, suppression des doublons de frontière, grille temporelle, variables retardées, indicateurs de consommation et visualisations. |
| Phase 2 — benchmark historique | Complète | 14 modèles, 4 sorties (`AEa`, `AEr`, `Pmax`, `Smax`), séparation temporelle train/validation/test et export des métriques, prédictions et ressources. |
| Phase 2 — benchmark natif 15 minutes | Pipeline complet, exécution Kaggle à faire | Les 14 architectures sont programmées avec une sortie directe de 96 pas ; la validation locale exécutée porte sur 3 modèles pour éviter un entraînement CPU très long. |
| Phase 3 — tarification | Complète | Tarif STEG MT, puissance souscrite, PF, grille réelle 15 minutes et prédictions natives à 15 minutes. |
| Phase 4 — décision multi-critères | Complète | MAPE, PDE, écart de facture, RMSE, MAE, R², nombre de paramètres et temps d’entraînement intégrés au classement. |
| Dashboard | Complète | Vues historiques, benchmark, financier et alertes de dépassement de puissance ou de dégradation du facteur de puissance. |
| Reproductibilité | Renforcée | Notebook benchmark complet, notebook de validation et tests ciblés ajoutés. |
| Livrable final | Complète | Ce rapport rassemble les choix, résultats, limites et recommandations. |

## Nouveau benchmark natif à 15 minutes — résultats historiques

Le notebook [06_benchmark_15min.ipynb](<C:/Évaluation approfondie2/notebooks/06_benchmark_15min.ipynb>) utilise 672 pas d’historique, soit 7 jours, et prédit directement les 96 pas suivants, soit 24 heures. Il compare deux références déterministes et un GRU multi-horizon.

Le pipeline complet des 14 modèles natifs est maintenant disponible dans [06_benchmark_native_14_models.ipynb](<C:/Évaluation approfondie2/notebooks/06_benchmark_native_14_models.ipynb>) et [benchmark_native_all_models.py](<C:/Évaluation approfondie2/src/benchmark_native_all_models.py>). Son exécution complète est prévue sur Kaggle avec GPU ; le benchmark de trois modèles ci-dessous constitue la validation locale rapide déjà exécutée.

| Modèle | Points test | MAPE (%) | RMSE | MAE | R² |
|---|---:|---:|---:|---:|---:|
| GRU native 15 min | 21 600 | 27,24 | 15,10 | 7,51 | 0,647 |
| Naive quotidienne | 21 600 | 33,40 | 18,77 | 8,54 | 0,455 |
| Naive hebdomadaire | 21 600 | 74,82 | 26,25 | 13,53 | -0,066 |

Le GRU natif possède 130 112 paramètres et un temps d’entraînement mesuré d’environ 189 secondes sur l’environnement utilisé.

Sur le classement multi-critères natif, la référence quotidienne arrive première grâce à son erreur de puissance maximale nulle et à son coût de calcul nul. Le GRU arrive deuxième : il est meilleur en MAPE et en R², mais il est pénalisé par son erreur sur les pointes et ses ressources de calcul. Ce résultat montre pourquoi il faut conserver plusieurs critères au lieu de choisir uniquement le MAPE.

## Résultats Phase 2 — résultats historiques

Le benchmark complet entraîne et compare les modèles suivants : BiLSTM, CNN1D, CNN_LSTM, GRU, LSTM, LightGBM, Naive_t672, Naive_t96, Random Forest, ResNet1D_TCN, SARIMAX, SVR, Transformer et XGBoost.

Le meilleur score multi-critères après intégration des ressources est obtenu par **GRU**, devant LSTM et LightGBM. Les scores sont calculés sur le split temporel de test et normalisés avec une orientation adaptée à chaque indicateur : plus bas est meilleur pour les erreurs et les ressources, plus haut est meilleur pour R².

| Rang | Modèle | MAPE (%) | PDE (%) | Écart facture (%) | RMSE | MAE | R² |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | GRU | 17,78 | 1,62 | 0,59 | 4,04 | 2,63 | 0,912 |
| 2 | LSTM | 19,99 | 2,75 | 1,40 | 5,30 | 3,41 | 0,898 |
| 3 | LightGBM | 17,12 | 2,74 | 1,09 | 3,18 | 2,01 | 0,931 |
| 4 | CNN_LSTM | 19,53 | 0,90 | 1,47 | 5,21 | 3,38 | 0,907 |
| 5 | Random Forest | 19,32 | 20,24 | 0,85 | 6,82 | 4,19 | 0,852 |
| 6 | XGBoost | 18,03 | 7,09 | 0,02 | 3,47 | 2,15 | 0,927 |

Le classement complet est disponible dans [phase4_classement.csv](<C:/Évaluation approfondie2/results/resultats_phase4/phase4_classement.csv>), et sa configuration dans [phase4_configuration.json](<C:/Évaluation approfondie2/results/resultats_phase4/phase4_configuration.json>).

## Résultats Phase 3 — résultats historiques, remplacés par l’addendum

La facture native est calculée sur une grille réelle de **21 637 points**, avec une fréquence de **15 minutes**, et les trois modèles fournissent chacun **21 600 prédictions natives**. La facture réelle de cette nouvelle période vaut environ **153 857,91 TND**. Le meilleur écart financier est obtenu par la référence quotidienne, avec environ **568,75 TND**, soit **0,370 %** d’écart relatif. Le GRU natif obtient un écart de **4,711 %**. La couverture réelle des timestamps prédits est de **99,829 %** ; les trous sont signalés et ne sont pas complétés artificiellement.

La réconciliation indépendante avec la facture STEG de septembre 2026 donne une erreur de **-0,000127 TND**, ce qui confirme la cohérence de la configuration uniforme utilisée pour cette facture : prix énergie 0,291 TND/kWh, puissance souscrite 600 kW, puissance maximale facturée 358 kW et facteur de puissance 0,94.

Le résultat détaillé et la confirmation de l’absence d’interpolation sont documentés dans [phase3_facturation_configuration.json](<C:/Évaluation approfondie2/results/resultats_phase3/phase3_facturation_configuration.json>), [phase3_facturation_resume.csv](<C:/Évaluation approfondie2/results/resultats_phase3/phase3_facturation_resume.csv>) et [tariff_steg_mt_2026.json](<C:/Évaluation approfondie2/config/tariff_steg_mt_2026.json>).

## Recommandations pour réduire la consommation de SUP’COM

1. **Déplacer les charges flexibles** — programmer les équipements non critiques hors des périodes de pointe, en particulier les démarrages simultanés et les usages pouvant être décalés.
2. **Écrêter les pointes** — utiliser le suivi de `Pmax` et les alertes du dashboard pour éviter les démarrages groupés. La puissance souscrite configurée est de 600 kW contre une puissance maximale observée de 358 kW ; la priorité immédiate est donc la réduction des pointes opérationnelles et la vérification régulière de l’abonnement.
3. **Améliorer le facteur de puissance** — surveiller le PF et rechercher les charges inductives lorsque le PF se rapproche de 0,90, afin d’éviter les pénalités prévues par le contrat MT.
4. **Mettre en place un suivi mensuel** — comparer consommation active, réactive, puissance maximale et facture prévue/réelle ; déclencher une analyse dès qu’un écart financier ou une puissance anormale apparaît.
5. **Choisir le modèle selon l’usage** — retenir le GRU natif pour la prévision multi-horizon et la référence quotidienne pour une estimation de facture simple et robuste sur cette exécution.

## Réflexion sur les descripteurs

Les 11 variables actuelles combinent mesures énergétiques, puissances, calendrier et retards temporels. Pour améliorer la prévision, les descripteurs les plus utiles à tester sont les retards 15 minutes, 1 heure, 24 heures et 7 jours, les moyennes mobiles, les indicateurs de période tarifaire, les jours fériés, l’occupation des locaux et la température extérieure.

À l’inverse, un descripteur doit être retiré s’il est fortement redondant, disponible uniquement après l’instant prédit ou s’il augmente le temps d’entraînement sans amélioration stable sur le test temporel. Toute nouvelle transformation doit être ajustée sur l’entraînement uniquement afin d’éviter une fuite d’information.

## Fichiers principaux livrés

- [06_benchmark_complet.ipynb](<C:/Évaluation approfondie2/notebooks/06_benchmark_complet.ipynb>) — benchmark reproductible des 14 modèles.
- [06_benchmark_15min.ipynb](<C:/Évaluation approfondie2/notebooks/06_benchmark_15min.ipynb>) — benchmark natif à 15 minutes sans interpolation.
- [06_benchmark_native_14_models.ipynb](<C:/Évaluation approfondie2/notebooks/06_benchmark_native_14_models.ipynb>) — benchmark natif complet des 14 modèles, prêt pour Kaggle.
- [KAGGLE_GUIDE.md](<C:/Évaluation approfondie2/KAGGLE_GUIDE.md>) — procédure d’exécution et de retour des résultats Kaggle.
- [benchmark_predictions_all_models_15min.csv](<C:/Évaluation approfondie2/results/resultats_phase2/benchmark_predictions_all_models_15min.csv>) — 21 600 prédictions natives par modèle.
- [benchmark_configuration_15min.json](<C:/Évaluation approfondie2/results/resultats_phase2/benchmark_configuration_15min.json>) — résolution, horizon, variables et absence d’interpolation.
- [07_facturation.ipynb](<C:/Évaluation approfondie2/notebooks/07_facturation.ipynb>) — calcul et réconciliation de la facturation.
- [07_facturation_native.ipynb](<C:/Évaluation approfondie2/notebooks/07_facturation_native.ipynb>) — facturation directe sur les prédictions natives.
- [08_evaluation_multicriteres.ipynb](<C:/Évaluation approfondie2/notebooks/08_evaluation_multicriteres.ipynb>) — classement final avec ressources.
- [09_validation_corrections.ipynb](<C:/Évaluation approfondie2/notebooks/09_validation_corrections.ipynb>) — validation automatisée des corrections.
- [phase3_billing.py](<C:/Évaluation approfondie2/src/phase3_billing.py>) — grille complète 15 minutes et interpolation explicitement tracée.
- [phase3_billing_native.py](<C:/Évaluation approfondie2/src/phase3_billing_native.py>) — facturation native sans interpolation.
- [phase4_evaluation.py](<C:/Évaluation approfondie2/src/phase4_evaluation.py>) — classement multi-critères incluant les ressources.
- [test_phase_corrections.py](<C:/Évaluation approfondie2/tests/test_phase_corrections.py>) — tests ciblés ajoutés.
- [projet2.pdf](<C:/Évaluation approfondie2/projet2.pdf>) — énoncé de référence.
- [contrat_mt (1).pdf](<C:/Évaluation approfondie2/doc/contrat_mt (1).pdf>) et [Facture Steg 09-2026 (1).pdf](<C:/Évaluation approfondie2/doc/Facture Steg 09-2026 (1).pdf>) — sources tarifaires utilisées.
