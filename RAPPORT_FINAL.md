# Synthèse finale — Projet SINERT / SUP'COM

Le rapport détaillé prêt à relire est [`FINAL_REPORT/report.pdf`](FINAL_REPORT/report.pdf). Les sources modifiables du rapport sont dans [`FINAL_REPORT/`](FINAL_REPORT/).

## Résultats de référence

### Phase 1 — Données et comportement

Le fichier de caractéristiques analysé contient 144 513 timestamps au pas de 15 minutes, du 5 juillet 2022 au 31 août 2026. La grille compte 1 456 journées complètes et 63 journées incomplètes, soit 1 311 horodatages absents. Ces journées sont partielles, pas entièrement vides. Les valeurs rapportées décrivent le compteur virtuel agrégé.

### Phase 2 — Prévision

L'export Kaggle utilisé en aval compare 11 modèles sur AEa, AEr, Pmax et Smax. Il utilise un historique de 672 pas et prédit le pas suivant. Chaque modèle a 16 585 timestamps de test, du 8 septembre 2025 au 28 février 2026.

### Phase 3 — Facturation

Le calcul applique un tarif uniforme de 0,291 TND/kWh et une puissance souscrite configurée à 600 kVA. La couverture des prédictions est de 99,30 % et celle des données réelles de 99,28 %. Les quelques timestamps absents sont interpolés pour produire une estimation. Le montant recalculé à partir des mesures réelles sur toute la période de test est de 109 580,17 TND ; ce n'est pas une facture officielle mensuelle.

L'écart financier le plus faible est celui de Random Forest : 61,13 TND (0,056 %). Le test ne contient pas septembre 2026, mois de la facture STEG utilisée séparément pour vérifier le calcul tarifaire.

### Phase 4 — Classement multicritère

Le classement donne XGBoost en première position (score 0,956), Random Forest en deuxième (0,944), puis SVR (0,937). Sept critères de poids égal sont utilisés : MAPE, PDE, erreur relative de facture, RMSE, MAE, R² et temps d'entraînement. Le nombre de paramètres est exclu du score commun, car il n'est pas disponible ou comparable pour tous les modèles.

### Phase 5 — Tableau de bord

Le dashboard Streamlit comprend une analyse historique, une comparaison des modèles, une vue financière et des alertes de puissance/facteur de puissance. Il analyse des exports locaux et n'est pas connecté en temps réel au SCADA.

## Limites à présenter clairement

- Les données brutes ne sont pas incluses dans le dépôt ; elles doivent être fournies pour reproduire entièrement l'ingestion.
- Les fichiers préparés disponibles correspondent à plusieurs exports et périodes ; le rapport distingue la couverture de `sinert_features.csv` des résultats du benchmark Kaggle.
- La facturation est une estimation sur une grille incomplète avec quelques timestamps interpolés, et non une comparaison avec les factures officielles de chaque mois.
- Le benchmark courant contient 11 modèles. Les anciens notebooks du benchmark natif à 14 modèles correspondent à une autre exécution et ne doivent pas être mélangés.
- Le nom de l'auteur et celui de l'encadrant restent à renseigner dans le PDF.
