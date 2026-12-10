# Rapport final SINERT

Ce dossier contient les sources LaTeX modifiables du rapport final. Il ne modifie aucun fichier original du projet.

## Compilation

Depuis ce dossier :

```powershell
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Le document utilise les figures déjà produites dans `../results/` et `../phase2_benchmark_results/figures/`, afin de ne pas dupliquer ni altérer les artefacts originaux.

Dans l'environnement de production utilisé pour ce livrable, `pdflatex` et `tectonic` ne sont pas installés. Le fichier `report.pdf` a donc été généré par `build_pdf.py` avec PyMuPDF, à partir des mêmes chapitres et figures. Si un moteur LaTeX est disponible, la compilation ci-dessus permet de produire la version typographiée directement depuis `main.tex`.

## Inventaire vérifié

- **Phase 1** : 684 fichiers, 129 420 lignes brutes, 125 667 lignes après déduplication, grille de 128 737 intervalles de 15 minutes, 3 070 intervalles absents.
- **Phase 2** : 14 modèles terminés, fenêtre de 672 pas, horizon de 96 pas, 912/195/196 fenêtres train/validation/test, 18 816 points de test par modèle dans l'export courant.
- **Phase 3** : tarif uniforme configuré à 0,291 TND/kWh, puissance souscrite renseignée à 600 kVA, couverture commune de 70,681 %, 18 816 points de facturation par modèle.
- **Phase 4** : classement multicritère avec MAPE, PDE, écart de facture, RMSE, MAE, R² et temps d'entraînement ; `parameter_count` reste informatif lorsque disponible.

## Limites explicitement conservées

L'export courant de Phase 2 porte encore `stride_steps=96`, malgré la préparation du code pour le mode continu `stride=1`. La facturation est donc une estimation sur timestamps partagés et non une facture calendaire complète. Les puissances contractuelles Pph, Ppe, Pj, Ps et un taux monétaire de pénalité PF ne sont pas inventés.
