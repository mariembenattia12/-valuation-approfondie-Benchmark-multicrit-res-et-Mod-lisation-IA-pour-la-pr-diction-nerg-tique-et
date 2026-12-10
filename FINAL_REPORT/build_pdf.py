from __future__ import annotations

import base64
import html
import re
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
CHAPTERS = [
    ("introduction.tex", "Introduction générale"),
    ("phase1.tex", "Phase 1 -- Prétraitement et analyse des données"),
    ("phase2.tex", "Phase 2 -- Prévision énergétique et benchmarking"),
    ("phase3.tex", "Phase 3 -- Tarification et simulation de facturation"),
    ("discussion.tex", "Discussion générale"),
    ("conclusion.tex", "Conclusion générale"),
]


def image_data(path: Path) -> str:
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def clean_text(value: str) -> str:
    value = value.replace("\\%", "%").replace("\\_", "_")
    value = value.replace("\\&", "&").replace("\\#", "#")
    value = re.sub(r"\\textbf\{([^{}]*)\}", r"<b>\1</b>", value)
    value = re.sub(r"\\textit\{([^{}]*)\}", r"<i>\1</i>", value)
    value = re.sub(r"\\code\{([^{}]*)\}", r"<code>\1</code>", value)
    value = re.sub(r"\\textsuperscript\{([^{}]*)\}", r"<sup>\1</sup>", value)
    value = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^]]*\])?\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\\[a-zA-Z]+", "", value)
    value = value.replace("{", "").replace("}", "")
    return value.strip()


def chapter_html(path: Path) -> str:
    source = path.read_text(encoding="utf-8")
    output: list[str] = []
    paragraph: list[str] = []
    in_table = False
    in_list = False

    def flush() -> None:
        if paragraph:
            text = " ".join(part.strip() for part in paragraph).strip()
            if text:
                output.append(f"<p>{clean_text(text)}</p>")
            paragraph.clear()

    for raw in source.splitlines():
        line = raw.strip()
        if not line or line.startswith("\\label"):
            flush()
            continue
        if line.startswith("\\chapter{"):
            flush()
            output.append(f"<h1>{clean_text(line[9:-1])}</h1>")
            continue
        if line.startswith("\\section{"):
            flush()
            output.append(f"<h2>{clean_text(line[9:-1])}</h2>")
            continue
        if line.startswith("\\subsection{"):
            flush()
            output.append(f"<h3>{clean_text(line[12:-1])}</h3>")
            continue
        if "\\includegraphics" in line:
            flush()
            match = re.search(r"\\includegraphics[^}]*\{([^}]+)\}", line)
            if match:
                relative = match.group(1)
                image = (PROJECT / "results" / relative).resolve()
                if not image.is_file():
                    image = (PROJECT / "phase2_benchmark_results" / "figures" / relative).resolve()
                data = image_data(image)
                if data:
                    output.append(f'<figure><img src="{data}"><figcaption>{html.escape(image.stem.replace("_", " "))}</figcaption></figure>')
            continue
        if line.startswith("\\begin{tabular") or line.startswith("\\begin{longtable"):
            flush()
            in_table = True
            output.append('<pre class="table">')
            continue
        if line.startswith("\\end{tabular") or line.startswith("\\end{longtable"):
            if in_table:
                output.append("</pre>")
            in_table = False
            continue
        if in_table:
            if line not in {"\\toprule", "\\midrule", "\\bottomrule", "\\endfirsthead", "\\endhead"}:
                output.append(html.escape(clean_text(line.replace("\\\\", ""))))
            continue
        if line == "\\begin{itemize}" or line == "\\begin{enumerate}":
            flush()
            in_list = True
            output.append("<ul>")
            continue
        if line.startswith("\\end{itemize") or line.startswith("\\end{enumerate"):
            if in_list:
                output.append("</ul>")
            in_list = False
            continue
        if line.startswith("\\item"):
            flush()
            output.append(f"<li>{clean_text(line[5:])}</li>")
            continue
        if line.startswith("\\begin{") or line.startswith("\\end{") or line.startswith("\\caption"):
            continue
        if line.startswith("\\[") or line.startswith("\\]") or line.startswith("\\centering"):
            continue
        paragraph.append(line)
    flush()
    return "\n".join(output)


def results_summary_html() -> str:
    return """
<h1>Résultats synthétiques par phase</h1>
<h2>Phase 1 -- Prétraitement et analyse</h2>
<table><tr><th>Indicateur</th><th>Résultat</th></tr>
<tr><td>Fichiers analysés</td><td>684</td></tr>
<tr><td>Lignes brutes</td><td>129 420</td></tr>
<tr><td>Lignes après déduplication</td><td>125 667</td></tr>
<tr><td>Grille temporelle</td><td>128 737 intervalles de 15 minutes</td></tr>
<tr><td>Intervalles absents</td><td>3 070</td></tr>
<tr><td>Valeurs imputées</td><td>13 264</td></tr>
<tr><td>Valeurs physiques encore non résolues</td><td>2 889 pour AEa/AEr et 2 881 pour Pmax/Smax</td></tr>
<tr><td>Puissance active moyenne</td><td>61,723 kW</td></tr></table>
<p>La phase 1 produit une base temporelle exploitable, mais les longues périodes manquantes restent documentées et ne sont pas masquées.</p>

<h2>Phase 2 -- Prévision et benchmarking</h2>
<table><tr><th>Indicateur</th><th>Résultat</th></tr>
<tr><td>Modèles terminés</td><td>14</td></tr>
<tr><td>Fenêtre / horizon</td><td>672 / 96 pas de 15 minutes</td></tr>
<tr><td>Découpage</td><td>912 entraînement, 195 validation, 196 test</td></tr>
<tr><td>Points de test</td><td>18 816 par modèle</td></tr>
<tr><td>Meilleur classement Phase 4</td><td>Naive_t96, XGBoost, SVR</td></tr>
<tr><td>Meilleur MAPE AEa</td><td>SVR : 16,723 %</td></tr>
<tr><td>Meilleur MAPE AEr</td><td>Naive_t96 : 52,830 %</td></tr>
<tr><td>Meilleur MAPE Pmax</td><td>XGBoost : 16,554 %</td></tr>
<tr><td>Meilleur MAPE Smax</td><td>XGBoost : 16,258 %</td></tr></table>
<p>Les résultats montrent qu'aucun modèle ne domine simultanément toutes les cibles. Le fichier de ranking natif et le classement Phase 4 ne donnent pas le même ordre ; cette contradiction est explicitement conservée dans le rapport.</p>

<h2>Phase 3 -- Tarification et facturation</h2>
<table><tr><th>Indicateur</th><th>Résultat</th></tr>
<tr><td>Tarif énergie</td><td>0,291 TND/kWh</td></tr>
<tr><td>Puissance souscrite configurée</td><td>600 kVA</td></tr>
<tr><td>Facture réelle sur timestamps partagés</td><td>135 720,68 TND</td></tr>
<tr><td>Couverture temporelle</td><td>70,681 %</td></tr>
<tr><td>Meilleur écart financier</td><td>LightGBM : 76,78 TND, soit 0,057 %</td></tr>
<tr><td>Écart le plus élevé</td><td>SARIMAX : 13 868,60 TND, soit 10,218 %</td></tr>
<tr><td>Statut</td><td>Estimation sur timestamps disponibles, pas facture mensuelle complète</td></tr></table>
<p>Les paramètres contractuels Pph, Ppe, Pj, Ps et un taux monétaire de pénalité du facteur de puissance ne sont pas inventés car ils ne sont pas fournis dans les artefacts disponibles.</p>
"""


def build_html() -> str:
    sections = []
    for filename, _title in CHAPTERS:
        sections.append(chapter_html(ROOT / "chapters" / filename))
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 2cm 2.2cm; }}
body {{ font-family: sans-serif; font-size: 10.5pt; color: #17202a; line-height: 1.35; }}
h1 {{ color: #0b3d62; font-size: 19pt; border-bottom: 1px solid #0b3d62; padding-bottom: 5px; page-break-before: always; }}
h2 {{ color: #145a86; font-size: 14pt; margin-top: 16px; }}
h3 {{ color: #2674a6; font-size: 12pt; }}
p {{ text-align: justify; }}
li {{ margin: 4px 0; }}
code {{ background: #eef3f7; padding: 1px 3px; }}
.cover {{ text-align: center; page-break-after: always; padding-top: 140px; }}
.cover h1 {{ page-break-before: auto; border: 0; font-size: 25pt; }}
.cover h2 {{ font-size: 17pt; }}
.table {{ font-size: 7.2pt; white-space: pre-wrap; background: #f6f8fa; padding: 5px; }}
table {{ width: 100%; border-collapse: collapse; margin: 8px 0 14px; font-size: 9pt; }}
th, td {{ border: 1px solid #b8c4ce; padding: 5px; text-align: left; }}
th {{ background: #dceaf3; color: #0b3d62; }}
figure {{ text-align: center; margin: 12px 0; page-break-inside: avoid; }}
figure img {{ max-width: 95%; max-height: 240px; }}
figcaption {{ font-size: 8pt; color: #555; }}
</style></head><body>
<section class="cover"><h1>Analyse, prévision et simulation de la facturation électrique</h1>
<h2>Projet SINERT -- SUP'COM</h2><p>Rapport académique et scientifique</p>
<p>Auteur : [nom et prénom]</p><p>Encadrant : [nom de l'encadrant]</p><p>10 décembre 2026</p></section>
{results_summary_html()}
{''.join(sections)}
</body></html>"""


def main() -> None:
    story = fitz.Story(html=build_html())
    writer = fitz.DocumentWriter(str(ROOT / "report.pdf"))
    mediabox = fitz.paper_rect("a4")
    while True:
        device = writer.begin_page(mediabox)
        more, _ = story.place(mediabox)
        story.draw(device)
        writer.end_page()
        if not more:
            break
    writer.close()
    print(f"Created {ROOT / 'report.pdf'}")


if __name__ == "__main__":
    main()
