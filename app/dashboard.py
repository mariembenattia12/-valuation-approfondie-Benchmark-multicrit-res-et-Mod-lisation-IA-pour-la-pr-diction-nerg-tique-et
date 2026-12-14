"""Tableau de bord Streamlit SCADA pour le projet SUP'COM."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.tariff import power_factor_from_energy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "sinert_features.csv"
CLEAN_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "sinert_clean.parquet"
PHASE2_DIRS = (
    PROJECT_ROOT / "phase2_benchmark_results",
    PROJECT_ROOT / "results" / "resultats_phase2",
)
PHASE3_DIR = PROJECT_ROOT / "results" / "resultats_phase3"
PHASE4_DIR = PROJECT_ROOT / "results" / "resultats_phase4"
TARIFF_PATH = PROJECT_ROOT / "config" / "tariff_steg_mt_2026.json"

RAW_AEA = "EM_VIRTUAL kWh (kWh) [ABS]"
RAW_AER = "EM_VIRTUAL kvarh (kvarh) [ABS]"
RAW_PMAX = "EM_VIRTUAL kW dmd (kW) [MAX]"
RAW_SMAX = "EM_VIRTUAL kVA dmd (kVA) [MAX]"
RAW_KW_AVG = "EM_VIRTUAL kW sys (kW) [AVG]"
RAW_KVA_AVG = "EM_VIRTUAL kVA sys (kVA) [AVG]"
PREDICTION_COLUMNS = {
    "model",
    "split",
    "target_timestamp",
    *(f"{kind}_{target}" for kind in ("real", "pred") for target in ("AEa", "AEr", "Pmax", "Smax")),
}
METRIC_LABELS = {
    "AEa": "Énergie active — incrément (kWh)",
    "AEr": "Énergie réactive — incrément (kvarh)",
    "Pmax": "Demande active maximale (kW)",
    "Smax": "Demande apparente maximale (kVA)",
    "kW_avg": "Puissance active moyenne (kW)",
    "kVA_avg": "Puissance apparente moyenne (kVA)",
    "power_factor_estimated": "Facteur de puissance estimé",
}


st.set_page_config(
    page_title="SUP'COM — SCADA énergétique",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _file_signature(path: Path) -> tuple[str, int, int]:
    if not path.is_file():
        return str(path), 0, 0
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


@st.cache_data(show_spinner=False)
def load_processed(path_string: str, size: int, modified_ns: int) -> pd.DataFrame:
    del size, modified_ns
    path = Path(path_string)
    if not path.is_file():
        return pd.DataFrame()

    if path.suffix.casefold() == ".parquet":
        frame = pd.read_parquet(path)
        if "timestamp" not in frame.columns:
            frame = frame.rename_axis("timestamp").reset_index()

        physical_columns = {
            "delta_ea_kwh": "AEa",
            "delta_er_kvarh": "AEr",
            "pmax_kw": "Pmax",
            "smax_kva": "Smax",
        }
        missing = sorted(set(physical_columns).difference(frame.columns))
        if missing:
            raise ValueError(f"Colonnes physiques manquantes dans {path.name} : {missing}")

        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame = (
            frame.dropna(subset=["timestamp"])
            .sort_values("timestamp")
            .drop_duplicates("timestamp", keep="last")
            .reset_index(drop=True)
        )
        for source_column, target_column in physical_columns.items():
            frame[target_column] = pd.to_numeric(
                frame[source_column], errors="coerce"
            ).astype("float64")

        frame["kW_avg"] = np.nan
        frame["kVA_avg"] = np.nan
        if "power_factor_estimated" not in frame:
            frame["power_factor_estimated"] = power_factor_from_energy(
                frame["AEa"].fillna(0), frame["AEr"].fillna(0)
            )
        return frame

    required = ["timestamp", RAW_AEA, RAW_AER, RAW_PMAX, RAW_SMAX]
    available = set(pd.read_csv(path, nrows=0).columns)
    missing = sorted(set(required).difference(available))
    if missing:
        raise ValueError(f"Colonnes historiques manquantes dans {path.name} : {missing}")

    optional = [RAW_KW_AVG, RAW_KVA_AVG, "power_factor_estimated"]
    columns = required + [column for column in optional if column in available]
    frame = pd.read_csv(path, usecols=columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = (
        frame.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
        .reset_index(drop=True)
    )
    for column in columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    interval_is_quarter_hour = frame["timestamp"].diff().eq(pd.Timedelta(minutes=15))
    frame["AEa"] = frame[RAW_AEA].diff().where(interval_is_quarter_hour).clip(lower=0)
    frame["AEr"] = frame[RAW_AER].diff().where(interval_is_quarter_hour).clip(lower=0)
    frame["Pmax"] = frame[RAW_PMAX]
    frame["Smax"] = frame[RAW_SMAX]
    frame["kW_avg"] = frame.get(RAW_KW_AVG, np.nan)
    frame["kVA_avg"] = frame.get(RAW_KVA_AVG, np.nan)
    if "power_factor_estimated" not in frame:
        frame["power_factor_estimated"] = power_factor_from_energy(
            frame["AEa"].fillna(0), frame["AEr"].fillna(0)
        )
    return frame


def _prediction_file() -> Path | None:
    expected_models: set[str] = set()
    for result_path in (
        PHASE4_DIR / "phase4_classement.csv",
        PHASE3_DIR / "phase3_facturation_resume.csv",
    ):
        if result_path.is_file():
            result_models = pd.read_csv(result_path, usecols=["model"])["model"]
            expected_models = set(result_models.dropna().astype(str))
            if expected_models:
                break

    candidates: list[tuple[int, int, int, int, int, int, Path]] = []
    for directory in PHASE2_DIRS:
        if not directory.is_dir():
            continue
        for path in directory.glob("benchmark_predictions_all_models*.csv"):
            header = set(pd.read_csv(path, nrows=0).columns)
            if not PREDICTION_COLUMNS.issubset(header):
                continue
            inventory = pd.read_csv(path, usecols=["model", "split"])
            models = set(inventory["model"].dropna().astype(str))
            model_count = len(models)
            test_count = int(inventory["split"].eq("test").sum())
            native_priority = int("15min" in path.name.lower())
            candidates.append(
                (
                    int(bool(expected_models) and models == expected_models),
                    len(models.intersection(expected_models)),
                    model_count,
                    native_priority,
                    test_count,
                    path.stat().st_mtime_ns,
                    path,
                )
            )
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate[:6])[6]


def _phase2_configuration_file(prediction_path: Path | None) -> Path | None:
    if prediction_path is None:
        return None
    prediction_models = set(
        pd.read_csv(prediction_path, usecols=["model"])["model"]
        .dropna()
        .astype(str)
    )
    candidates = (
        prediction_path.with_name("benchmark_configuration_15min.json"),
        prediction_path.parent / "benchmark_configuration.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        configuration = json.loads(path.read_text(encoding="utf-8"))
        configured_models = set(
            map(
                str,
                configuration.get("completed_models")
                or configuration.get("models")
                or [],
            )
        )
        if not configured_models or configured_models == prediction_models:
            return path
    return None


@st.cache_data(show_spinner="Chargement des prédictions de benchmark…")
def load_predictions(
    path_string: str, size: int, modified_ns: int
) -> pd.DataFrame:
    del size, modified_ns
    frame = pd.read_csv(path_string, parse_dates=["target_timestamp"])
    missing = sorted(PREDICTION_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Colonnes de prédiction manquantes : {missing}")
    return frame.sort_values(["target_timestamp", "model"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_csv(path_string: str, size: int, modified_ns: int) -> pd.DataFrame:
    del size, modified_ns
    path = Path(path_string)
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_tariff(path_string: str, size: int, modified_ns: int) -> dict:
    del size, modified_ns
    path = Path(path_string)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


@st.cache_data(show_spinner=False)
def load_phase2_configuration(path_string: str, size: int, modified_ns: int) -> dict:
    del size, modified_ns
    path = Path(path_string)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


@st.cache_data(show_spinner="Ventilation des coûts par plage horaire…", ttl=900)
def load_period_costs(
    path_string: str,
    size: int,
    modified_ns: int,
    model: str,
    series: str,
) -> pd.DataFrame:
    del size, modified_ns
    path = Path(path_string)
    required = [
        "model",
        "series",
        "tariff_period",
        "active_energy_kwh",
        "energy_cost_before_tax_tnd",
        "vat_energy_tnd",
        "municipal_surcharge_tnd",
        "energy_cost_total_tnd",
    ]
    if not path.is_file():
        return pd.DataFrame()
    available = set(pd.read_csv(path, nrows=0).columns)
    missing = sorted(set(required).difference(available))
    if missing:
        raise ValueError(f"Colonnes de facturation manquantes : {missing}")

    totals: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=required, chunksize=150_000):
        selected = chunk.loc[chunk["model"].eq(model) & chunk["series"].eq(series)]
        if not selected.empty:
            totals.append(
                selected.groupby("tariff_period", as_index=False)[required[3:]].sum()
            )
    if not totals:
        return pd.DataFrame()
    return pd.concat(totals, ignore_index=True).groupby(
        "tariff_period", as_index=False
    ).sum(numeric_only=True)


def format_tnd(value: object) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):,.2f} TND".replace(",", " ")


def _load_project_csv(path: Path) -> pd.DataFrame:
    signature = _file_signature(path)
    return load_csv(*signature)


def _render_historical_cards(frame: pd.DataFrame, tariff: dict) -> None:
    power_column, subscription, unit = _power_contract(tariff)
    active_total = frame["AEa"].sum(min_count=1)
    peak = frame[power_column].max() if power_column in frame else np.nan
    factor = frame["power_factor_estimated"].min()
    columns = st.columns(4)
    columns[0].metric(
        "Énergie active mesurée",
        f"{active_total:,.0f} kWh" if pd.notna(active_total) else "—",
    )
    columns[1].metric(
        f"Demande maximale ({unit})",
        f"{peak:,.2f}" if pd.notna(peak) else "—",
    )
    columns[2].metric(
        f"Puissance souscrite ({unit})",
        f"{subscription:,.0f}" if np.isfinite(subscription) else "—",
    )
    columns[3].metric(
        "Facteur de puissance minimal",
        f"{factor:.3f}" if pd.notna(factor) else "—",
    )


def _power_contract(tariff: dict) -> tuple[str, float, str]:
    if tariff.get("tariff_mode") == "uniforme_facture":
        return "Smax", float(tariff.get("subscribed_power_kva", np.nan)), "kVA"
    return "Pmax", float(tariff.get("subscribed_power_kw", np.nan)), "kW"


def historical_module(frame: pd.DataFrame, tariff: dict) -> None:
    st.header("Analyse historique")
    if frame.empty:
        st.warning("Données traitées introuvables. Exécutez le prétraitement Phase 1.")
        return

    min_date = frame["timestamp"].min().date()
    max_date = frame["timestamp"].max().date()
    selected_dates = st.date_input(
        "Période historique",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
        start, end = selected_dates
    else:
        start = end = selected_dates
    filtered = frame.loc[frame["timestamp"].dt.date.between(start, end)].copy()
    if filtered.empty:
        st.warning("Aucune mesure sur cette période.")
        return

    available_metrics = [
        column
        for column in METRIC_LABELS
        if column in filtered and filtered[column].notna().any()
    ]
    if not available_metrics:
        st.warning("Aucune variable énergétique valide sur cette période.")
        return

    metric = st.selectbox(
        "Paramètre à analyser",
        available_metrics,
        format_func=lambda value: METRIC_LABELS[value],
    )
    _render_historical_cards(filtered, tariff)
    valid = filtered.dropna(subset=[metric])
    if valid.empty:
        st.warning("Aucune valeur exploitable pour ce paramètre sur la période choisie.")
        return

    valid["minute_of_day"] = valid["timestamp"].dt.hour * 60 + valid["timestamp"].dt.minute
    profile = valid.groupby("minute_of_day", as_index=False)[metric].mean()
    profile["heure"] = pd.to_datetime(
        profile["minute_of_day"], unit="m", origin="2026-01-01"
    )
    fig = px.line(
        profile,
        x="heure",
        y=metric,
        title=f"Profil journalier moyen — {METRIC_LABELS[metric]}",
        labels={"heure": "Heure", metric: METRIC_LABELS[metric]},
    )
    fig.update_xaxes(tickformat="%H:%M")
    st.plotly_chart(fig, width="stretch")

    timeline = valid[["timestamp", metric]].set_index("timestamp")
    if len(timeline) > 20_000:
        timeline = timeline.resample("1h").mean()
    fig = px.line(
        timeline.reset_index(),
        x="timestamp",
        y=metric,
        title=f"Évolution temporelle — {METRIC_LABELS[metric]}",
        labels={"timestamp": "Date", metric: METRIC_LABELS[metric]},
    )
    st.plotly_chart(fig, width="stretch")

    peak = valid.loc[valid[metric].idxmax()]
    trough = valid.loc[valid[metric].idxmin()]
    columns = st.columns(2)
    columns[0].success(f"Pic : {peak[metric]:,.3f} — {peak['timestamp']}")
    columns[1].info(f"Creux : {trough[metric]:,.3f} — {trough['timestamp']}")


def benchmark_module(predictions: pd.DataFrame, phase2_config: dict) -> None:
    st.header("Arène de benchmarking IA")
    if predictions.empty:
        st.warning(
            "Aucun export de prédictions Phase 2 compatible trouvé dans "
            "`phase2_benchmark_results/` ou `results/resultats_phase2/`."
        )
        return
    test = predictions.loc[predictions["split"].eq("test")].copy()
    if test.empty:
        st.warning("Le fichier de prédictions ne contient aucun point de test.")
        return
    config_models = phase2_config.get("completed_models") or phase2_config.get("models") or []
    config_stride = phase2_config.get("stride_steps")
    config_rows = phase2_config.get("prediction_rows_per_model")
    config_min = phase2_config.get("prediction_timestamp_min")
    config_max = phase2_config.get("prediction_timestamp_max")
    if config_models:
        st.info(
            f"Export actif : {len(config_models)} modèles terminés"
            f" • pas de prédiction : {config_stride or 'non précisé'} × 15 min"
            f" • {config_rows or '—'} lignes/modèle"
            f" • période : {config_min or '—'} → {config_max or '—'}."
        )

    ranking = _load_project_csv(PHASE4_DIR / "phase4_classement.csv")
    if not ranking.empty and "rank" in ranking:
        ordered = ranking.sort_values("rank")["model"].tolist()
    else:
        ordered = sorted(test["model"].dropna().unique())
    available = set(test["model"].dropna().unique())
    models = [model for model in ordered if model in available]
    selected_models = st.multiselect(
        "Modèles à comparer",
        models,
        default=models[: min(3, len(models))],
    )
    target = st.selectbox(
        "Sortie à visualiser",
        ["AEa", "AEr", "Pmax", "Smax"],
        format_func=lambda value: METRIC_LABELS[value],
    )
    if not selected_models:
        st.info("Sélectionnez au moins un modèle.")
        return

    selected = test.loc[test["model"].isin(selected_models)].copy()
    date_min = selected["target_timestamp"].min().date()
    date_max = selected["target_timestamp"].max().date()
    date_range = st.date_input(
        "Période de test",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
        key="benchmark_dates",
    )
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start, end = date_range
    else:
        start = end = date_range
    selected = selected.loc[
        selected["target_timestamp"].dt.date.between(start, end)
    ].sort_values("target_timestamp")
    if selected.empty:
        st.warning("Aucune prédiction sur cette période.")
        return

    fig = go.Figure()
    real = (
        selected.loc[selected["model"].eq(selected_models[0])]
        .drop_duplicates("target_timestamp")
        .sort_values("target_timestamp")
    )
    fig.add_trace(
        go.Scattergl(
            x=real["target_timestamp"],
            y=real[f"real_{target}"],
            name="Réel",
            mode="lines",
            line={"width": 2, "color": "#111827"},
        )
    )
    for model in selected_models:
        part = selected.loc[selected["model"].eq(model)].sort_values("target_timestamp")
        fig.add_trace(
            go.Scattergl(
                x=part["target_timestamp"],
                y=part[f"pred_{target}"],
                name=f"{model} — prédit",
                mode="lines",
            )
        )
    fig.update_layout(
        title=f"Valeurs réelles vs prédictions — {target}",
        xaxis_title="Date cible",
        yaxis_title=METRIC_LABELS[target],
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")

    if ranking.empty:
        st.warning("Le classement Phase 4 est absent; seule la courbe reste disponible.")
    else:
        st.subheader("Matrice de comparaison multi-critères")
        columns = [
            "rank",
            "model",
            "mape_pct",
            "pde_pct",
            "afacture_abs_tnd",
            "afacture_pct",
            "rmse",
            "mae",
            "r2",
            "multi_criteria_score",
        ]
        visible = [column for column in columns if column in ranking]
        matrix = ranking.loc[ranking["model"].isin(selected_models), visible].sort_values(
            "rank"
        )
        st.dataframe(matrix, width="stretch", hide_index=True)

        detailed = _load_project_csv(PHASE4_DIR / "phase4_metriques_detail.csv")
        target_detail = detailed.loc[
            detailed["model"].isin(selected_models) & detailed["target"].eq(target)
        ] if not detailed.empty else pd.DataFrame()
        if not target_detail.empty:
            st.caption(f"Métriques détaillées pour {METRIC_LABELS[target]}")
            display = [
                column
                for column in ("model", "unit", "mape_pct", "mae", "rmse", "r2", "real_peak", "predicted_peak")
                if column in target_detail
            ]
            st.dataframe(
                target_detail[display].sort_values("model"),
                width="stretch",
                hide_index=True,
            )


def financial_module(tariff: dict) -> None:
    st.header("Module financier")
    summary = _load_project_csv(PHASE3_DIR / "phase3_facturation_resume.csv")
    monthly_path = PHASE3_DIR / "phase3_facturation_mensuelle.csv"
    monthly = _load_project_csv(monthly_path)
    if summary.empty:
        st.warning("Les résultats de facturation Phase 3 sont absents.")
        return


    chart_data = summary.melt(
        id_vars="model",
        value_vars=["real_bill_tnd", "predicted_bill_tnd"],
        var_name="série",
        value_name="facture_tnd",
    )
    chart_data["série"] = chart_data["série"].map(
        {"real_bill_tnd": "Réelle", "predicted_bill_tnd": "Prédite"}
    )
    fig = px.bar(
        chart_data,
        x="model",
        y="facture_tnd",
        color="série",
        barmode="group",
        title="Facture estimée réelle et prédite par modèle",
        labels={"facture_tnd": "Facture estimée (TND)", "model": "Modèle"},
    )
    st.plotly_chart(fig, width="stretch")

    table_columns = [
        "model",
        "real_bill_tnd",
        "predicted_bill_tnd",
        "absolute_error_tnd",
        "relative_error_pct",
    ]
    table_columns = [column for column in table_columns if column in summary]
    st.dataframe(
        summary[table_columns].sort_values("relative_error_pct").style.format(
            {
                column: format_tnd
                for column in ("real_bill_tnd", "predicted_bill_tnd", "absolute_error_tnd")
                if column in table_columns
            }
            | {
                "relative_error_pct": "{:.3f}%"
            }
        ),
        width="stretch",
        hide_index=True,
    )

    if monthly.empty:
        st.warning("La décomposition mensuelle Phase 3 est absente.")
        return
    model = st.selectbox(
        "Modèle pour la décomposition",
        sorted(monthly["model"].dropna().unique()),
    )
    series = st.radio(
        "Série de facturation",
        ["real", "predicted"],
        format_func={"real": "Réelle", "predicted": "Prédite"}.get,
        horizontal=True,
    )
    part = monthly.loc[
        monthly["model"].eq(model) & monthly["series"].eq(series)
    ].copy()
    cost_columns = [
        "energy_cost_before_tax_tnd",
        "vat_energy_tnd",
        "municipal_surcharge_tnd",
        "subscribed_power_fee_tnd",
        "vat_power_tnd",
        "other_fixed_charges_tnd",
    ]
    long = part.melt(
        id_vars="billing_month",
        value_vars=[column for column in cost_columns if column in part],
        var_name="composante",
        value_name="montant_tnd",
    )
    fig = px.bar(
        long,
        x="billing_month",
        y="montant_tnd",
        color="composante",
        title=f"Décomposition mensuelle — {model}",
        labels={"montant_tnd": "Montant (TND)", "billing_month": "Mois"},
    )
    fig.update_layout(barmode="stack")
    st.plotly_chart(fig, width="stretch")

    detail_path = PHASE3_DIR / "phase3_facturation_detail.csv"
    signature = _file_signature(detail_path)
    period_costs = load_period_costs(*signature, model, series)
    if not period_costs.empty:
        st.subheader("Coût énergétique par plage horaire")
        period_costs["tariff_period"] = pd.Categorical(
            period_costs["tariff_period"],
            categories=["peak_morning", "full", "peak_evening", "offpeak"],
            ordered=True,
        )
        fig = px.bar(
            period_costs.sort_values("tariff_period"),
            x="tariff_period",
            y="energy_cost_total_tnd",
            color="tariff_period",
            title=f"Ventilation des coûts énergie — {model} ({'réel' if series == 'real' else 'prédit'})",
            labels={
                "tariff_period": "Plage horaire",
                "energy_cost_total_tnd": "Coût énergie (TND)",
            },
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(period_costs, width="stretch", hide_index=True)


def _monthly_power_factor(frame: pd.DataFrame) -> pd.DataFrame:
    monthly = frame.groupby(frame["timestamp"].dt.to_period("M"))[["AEa", "AEr"]].sum(
        min_count=1
    )
    monthly["power_factor"] = power_factor_from_energy(
        monthly["AEa"].fillna(0), monthly["AEr"].fillna(0)
    )
    monthly.index = monthly.index.astype(str)
    return monthly.reset_index(names="month")


def alerts_module(frame: pd.DataFrame, predictions: pd.DataFrame, tariff: dict) -> None:
    st.header("Système d’alerte SCADA")
    if frame.empty:
        st.warning("Les données historiques sont absentes.")
        return

    power_column, subscribed, unit = _power_contract(tariff)
    if not np.isfinite(subscribed) or subscribed <= 0:
        st.error("La puissance souscrite n’est pas définie dans la grille tarifaire.")
        return
    maximum = pd.to_numeric(frame[power_column], errors="coerce").max()
    warning_limit = 0.90 * subscribed
    columns = st.columns(3)
    columns[0].metric(f"Seuil de vigilance ({unit})", f"{warning_limit:.1f}")
    columns[1].metric(f"Puissance souscrite ({unit})", f"{subscribed:.1f}")
    columns[2].metric(f"Maximum historique ({unit})", f"{maximum:.2f}")
    if maximum > subscribed:
        st.error(
            f"Dépassement détecté : {maximum:.2f} {unit} > {subscribed:.2f} {unit}."
        )
    elif maximum >= warning_limit:
        st.warning(
            f"Risque de dépassement : le maximum a atteint {maximum / subscribed:.1%} "
            "de la puissance souscrite."
        )
    else:
        st.success("Aucun dépassement de puissance souscrite détecté dans l’historique.")

    monthly_pf = _monthly_power_factor(frame)
    if not monthly_pf.empty:
        minimum_pf = float(monthly_pf["power_factor"].min())
        if minimum_pf < 0.80:
            st.error(
                f"Facteur de puissance très dégradé : minimum mensuel {minimum_pf:.3f}; "
                "le contrat prévoit une pénalité sous 0,80."
            )
        elif minimum_pf < 0.90:
            st.warning(
                f"Facteur de puissance sous le seuil de vigilance 0,90 "
                f"(minimum mensuel {minimum_pf:.3f})."
            )
        else:
            st.success(f"Facteur de puissance mensuel conforme : minimum {minimum_pf:.3f}.")
        st.caption(
            "PF mensuel calculé à partir des énergies actives/réactives disponibles. "
            "Le contrat distingue le seuil de vigilance 0,90 du seuil de pénalité 0,80."
        )

    power_events = frame.loc[
        pd.to_numeric(frame[power_column], errors="coerce").ge(warning_limit),
        ["timestamp", power_column],
    ].copy()
    power_events["type"] = f"Demande {unit}"
    power_events["niveau"] = np.where(
        power_events[power_column].gt(subscribed), "Critique", "Vigilance"
    )
    power_events = power_events.rename(columns={power_column: "valeur"})
    power_events["unité"] = unit

    pf_events = frame.loc[
        frame["power_factor_estimated"].lt(0.90),
        ["timestamp", "power_factor_estimated"],
    ].copy()
    pf_events["type"] = "Facteur de puissance estimé"
    pf_events["niveau"] = np.where(
        pf_events["power_factor_estimated"].lt(0.80), "Critique", "Vigilance"
    )
    pf_events = pf_events.rename(columns={"power_factor_estimated": "valeur"})
    pf_events["unité"] = "PF"
    events = pd.concat([power_events, pf_events], ignore_index=True)
    if not events.empty:
        st.subheader("Événements historiques à examiner")
        st.dataframe(
            events.sort_values("timestamp", ascending=False).head(20),
            width="stretch",
            hide_index=True,
        )

    test = predictions.loc[predictions["split"].eq("test")] if not predictions.empty else pd.DataFrame()
    if test.empty:
        st.info("Aucune prédiction disponible pour estimer les risques futurs.")
        return
    st.subheader("Risque sur les prédictions Phase 2")
    model = st.selectbox(
        "Modèle à surveiller",
        sorted(test["model"].dropna().unique()),
        key="alert_model",
    )
    predicted = test.loc[test["model"].eq(model)].copy()
    peak = pd.to_numeric(predicted[power_column.replace("Smax", "pred_Smax").replace("Pmax", "pred_Pmax")], errors="coerce").max()
    pf_monthly = predicted.groupby(
        predicted["target_timestamp"].dt.to_period("M")
    )[["pred_AEa", "pred_AEr"]].sum()
    pf_monthly["power_factor"] = power_factor_from_energy(
        pf_monthly["pred_AEa"].fillna(0), pf_monthly["pred_AEr"].fillna(0)
    )
    forecast_pf = float(pf_monthly["power_factor"].min()) if not pf_monthly.empty else np.nan
    c1, c2 = st.columns(2)
    if peak > subscribed:
        c1.error(f"Puissance prédite maximale : {peak:.2f} {unit} — dépassement.")
    elif peak >= warning_limit:
        c1.warning(f"Puissance prédite maximale : {peak:.2f} {unit} — vigilance.")
    else:
        c1.success(f"Puissance prédite maximale : {peak:.2f} {unit}.")
    if np.isfinite(forecast_pf) and forecast_pf < 0.90:
        level = "pénalité contractuelle possible (< 0,80)" if forecast_pf < 0.80 else "vigilance (< 0,90)"
        c2.warning(f"PF mensuel prédit minimal : {forecast_pf:.3f} — {level}.")
    elif np.isfinite(forecast_pf):
        c2.success(f"PF mensuel prédit minimal : {forecast_pf:.3f}.")
    else:
        c2.info("Facteur de puissance prédit indisponible.")


processed_path = (
    PROCESSED_PATH if PROCESSED_PATH.is_file() else CLEAN_PARQUET_PATH
)
processed_signature = _file_signature(processed_path)
frame = load_processed(*processed_signature)
prediction_path = _prediction_file()
predictions = (
    load_predictions(*_file_signature(prediction_path))
    if prediction_path is not None
    else pd.DataFrame()
)
phase2_configuration_path = _phase2_configuration_file(prediction_path)
phase2_config = (
    load_phase2_configuration(*_file_signature(phase2_configuration_path))
    if phase2_configuration_path is not None
    else {}
)
tariff = load_tariff(*_file_signature(TARIFF_PATH))

st.title("SUP'COM — Tableau de bord SCADA énergétique")
st.caption("Analyse historique • Benchmark IA • Facturation • Alertes")
if frame.empty:
    st.sidebar.warning("Données historiques non disponibles.")
else:
    st.sidebar.success(f"Mesures historiques : {len(frame):,}")
    st.sidebar.caption(
        f"Période : {frame['timestamp'].min():%Y-%m-%d} → "
        f"{frame['timestamp'].max():%Y-%m-%d}"
    )
if prediction_path is not None:
    st.sidebar.caption(f"Benchmark chargé : {prediction_path.parent.name}/{prediction_path.name}")
if phase2_config:
    completed_models = phase2_config.get("completed_models") or phase2_config.get("models") or []
    st.sidebar.caption(
        f"Résultats : {len(completed_models)} modèles • "
        f"{phase2_config.get('prediction_rows_per_model', '—')} points/modèle"
    )

module = st.sidebar.radio(
    "Module",
    ["Analyse historique", "Benchmarking IA", "Module financier", "Système d'alerte"],
)

if module == "Analyse historique":
    historical_module(frame, tariff)
elif module == "Benchmarking IA":
    benchmark_module(predictions, phase2_config)
elif module == "Module financier":
    financial_module(tariff)
else:
    alerts_module(frame, predictions, tariff)
