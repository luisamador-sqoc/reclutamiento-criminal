# -*- coding: utf-8 -*-
# ======================================================================
# Grafica lo observado contra lo estimado a nivel nacional, en español o inglés.
#
# Entradas: datos/Reclutamiento_Data frame_20260218.xlsx
# Salidas: resultados/resultados_mensuales_estados.csv
# Paquetes: matplotlib, numpy, pandas
# Nota: Requiere los resultados de reclutamiento_optimizado.py.
# Ejecutar desde la carpeta principal del repositorio.
# ======================================================================

"""
NACIONAL — Observado vs Predicho (8 delitos) + gráfica de puntos
- Barras: observado nacional (suma de estados) desde Excel
- Línea:  predicho nacional (suma de estados) desde CSV de resultados
- Corte:  desde enero 2021 (inclusive)
- Layout: 3x3 (8 gráficas) con fila 3 centrada (2 gráficas)
- Fuente: Arial (fallback si no está disponible)

FIXES:
  1. Fechas: usa ANIO + MES_NUM en lugar de T_MES (meses en español causaban NaT)
  2. Dot plot: orden de delitos ajustado a imagen de referencia
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import font_manager as fm

# =========================
# AJUSTA RUTAS
# =========================
PATH_CSV   = "resultados/resultados_mensuales_estados.csv"
PATH_XLSX  = r"datos/Reclutamiento_Data frame_20260218.xlsx"

# Corte temporal
START_DATE = "2021-01-01"

# Año para la gráfica de puntos
ANIO_DOTS = 2025

# Estilo
NAVY  = "#285275"
GREEN = "#12B76A"

MESES = ["ENERO","FEBRERO","MARZO","ABRIL","MAYO","JUNIO","JULIO",
         "AGOSTO","SEPTIEMBRE","OCTUBRE","NOVIEMBRE","DICIEMBRE"]

# Orden para el GRID 3x3 (sin cambios)
VARS = [
    "homicidios", "extorsion", "secuestro",
    "financieros", "armas", "narcomenudeo",
    "hidrocarburos", "trafico",
]

# -------------------------------------------------------
# FIX 2: Orden para el DOT PLOT basado en imagen referencia
# (de abajo hacia arriba en la gráfica horizontal)
# -------------------------------------------------------
VARS_DOTS_ORDER = [
    "secuestro",      # abajo
    "narcomenudeo",
    "trafico",
    "financieros",
    "hidrocarburos",
    "extorsion",
    "armas",
    "homicidios",     # arriba
]

LABELS = {
    "homicidios":    "Homicidios",
    "secuestro":     "Secuestros",
    "extorsion":     "Extorsiones",
    "narcomenudeo":  "Narcomenudeo",
    "financieros":   "Delitos financieros/fiscales",
    "hidrocarburos": "Robo de hidrocarburos",
    "trafico":       "Narcotráfico",
    "armas":         "Armas y explosivos",
}

LABELS_EN = {
    "homicidios":    "Homicide",
    "secuestro":     "Kidnapping",
    "extorsion":     "Extortion",
    "narcomenudeo":  "Retail drug distribution",
    "financieros":   "Financial & tax crimes",
    "hidrocarburos": "Fuel theft",
    "trafico":       "Drug trafficking",
    "armas":         "Firearms & explosives",
}

# Hojas en Excel
SHEETS_VARS = [
    ("HOMICIDIOS","homicidios"),
    ("EXTORSIÓN","extorsion"),
    ("SECUESTRO","secuestro"),
    ("FINANCIEROS","financieros"),
    ("ARMAS","armas"),
    ("NARCOMENUDEO","narcomenudeo"),
    ("HIDROCARBUROS","hidrocarburos"),
    ("TRAFICO","trafico"),
]

# =========================
# Helpers
# =========================
def _clean_cols(df):
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df

def _set_font_arial_fallback():
    try:
        available = {f.name for f in fm.fontManager.ttflist}
        if "Arial" in available:
            plt.rcParams.update({"font.family": "Arial"})
        else:
            plt.rcParams.update({"font.family": "DejaVu Sans"})
            print("AVISO: Arial no encontrada. Usando DejaVu Sans como fallback.")
    except Exception:
        plt.rcParams.update({"font.family": "DejaVu Sans"})

def read_observed_excel_national(path_xlsx):
    all_long = None
    for sheet, var in SHEETS_VARS:
        df = pd.read_excel(path_xlsx, sheet_name=sheet, dtype=str)
        df = _clean_cols(df)

        year_col = "AÑO" if "AÑO" in df.columns else ("ANIO" if "ANIO" in df.columns else None)
        if year_col is None:
            raise ValueError(f"No encuentro columna AÑO/ANIO en la pestaña: {sheet}")
        if "ENTIDAD" not in df.columns:
            raise ValueError(f"No encuentro columna ENTIDAD en la pestaña: {sheet}")

        df = df[df["ENTIDAD"].notna()]
        df = df[~df["ENTIDAD"].str.strip().isin(["", "EXTRANJERO"])]
        df["ANIO"] = pd.to_numeric(df[year_col], errors="coerce")
        df = df[df["ANIO"].notna()].copy()
        df["ANIO"] = df["ANIO"].astype(int)

        for m in MESES:
            if m not in df.columns:
                df[m] = 0
            df[m] = pd.to_numeric(df[m], errors="coerce").fillna(0.0)

        g = df.groupby("ANIO")[MESES].sum().reset_index()

        rows = []
        for _, r in g.iterrows():
            y = int(r["ANIO"])
            for i, m in enumerate(MESES, 1):
                rows.append({"date": pd.Timestamp(year=y, month=i, day=1), var: float(r[m])})

        long = pd.DataFrame(rows)
        all_long = long if all_long is None else all_long.merge(long, on="date", how="outer")

    all_long = all_long.sort_values("date").reset_index(drop=True)
    all_long[VARS] = all_long[VARS].fillna(0.0)
    return all_long

def read_predicted_csv_national(path_csv):
    pred = pd.read_csv(path_csv, encoding="utf-8-sig")
    pred.columns = [c.strip() for c in pred.columns]

    # -------------------------------------------------------
    # FIX 1: Usar ANIO + MES_NUM directamente.
    # T_MES tiene meses en español (ene, abr, jul, oct) que
    # pandas no parsea, generando ~640 NaT y meses faltantes
    # en la gráfica del grid.
    # -------------------------------------------------------
    pred["ANIO"]    = pd.to_numeric(pred["ANIO"],    errors="coerce")
    pred["MES_NUM"] = pd.to_numeric(pred["MES_NUM"], errors="coerce")
    pred["date"]    = pd.to_datetime(
        dict(year=pred["ANIO"], month=pred["MES_NUM"], day=1),
        errors="coerce"
    )

    pred = pred[pred["date"].notna()].copy()

    pred_cols = [f"pred_{v}" for v in VARS]
    missing = [c for c in pred_cols if c not in pred.columns]
    if missing:
        raise ValueError(f"Faltan columnas en el CSV: {missing}")

    nat = pred.groupby("date")[pred_cols].sum().reset_index().sort_values("date")
    return nat

def build_year_ticks(dates):
    dmin = pd.to_datetime(dates.min())
    dmax = pd.to_datetime(dates.max())
    years = list(range(dmin.year, dmax.year + 1))
    ticks  = [pd.Timestamp(year=y, month=6, day=1) for y in years]
    labels = [str(y) for y in years]
    return ticks, labels

# =========================
# PLOT 1: Grid 8 delitos
# =========================
def plot_8_grid(obs_df, pred_df, out_png="resultados/graf_nacional_obs_vs_pred_8delitos.png", lang="es"):
    df = obs_df.merge(pred_df, on="date", how="inner")
    df = df[df["date"] >= pd.to_datetime(START_DATE)].copy()
    if df.empty:
        raise ValueError("Después del corte (>= Ene 2021) no quedaron datos.")

    xticks, xlabels = build_year_ticks(df["date"])

    lbl = LABELS_EN if lang == "en" else LABELS
    if lang == "en":
        legend_labels = ["Forecast (national)", "Observed (national)"]
        suptitle      = "National comparison: forecast vs. observed (8 crime types)"
    else:
        legend_labels = ["Pronóstico (nacional)", "Observado (nacional)"]
        suptitle      = "Comparativo nacional: observado vs pronosticado (8 delitos)"

    _set_font_arial_fallback()
    plt.rcParams.update({
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         False,
    })

    fig = plt.figure(figsize=(16, 12))
    gs  = GridSpec(3, 6, figure=fig, wspace=0.25, hspace=0.35)

    ax_map = {
        "homicidios":    fig.add_subplot(gs[0, 0:2]),
        "extorsion":     fig.add_subplot(gs[0, 2:4]),
        "secuestro":     fig.add_subplot(gs[0, 4:6]),
        "financieros":   fig.add_subplot(gs[1, 0:2]),
        "armas":         fig.add_subplot(gs[1, 2:4]),
        "narcomenudeo":  fig.add_subplot(gs[1, 4:6]),
        "hidrocarburos": fig.add_subplot(gs[2, 1:3]),
        "trafico":       fig.add_subplot(gs[2, 3:5]),
    }

    h_pred = h_obs = None
    for v in VARS:
        ax     = ax_map[v]
        y_obs  = df[v].values
        y_pred = df[f"pred_{v}"].values

        bars = ax.bar(df["date"], y_obs,  color=NAVY,  alpha=0.82, width=25)
        line, = ax.plot(df["date"], y_pred, color=GREEN, linewidth=2.7)

        if h_obs  is None: h_obs  = bars[0]
        if h_pred is None: h_pred = line

        ax.set_title(lbl.get(v, v), fontsize=16, color=NAVY, fontweight="bold")
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=13)
        ax.tick_params(axis="y", labelsize=13)

    fig.legend(
        handles=[h_pred, h_obs],
        labels=legend_labels,
        loc="lower center", bbox_to_anchor=(0.5, 0.03),
        ncol=2, frameon=False, fontsize=15
    )
    fig.suptitle(suptitle, fontsize=20, fontweight="bold", color=NAVY, y=0.98)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.12)
    fig.savefig(out_png, dpi=250)
    plt.close(fig)
    print("Guardado:", out_png)

# =========================
# PLOT 2: Dot plot
# =========================
def plot_dots_year(obs_df, pred_df, year=None, out_png=None, lang="es"):
    """
    Si year=None  → suma todos los años disponibles desde START_DATE.
    Si year=int   → suma solo ese año (comportamiento original).
    lang="es"     → etiquetas en español
    lang="en"     → etiquetas en inglés
    """
    df = obs_df.merge(pred_df, on="date", how="inner")
    df = df[df["date"] >= pd.to_datetime(START_DATE)].copy()
    if df.empty:
        raise ValueError("No hay datos después del corte para graficar.")

    if year is not None:
        df = df[df["date"].dt.year == int(year)].copy()
        if df.empty:
            raise ValueError(f"No hay datos para el año {year}.")
        year_label = str(year)
        year_tag   = str(year)
    else:
        years_avail = sorted(df["date"].dt.year.unique())
        year_label  = f"{years_avail[0]}–{years_avail[-1]}"
        year_tag    = f"{years_avail[0]}_{years_avail[-1]}"

    obs_tot  = {v: float(df[v].sum())           for v in VARS}
    pred_tot = {v: float(df[f"pred_{v}"].sum()) for v in VARS}

    lbl   = LABELS_EN if lang == "en" else LABELS
    cats  = [lbl[v] for v in VARS_DOTS_ORDER]
    y_pos = np.arange(len(VARS_DOTS_ORDER))

    x_obs  = np.array([obs_tot[v]  for v in VARS_DOTS_ORDER], dtype=float)
    x_pred = np.array([pred_tot[v] for v in VARS_DOTS_ORDER], dtype=float)

    if lang == "en":
        label_obs  = "Observed values"
        label_pred = "Forecast values"
        xlabel     = "Cumulative total (Jan 2021–Dec 2025)"
        title      = f"Best-fit forecast vs. observed values ({year_label})"
    else:
        label_obs  = "Valores reales"
        label_pred = "Valores pronosticados"
        xlabel     = "Total acumulado (Ene 2021–Dic 2025)"
        title      = f"Ajuste del mejor escenario pronosticado vs valores observados ({year_label})"

    _set_font_arial_fallback()
    plt.rcParams.update({
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         False,
    })

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.scatter(x_obs,  y_pos, s=45, color=NAVY,  label=label_obs,  zorder=3)
    ax.scatter(x_pred, y_pos, s=45, color=GREEN, label=label_pred, zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats, fontsize=13)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_title(title, fontsize=16, fontweight="bold", color=NAVY, pad=10)
    ax.legend(loc="lower right", frameon=True, fontsize=11)

    fig.tight_layout()
    if out_png is None:
        out_png = f"resultados/graf_puntos_{year_tag}_8delitos.png"
    fig.savefig(out_png, dpi=250)
    plt.close(fig)
    print("Guardado:", out_png)

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    obs_nat  = read_observed_excel_national(PATH_XLSX)
    pred_nat = read_predicted_csv_national(PATH_CSV)

    # ── Versión en español ──
    plot_8_grid(obs_nat, pred_nat,
                out_png="resultados/graf_nacional_obs_vs_pred_8delitos_es.png", lang="es")
    plot_dots_year(obs_nat, pred_nat,
                   out_png="resultados/graf_puntos_2021_2025_8delitos_es.png", lang="es")

    # ── Versión en inglés ──
    plot_8_grid(obs_nat, pred_nat,
                out_png="resultados/graf_nacional_obs_vs_pred_8delitos_en.png", lang="en")
    plot_dots_year(obs_nat, pred_nat,
                   out_png="resultados/graf_puntos_2021_2025_8delitos_en.png", lang="en")

    # Si también quieres solo un año específico, descomenta:
    # plot_dots_year(obs_nat, pred_nat, year=ANIO_DOTS, lang="es", out_png=f"resultados/graf_puntos_{ANIO_DOTS}_8delitos_es.png")
    # plot_dots_year(obs_nat, pred_nat, year=ANIO_DOTS, lang="en", out_png=f"resultados/graf_puntos_{ANIO_DOTS}_8delitos_en.png")
    