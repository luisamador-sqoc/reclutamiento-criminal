# -*- coding: utf-8 -*-
# ======================================================================
# Simula un millón de escenarios por entidad con JAX, los ajusta a 8 delitos (2021-2025) y exporta estimaciones y rangos.
#
# Entradas: datos/Reclutamiento_Data frame_20260218.xlsx
# Salidas: resultados/graf_cierre_anual.png, resultados/graf_obs_vs_pred.png, resultados/graf_serie_mensual.png, resultados/rangos_escenarios_estados.csv, resultados/resultados_mensuales_estados.csv, resultados/tabla_diciembre_estados.csv
# Paquetes: jax, matplotlib, numpy, pandas, scipy
# Nota: Diseñado para GPU o TPU (Google Colab); en CPU es mucho más lento.
# Ejecutar desde la carpeta principal del repositorio.
# ======================================================================

"""
Reclutamiento_optimizado.py — Version JAX para 1M+ escenarios
Compatible con Google Colab (CPU/GPU/TPU)

Optimizaciones vs version original:
  1. solve_ivp (LSODA) -> RK4 paso fijo vectorizado (~50x por evaluacion)
  2. scipy.optimize por escenario -> busqueda en grilla sobre (A0,K0) para
     todos los escenarios simultaneamente (~10,000x menos overhead)
  3. Vectorizacion masiva con JAX (vmap/scan) en GPU/TPU
  4. Calculo de loss incremental (O(N) memoria vs O(N*T))
  5. float32 para maximizar throughput en TPU

Resultado: 1M escenarios en ~2-5 min en TPU, vs 2h para 100 en CPU original.

Instalacion (Colab):
  # Para TPU:
  !pip install jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
  !pip install pandas openpyxl matplotlib tqdm

  # Para GPU:
  !pip install jax[cuda12] pandas openpyxl matplotlib tqdm

  # Para CPU (mas lento pero funciona):
  !pip install jax pandas openpyxl matplotlib tqdm

Ejecucion:
  python Reclutamiento_optimizado.py
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── JAX ──
import jax
import jax.numpy as jnp
from jax import jit
from jax.scipy.special import gammaln

print(f"JAX backend: {jax.default_backend()}")
print(f"JAX devices: {jax.devices()}")

# ============================================================
# SECCION 1 — CONFIGURACION
# ============================================================

ANIO_INICIO  = 2021
ANIO_FIN     = 2025
N_ESCENARIOS = 1_000_000
RUTA_EXCEL   = "datos/Reclutamiento_Data frame_20260218.xlsx"
ESTADOS_A_CORRER = []   # [] = TODOS

# Grilla de busqueda (A0, K0) — puntos por eje
GRID_SIZE    = 50        # 50x50 = 2500 puntos
BATCH_SIZE   = 500_000   # escenarios por lote JAX (ajustar segun memoria)
GRID_CHUNK   = 25        # puntos de grilla evaluados en paralelo via vmap

MESES = ["ENERO","FEBRERO","MARZO","ABRIL","MAYO","JUNIO","JULIO",
         "AGOSTO","SEPTIEMBRE","OCTUBRE","NOVIEMBRE","DICIEMBRE"]

NAVY    = "#285275"
GREEN   = "#12B76A"
GREY_LT = "#E5E7EB"

# ---- 8 delitos (v9: se quita "salud") ----
VARS_DELITO = ["homicidios","secuestro","extorsion","narcomenudeo",
               "financieros","hidrocarburos","trafico","armas"]

RELIABILITY_W = dict(hom=3.5, arm=2.5, ext=1.3, nar=1.1, sec=0.9,
                     fin=0.8, hid=0.7, tra=0.7)
_norm = len(RELIABILITY_W) / sum(RELIABILITY_W.values())
W_LOSS = {k: float(v * _norm) for k, v in RELIABILITY_W.items()}

# Pesos en orden de VARS_DELITO (8 delitos)
W_ARRAY = jnp.array([
    W_LOSS["hom"], W_LOSS["sec"], W_LOSS["ext"],
    W_LOSS["nar"], W_LOSS["fin"], W_LOSS["hid"], W_LOSS["tra"], W_LOSS["arm"]
], dtype=jnp.float32)

NORM_DICT = {
    "CIUDAD DE MEXICO" : "CIUDAD DE MEXICO",
    "CDMX"             : "CIUDAD DE MEXICO",
    "COAHUILA"         : "COAHUILA DE ZARAGOZA",
    "MEXICO"           : "ESTADO DE MEXICO",
    "MICHOACAN"        : "MICHOACAN DE OCAMPO",
    "NUEVO LEON"       : "NUEVO LEON",
    "QUERETARO"        : "QUERETARO",
    "SAN LUIS POTOSI"  : "SAN LUIS POTOSI",
    "VERACRUZ"         : "VERACRUZ DE IGNACIO DE LA LLAVE",
    "YUCATAN"          : "YUCATAN",
}

# ============================================================
# SECCION 2 — ESPECIFICACION DE PARAMETROS
# ============================================================

# (nombre_corto, low, high)
PARAM_SPEC = [
    ("tasa_base_rec",        0.020,   0.035),    # 0
    ("sensib_rec_pago",      0.001,   0.010),    # 1
    ("sensib_rec_pers",      0.006,   0.015),    # 2
    ("comp_cooptacion",      0.000,   0.003),    # 3
    ("tasa_incap_pers",      0.005,   0.010),    # 4
    ("tasa_letal_pers",      0.0006,  0.0015),   # 5
    ("tasa_des_base",        0.0015,  0.005),    # 6
    ("sensib_des_pago",      0.010,   0.035),    # 7
    ("sensib_des_pers",      0.004,   0.010),    # 8
    ("prod_ingresos",        0.20,    0.60),     # 9
    ("salario_min",          0.30,    0.60),     # 10
    ("costos_op",            0.15,    0.35),     # 11
    ("prop_decomiso",        0.03,    0.10),     # 12
    ("prod_homicidios",      0.009,   0.050),    # 13
    ("tasa_extorsiones",     0.003,   0.018),    # 14
    ("tasa_secuestros",      0.00006, 0.00035),  # 15
    ("comp_interorg",        0.08,    0.16),     # 16
    ("tr_extorsion",         0.30,    0.45),     # 17
    ("tr_secuestro",         0.75,    0.90),     # 18
    ("tr_homicidio",         0.92,    0.97),     # 19
    ("tasa_narco",           0.00012, 0.00030),  # 20
    ("tasa_armas",           0.0030,  0.0075),   # 21
    ("tasa_financieros",     0.0008,  0.0022),   # 22
    ("tasa_hidro",           0.0015,  0.0035),   # 23
    ("tasa_trafico",         0.00018, 0.00048),  # 24
    ("tr_narco",             0.80,    0.95),     # 25
    ("tr_armas",             0.85,    0.95),     # 26
    ("tr_financieros",       0.80,    0.95),     # 27
    ("tr_hidro",             0.70,    0.90),     # 28
    ("tr_trafico",           0.60,    0.85),     # 29
]

N_PARAMS = len(PARAM_SPEC)
P = {spec[0]: i for i, spec in enumerate(PARAM_SPEC)}  # indice rapido
PARAM_LOWS  = np.array([s[1] for s in PARAM_SPEC], dtype=np.float32)
PARAM_HIGHS = np.array([s[2] for s in PARAM_SPEC], dtype=np.float32)


# ============================================================
# SECCION 3 — FUNCIONES DE DATOS (mismas que original)
# ============================================================

def normalizar_estado(s):
    if not isinstance(s, str):
        return ""
    s = s.strip().upper()
    s = (s.replace("\u00c1","A").replace("\u00c9","E").replace("\u00cd","I")
          .replace("\u00d3","O").replace("\u00da","U").replace("\u00dc","U")
          .replace("\u00d1","N"))
    return NORM_DICT.get(s, s)


def make_inputs_estado(n_meses):
    t    = np.arange(1, n_meses + 1, dtype=np.float32)
    phi1, phi2 = np.pi/6, -np.pi/8
    patron     = np.array([0,0.03,0,-0.02,0,0.02,0,-0.03,0,0.02,0,-0.01], dtype=np.float32)
    patron_rep = np.tile(patron, n_meses // 12 + 1)[:n_meses]
    pers = np.clip(
        0.45 + 0.15*np.sin(2*np.pi*(t/12)+phi1)
        + 0.05*np.sin(4*np.pi*(t/12)+phi2) + patron_rep,
        0.0, 1.0).astype(np.float32)
    dem = np.clip(
        1.00 + 0.25*np.sin(2*np.pi*(t/12)-np.pi/4)
        + 0.05*np.cos(2*np.pi*(t/12))
        + np.linspace(-0.05, 0.05, n_meses, dtype=np.float32),
        0.6, 1.5).astype(np.float32)
    return pers, dem


def compute_nb_k(obs_real_dict, min_k=0.5, max_k=200.0):
    """Dispersion NegBin por variable (MOM). Retorna array (9,)."""
    k_vals = []
    for v in VARS_DELITO:
        y = np.asarray(obs_real_dict.get(v, []), dtype=np.float64)
        y = y[np.isfinite(y)]
        if y.size == 0:
            k_vals.append(max_k)
            continue
        mu = float(np.mean(y))
        var = float(np.var(y))
        if mu <= 1e-9:
            k_vals.append(max_k)
        elif var > mu + 1e-9:
            kk = (mu * mu) / (var - mu)
            k_vals.append(float(np.clip(kk, min_k, max_k)))
        else:
            k_vals.append(max_k)
    return np.array(k_vals, dtype=np.float32)


def generate_all_params(n, base_seed, cn_total, cn_ext):
    """Genera n conjuntos de parametros. Retorna (n, N_PARAMS) float32."""
    rng = np.random.default_rng(base_seed)
    u = rng.random((n, N_PARAMS)).astype(np.float32)
    params = PARAM_LOWS + u * (PARAM_HIGHS - PARAM_LOWS)

    # Ajustes de cifra negra
    if np.isfinite(cn_total):
        rng2 = np.random.default_rng(base_seed + 99999)
        c = float(np.clip(1 - cn_total, 0.88, 0.99))
        params[:, P["tr_homicidio"]] = rng2.uniform(
            max(c-0.04, 0.88), min(c+0.04, 0.99), size=n).astype(np.float32)
        c = float(np.clip(1 - cn_total, 0.70, 0.95))
        params[:, P["tr_secuestro"]] = rng2.uniform(
            max(c-0.05, 0.70), min(c+0.05, 0.95), size=n).astype(np.float32)
    if np.isfinite(cn_ext):
        rng3 = np.random.default_rng(base_seed + 199999)
        c = float(np.clip(1 - cn_ext, 0.20, 0.55))
        params[:, P["tr_extorsion"]] = rng3.uniform(
            max(c-0.05, 0.20), min(c+0.05, 0.55), size=n).astype(np.float32)

    return params


# ============================================================
# SECCION 4 — KERNEL JAX (simulacion + loss)
# ============================================================

def _simulate_and_loss_core(params, A0, K0, pers, dem, obs_real, nb_k, w_loss):
    """
    Core: simula todos los escenarios de un lote en un punto (A0, K0).
    NO decorar con @jit — se usa tanto directo como via vmap.

    params:   (B, N_PARAMS) float32
    A0, K0:   escalares
    pers:     (T,) float32
    dem:      (T,) float32
    obs_real: (T, 8) float32
    nb_k:     (8,) float32
    w_loss:   (8,) float32

    Retorna: (losses, A_means, A_finals) cada uno (B,)
    """
    B = params.shape[0]

    A = jnp.full(B, jnp.maximum(A0, 1000.0), dtype=jnp.float32)
    K = jnp.full(B, jnp.maximum(K0, 0.0), dtype=jnp.float32)
    total_nll = jnp.zeros(B, dtype=jnp.float32)
    A_sum = jnp.zeros(B, dtype=jnp.float32)

    def _deriv(A, K, pers_t, dem_t):
        """Derivadas dA/dt, dK/dt para todos los escenarios."""
        A_s = jnp.maximum(A, 1e-9)
        K_s = jnp.maximum(K, 0.0)
        pago = K_s / A_s

        tasa_rec = jnp.maximum(
            params[:, P["tasa_base_rec"]]
            + params[:, P["sensib_rec_pago"]] * pago
            - params[:, P["sensib_rec_pers"]] * pers_t
            + params[:, P["comp_cooptacion"]], 0.0)

        flujo_rec = tasa_rec * A_s
        flujo_inc = params[:, P["tasa_incap_pers"]] * pers_t * A_s
        flujo_let = params[:, P["tasa_letal_pers"]] * pers_t * A_s

        pago_ins = jnp.maximum(params[:, P["salario_min"]] - pago, 0.0)
        flujo_des = jnp.maximum(
            (params[:, P["tasa_des_base"]]
             + params[:, P["sensib_des_pago"]] * pago_ins
             + params[:, P["sensib_des_pers"]] * pers_t) * A_s, 0.0)

        dA = flujo_rec - flujo_inc - flujo_let - flujo_des

        dK = (params[:, P["prod_ingresos"]] * dem_t * A_s
              - (params[:, P["salario_min"]] + params[:, P["costos_op"]]) * A_s
              - params[:, P["prop_decomiso"]] * pers_t * K_s)

        return dA, dK

    def _observables(A, K, pers_t, dem_t):
        """9 observables en orden VARS_DELITO."""
        A_s = jnp.maximum(A, 1e-9)
        K_s = jnp.maximum(K, 0.0)
        pago = K_s / A_s
        comp = params[:, P["comp_interorg"]]
        mf = jnp.clip(
            0.7 + 0.6 * pago / (params[:, P["salario_min"]] + 1e-9),
            0.5, 1.6)

        return jnp.stack([
            params[:, P["tr_homicidio"]]   * params[:, P["prod_homicidios"]]  * A_s * (pers_t + comp),
            params[:, P["tr_secuestro"]]   * params[:, P["tasa_secuestros"]]  * A_s * dem_t,
            params[:, P["tr_extorsion"]]   * params[:, P["tasa_extorsiones"]] * A_s * dem_t,
            params[:, P["tr_narco"]]       * params[:, P["tasa_narco"]]       * A_s * dem_t,
            params[:, P["tr_financieros"]] * params[:, P["tasa_financieros"]] * A_s * mf,
            params[:, P["tr_hidro"]]       * params[:, P["tasa_hidro"]]       * A_s * jnp.power(dem_t, 0.7),
            params[:, P["tr_trafico"]]     * params[:, P["tasa_trafico"]]     * A_s * dem_t,
            params[:, P["tr_armas"]]       * params[:, P["tasa_armas"]]       * A_s * (pers_t + comp),
        ], axis=-1)  # (B, 8)

    def body_fn(carry, t_data):
        A, K, total_nll, A_sum = carry
        pers_t = t_data[0]
        dem_t  = t_data[1]
        obs_t  = t_data[2:10]

        # 1) Observables del estado actual (ANTES del paso)
        obs_pred = jnp.maximum(_observables(A, K, pers_t, dem_t), 1e-9)

        # 2) NB NLL en este timestep
        mu = obs_pred           # (B, 8)
        y  = obs_t[None, :]     # (1, 8) broadcast
        k  = nb_k[None, :]      # (1, 8) broadcast

        ll = (gammaln(y + k) - gammaln(k) - gammaln(y + 1.0)
              + k * (jnp.log(k) - jnp.log(k + mu))
              + y * (jnp.log(mu + 1e-12) - jnp.log(k + mu)))

        nll_t = jnp.sum(-ll * w_loss[None, :], axis=-1)  # (B,)

        # Acumular
        total_nll = total_nll + nll_t
        A_sum = A_sum + jnp.maximum(A, 1e-9)

        # 3) Paso RK4 (dt=1, forcing constante dentro del mes)
        k1A, k1K = _deriv(A, K, pers_t, dem_t)
        k2A, k2K = _deriv(A + 0.5*k1A, K + 0.5*k1K, pers_t, dem_t)
        k3A, k3K = _deriv(A + 0.5*k2A, K + 0.5*k2K, pers_t, dem_t)
        k4A, k4K = _deriv(A + k3A, K + k3K, pers_t, dem_t)

        A_new = jnp.maximum(A + (k1A + 2*k2A + 2*k3A + k4A) / 6, 1e-9)
        K_new = jnp.maximum(K + (k1K + 2*k2K + 2*k3K + k4K) / 6, 0.0)

        return (A_new, K_new, total_nll, A_sum), None

    # Empaquetar datos temporales: (T, 11)
    t_data = jnp.concatenate([
        pers[:, None], dem[:, None], obs_real
    ], axis=-1)

    (A_final, K_final, total_nll, A_sum), _ = jax.lax.scan(
        body_fn, (A, K, total_nll, A_sum), t_data)

    T = pers.shape[0]
    losses  = total_nll / T
    A_means = A_sum / T

    return losses, A_means, A_final


# Wrapper JIT para un solo punto de grilla (warmup/debug)
simulate_and_loss_batch = jit(_simulate_and_loss_core)


@jit
def simulate_grid_chunk(params, A0_chunk, K0_chunk, pers, dem, obs_real, nb_k, w_loss):
    """
    Evalua GRID_CHUNK puntos de grilla en paralelo via vmap.

    A0_chunk: (G,) float32 — G valores de A0
    K0_chunk: (G,) float32 — G valores de K0

    Retorna: (losses, A_means, A_finals) cada uno (G, B)
    """
    def single_point(A0, K0):
        return _simulate_and_loss_core(
            params, A0, K0, pers, dem, obs_real, nb_k, w_loss)

    return jax.vmap(single_point)(A0_chunk, K0_chunk)


@jit
def simulate_full_single(params_1, A0, K0, pers, dem):
    """
    Simulacion completa para UN escenario. Retorna series temporales.
    params_1: (N_PARAMS,)
    Retorna: A_series (T,), K_series (T,)
    """
    A = jnp.maximum(A0, 1000.0)
    K = jnp.maximum(K0, 0.0)

    def _deriv_1(A, K, pers_t, dem_t):
        A_s = jnp.maximum(A, 1e-9)
        K_s = jnp.maximum(K, 0.0)
        pago = K_s / A_s

        tasa_rec = jnp.maximum(
            params_1[P["tasa_base_rec"]]
            + params_1[P["sensib_rec_pago"]] * pago
            - params_1[P["sensib_rec_pers"]] * pers_t
            + params_1[P["comp_cooptacion"]], 0.0)

        flujo_rec = tasa_rec * A_s
        flujo_inc = params_1[P["tasa_incap_pers"]] * pers_t * A_s
        flujo_let = params_1[P["tasa_letal_pers"]] * pers_t * A_s

        pago_ins = jnp.maximum(params_1[P["salario_min"]] - pago, 0.0)
        flujo_des = jnp.maximum(
            (params_1[P["tasa_des_base"]]
             + params_1[P["sensib_des_pago"]] * pago_ins
             + params_1[P["sensib_des_pers"]] * pers_t) * A_s, 0.0)

        dA = flujo_rec - flujo_inc - flujo_let - flujo_des
        dK = (params_1[P["prod_ingresos"]] * dem_t * A_s
              - (params_1[P["salario_min"]] + params_1[P["costos_op"]]) * A_s
              - params_1[P["prop_decomiso"]] * pers_t * K_s)
        return dA, dK

    def body_fn(carry, t_data):
        A, K = carry
        pers_t, dem_t = t_data[0], t_data[1]

        A_out = jnp.maximum(A, 1e-9)
        K_out = jnp.maximum(K, 0.0)

        k1A, k1K = _deriv_1(A, K, pers_t, dem_t)
        k2A, k2K = _deriv_1(A + 0.5*k1A, K + 0.5*k1K, pers_t, dem_t)
        k3A, k3K = _deriv_1(A + 0.5*k2A, K + 0.5*k2K, pers_t, dem_t)
        k4A, k4K = _deriv_1(A + k3A, K + k3K, pers_t, dem_t)

        A_new = jnp.maximum(A + (k1A + 2*k2A + 2*k3A + k4A) / 6, 1e-9)
        K_new = jnp.maximum(K + (k1K + 2*k2K + 2*k3K + k4K) / 6, 0.0)

        return (A_new, K_new), (A_out, K_out)

    t_data = jnp.stack([pers, dem], axis=-1)
    _, (A_series, K_series) = jax.lax.scan(body_fn, (A, K), t_data)

    return A_series, K_series


def calc_observables_np(A_series, K_series, params_1, pers, dem):
    """Calcula observables para un escenario (numpy, post-procesamiento)."""
    A = np.maximum(np.array(A_series), 1e-9)
    K = np.maximum(np.array(K_series), 0.0)
    pers = np.array(pers)
    dem  = np.array(dem)
    p = np.array(params_1)

    comp = p[P["comp_interorg"]]
    pago = K / A
    mf = np.clip(0.7 + 0.6 * pago / (p[P["salario_min"]] + 1e-9), 0.5, 1.6)

    return {
        "homicidios"   : np.maximum(p[P["tr_homicidio"]]   * p[P["prod_homicidios"]]  * A * (pers + comp), 0),
        "secuestro"    : np.maximum(p[P["tr_secuestro"]]   * p[P["tasa_secuestros"]]  * A * dem, 0),
        "extorsion"    : np.maximum(p[P["tr_extorsion"]]   * p[P["tasa_extorsiones"]] * A * dem, 0),
        "narcomenudeo" : np.maximum(p[P["tr_narco"]]       * p[P["tasa_narco"]]       * A * dem, 0),
        "financieros"  : np.maximum(p[P["tr_financieros"]] * p[P["tasa_financieros"]] * A * mf, 0),
        "hidrocarburos": np.maximum(p[P["tr_hidro"]]       * p[P["tasa_hidro"]]       * A * np.power(dem, 0.7), 0),
        "trafico"      : np.maximum(p[P["tr_trafico"]]     * p[P["tasa_trafico"]]     * A * dem, 0),
        "armas"        : np.maximum(p[P["tr_armas"]]       * p[P["tasa_armas"]]       * A * (pers + comp), 0),
    }


# ============================================================
# SECCION 5 — BUSQUEDA EN GRILLA
# ============================================================

def run_grid_search(params_np, pers, dem, obs_real_2d, nb_k, w_loss, lower, upper):
    """
    Busca el mejor (A0, K0) por escenario usando grilla log-espaciada.
    Usa vmap para evaluar GRID_CHUNK puntos de grilla en paralelo.

    Retorna: best_losses, best_A_means, best_A0, best_K0, best_A_final (cada uno (N,))
    """
    N = params_np.shape[0]

    A0_grid = np.logspace(
        np.log10(max(lower[0], 10.0)),
        np.log10(upper[0]),
        GRID_SIZE, dtype=np.float32)
    K0_grid = np.logspace(
        np.log10(max(lower[1], 10.0)),
        np.log10(upper[1]),
        GRID_SIZE, dtype=np.float32)

    # Todas las combinaciones (A0, K0) como arrays planos
    A0_all, K0_all = np.meshgrid(A0_grid, K0_grid, indexing='ij')
    A0_flat = A0_all.ravel()  # (GRID_SIZE^2,)
    K0_flat = K0_all.ravel()

    best_losses  = np.full(N, 1e12, dtype=np.float32)
    best_A_means = np.zeros(N, dtype=np.float32)
    best_A0      = np.zeros(N, dtype=np.float32)
    best_K0      = np.zeros(N, dtype=np.float32)
    best_A_final = np.zeros(N, dtype=np.float32)

    total_points = len(A0_flat)
    n_batches = max(1, (N + BATCH_SIZE - 1) // BATCH_SIZE)

    # Pre-convertir lotes a JAX
    batches_jax = []
    for b in range(n_batches):
        start = b * BATCH_SIZE
        end   = min(start + BATCH_SIZE, N)
        batches_jax.append((start, end, jnp.array(params_np[start:end])))

    # Warmup JIT con el kernel vmapped
    print(f"    Compilando kernel JAX (vmap x{GRID_CHUNK}, una sola vez)...")
    t_warmup = time.time()
    _warm = simulate_grid_chunk(
        batches_jax[0][2][:100],
        jnp.array(A0_flat[:GRID_CHUNK]),
        jnp.array(K0_flat[:GRID_CHUNK]),
        pers, dem, obs_real_2d, nb_k, w_loss)
    jax.block_until_ready(_warm)
    print(f"    Compilacion: {time.time()-t_warmup:.1f}s")

    # Pad grid to multiple of GRID_CHUNK
    n_chunks = (total_points + GRID_CHUNK - 1) // GRID_CHUNK
    pad_len  = n_chunks * GRID_CHUNK - total_points
    if pad_len > 0:
        A0_flat = np.concatenate([A0_flat, np.full(pad_len, A0_flat[0])])
        K0_flat = np.concatenate([K0_flat, np.full(pad_len, K0_flat[0])])

    t0 = time.time()
    for c_idx in range(n_chunks):
        c_start = c_idx * GRID_CHUNK
        c_end   = c_start + GRID_CHUNK
        A0_chunk = jnp.array(A0_flat[c_start:c_end])
        K0_chunk = jnp.array(K0_flat[c_start:c_end])

        # Cuantos puntos reales (sin padding) hay en este chunk
        real_pts = min(GRID_CHUNK, total_points - c_idx * GRID_CHUNK)

        if c_idx % 10 == 0:
            elapsed = time.time() - t0
            done_pts = c_idx * GRID_CHUNK
            eta = (elapsed / max(done_pts, 1)) * (total_points - done_pts)
            print(f"    Grilla {done_pts:5d}/{total_points}  "
                  f"({100*done_pts/total_points:.0f}%)  "
                  f"ETA: {eta:.0f}s")

        for start, end, batch_params in batches_jax:
            # (G, B) para losses, A_means, A_finals
            losses_g, A_means_g, A_finals_g = simulate_grid_chunk(
                batch_params, A0_chunk, K0_chunk,
                pers, dem, obs_real_2d, nb_k, w_loss)

            # Traer a numpy: (real_pts, b_slice)
            b_slice = end - start
            losses_g_np   = np.array(losses_g[:real_pts, :b_slice])
            A_means_g_np  = np.array(A_means_g[:real_pts, :b_slice])
            A_finals_g_np = np.array(A_finals_g[:real_pts, :b_slice])

            # Encontrar el mejor punto de grilla por escenario (vectorizado)
            # min sobre eje 0 (grid points) => (b_slice,)
            best_in_chunk = np.argmin(losses_g_np, axis=0)       # (b_slice,)
            b_idx = np.arange(b_slice)
            chunk_best_loss   = losses_g_np[best_in_chunk, b_idx]
            chunk_best_Amean  = A_means_g_np[best_in_chunk, b_idx]
            chunk_best_Afinal = A_finals_g_np[best_in_chunk, b_idx]

            A0_chunk_np = np.array(A0_chunk[:real_pts])
            K0_chunk_np = np.array(K0_chunk[:real_pts])
            chunk_best_A0 = A0_chunk_np[best_in_chunk]
            chunk_best_K0 = K0_chunk_np[best_in_chunk]

            # Actualizar mejores globales
            improved = chunk_best_loss < best_losses[start:end]
            best_losses[start:end]  = np.where(improved, chunk_best_loss,   best_losses[start:end])
            best_A_means[start:end] = np.where(improved, chunk_best_Amean,  best_A_means[start:end])
            best_A0[start:end]      = np.where(improved, chunk_best_A0,     best_A0[start:end])
            best_K0[start:end]      = np.where(improved, chunk_best_K0,     best_K0[start:end])
            best_A_final[start:end] = np.where(improved, chunk_best_Afinal, best_A_final[start:end])

    elapsed = time.time() - t0
    print(f"    Grilla completada en {elapsed:.1f}s "
          f"({total_points} puntos x {N:,} escenarios)")

    return best_losses, best_A_means, best_A0, best_K0, best_A_final


# ============================================================
# SECCION 6 — REFINAMIENTO DEL MEJOR ESCENARIO (scipy, 1 solo)
# ============================================================

def refine_best(params_1_np, obs_real_dict, pers_np, dem_np,
                A0_init, K0_init, lower, upper, nb_k_dict):
    """Refina (A0, K0) del mejor escenario con L-BFGS-B (< 1 segundo)."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize

    n_meses = len(pers_np)

    # Reconstruir diccionario de parametros para compatibilidad
    p = {}
    param_name_map = {
        "tasa_base_rec": "tasa_base_reclutamiento",
        "sensib_rec_pago": "sensibilidad_reclutamiento_pago",
        "sensib_rec_pers": "sensibilidad_reclutamiento_persecucion",
        "comp_cooptacion": "componente_cooptacion_reclutamiento",
        "tasa_incap_pers": "tasa_incapacitacion_por_persecucion",
        "tasa_letal_pers": "tasa_letalidad_por_persecucion",
        "tasa_des_base": "tasa_desercion_base",
        "sensib_des_pago": "sensibilidad_desercion_pago_bajo",
        "sensib_des_pers": "sensibilidad_desercion_persecucion",
        "prod_ingresos": "productividad_ingresos_por_miembro",
        "salario_min": "salario_minimo_deseado",
        "costos_op": "costos_operativos_unitarios",
        "prop_decomiso": "proporcion_decomiso_caja",
        "prod_homicidios": "productividad_homicidios",
        "tasa_extorsiones": "tasa_extorsiones_por_miembro",
        "tasa_secuestros": "tasa_secuestros_por_miembro",
        "comp_interorg": "competencia_interorganizacional",
        "tr_extorsion": "Tasa_reporte_extorsion",
        "tr_secuestro": "Tasa_reporte_secuestro",
        "tr_homicidio": "Tasa_reporte_homicidio",
        "tasa_narco": "tasa_narcomenudeo_por_miembro",
        "tasa_armas": "tasa_armas_explosivos_por_miembro",
        "tasa_financieros": "tasa_financieros_fiscales_por_miembro",
        "tasa_hidro": "tasa_hidrocarburos_por_miembro",
        "tasa_trafico": "tasa_trafico_personas_por_miembro",
        "tr_narco": "Tasa_reporte_narcomenudeo",
        "tr_armas": "Tasa_reporte_armas_explosivos",
        "tr_financieros": "Tasa_reporte_financieros_fiscales",
        "tr_hidro": "Tasa_reporte_hidrocarburos",
        "tr_trafico": "Tasa_reporte_trafico_personas",
    }
    for short_name, idx in P.items():
        long_name = param_name_map.get(short_name, short_name)
        p[long_name] = float(params_1_np[idx])

    inputs = {"n_meses": n_meses,
              "pers": pers_np.astype(np.float64),
              "dem": dem_np.astype(np.float64)}

    # Importar funciones del original para compatibilidad exacta
    from scipy.special import gammaln as sp_gammaln

    def ode_core(t, state):
        A, K = state
        A = max(A, 1e-9);  K = max(K, 0.0)
        idx  = int(np.clip(round(t) - 1, 0, n_meses - 1))
        pers = float(np.clip(inputs["pers"][idx], 0.0, 1.0))
        dem  = float(np.clip(inputs["dem"][idx],  0.6, 3.0))
        pago = K / A
        if not np.isfinite(pago): pago = 0.0

        tasa_rec = max(p["tasa_base_reclutamiento"]
                       + p["sensibilidad_reclutamiento_pago"] * pago
                       - p["sensibilidad_reclutamiento_persecucion"] * pers
                       + p["componente_cooptacion_reclutamiento"], 0.0)
        flujo_rec = tasa_rec * A
        flujo_inc = p["tasa_incapacitacion_por_persecucion"] * pers * A
        flujo_let = p["tasa_letalidad_por_persecucion"]      * pers * A
        pago_ins  = max(p["salario_minimo_deseado"] - pago, 0.0)
        flujo_des = max((p["tasa_desercion_base"]
                         + p["sensibilidad_desercion_pago_bajo"]   * pago_ins
                         + p["sensibilidad_desercion_persecucion"] * pers) * A, 0.0)

        dA = flujo_rec - flujo_inc - flujo_let - flujo_des
        if not np.isfinite(dA): dA = -0.1 * A
        if A + dA < 0:          dA = -A

        dK = (p["productividad_ingresos_por_miembro"] * dem * A
              - (p["salario_minimo_deseado"] + p["costos_operativos_unitarios"]) * A
              - p["proporcion_decomiso_caja"] * pers * K)
        if not np.isfinite(dK): dK = -0.1 * K
        if K + dK < 0:          dK = -K
        return [dA, dK]

    def simulate(A0, K0):
        sol = solve_ivp(
            fun=ode_core, t_span=(1.0, float(n_meses)),
            y0=[max(A0, 1e3), max(K0, 0.0)],
            t_eval=np.arange(1, n_meses+1, dtype=float),
            method="LSODA", rtol=1e-4, atol=1e-6, max_step=1.0)
        if not sol.success or not np.all(np.isfinite(sol.y)):
            return None
        return sol

    def calc_obs(sol):
        A = np.maximum(sol.y[0], 1e-9)
        K = np.maximum(sol.y[1], 0.0)
        idx  = np.clip(np.round(sol.t).astype(int) - 1, 0, n_meses-1)
        pers = np.clip(inputs["pers"][idx], 0.0, 1.0)
        dem  = np.clip(inputs["dem"][idx],  0.6, 3.0)
        pago = K / A
        mf   = np.clip(0.7 + 0.6*(pago/(p["salario_minimo_deseado"]+1e-9)), 0.5, 1.6)
        comp = p["competencia_interorganizacional"]
        return {
            "homicidios"   : np.clip(p["Tasa_reporte_homicidio"]            * p["productividad_homicidios"]             * A*(pers+comp), 0, None),
            "secuestro"    : np.clip(p["Tasa_reporte_secuestro"]            * p["tasa_secuestros_por_miembro"]           * A*dem,         0, None),
            "extorsion"    : np.clip(p["Tasa_reporte_extorsion"]            * p["tasa_extorsiones_por_miembro"]          * A*dem,         0, None),
            "narcomenudeo" : np.clip(p["Tasa_reporte_narcomenudeo"]         * p["tasa_narcomenudeo_por_miembro"]         * A*dem,         0, None),
            "armas"        : np.clip(p["Tasa_reporte_armas_explosivos"]     * p["tasa_armas_explosivos_por_miembro"]     * A*(pers+comp), 0, None),
            "financieros"  : np.clip(p["Tasa_reporte_financieros_fiscales"] * p["tasa_financieros_fiscales_por_miembro"] * A*mf,          0, None),
            "hidrocarburos": np.clip(p["Tasa_reporte_hidrocarburos"]        * p["tasa_hidrocarburos_por_miembro"]        * A*(dem**0.7),  0, None),
            "trafico"      : np.clip(p["Tasa_reporte_trafico_personas"]     * p["tasa_trafico_personas_por_miembro"]     * A*dem,         0, None),
        }

    def loss_nb_single(obs_pred, obs_real):
        eps = 1e-9
        pairs = [("hom","homicidios"),("sec","secuestro"),("ext","extorsion"),
                 ("nar","narcomenudeo"),("arm","armas"),
                 ("fin","financieros"),("hid","hidrocarburos"),("tra","trafico")]
        total = 0.0
        for wk, vk in pairs:
            mu = np.asarray(obs_pred[vk], dtype=float)
            y  = np.asarray(obs_real[vk], dtype=float)
            mask = np.isfinite(y) & (y >= 0) & np.isfinite(mu)
            if not mask.any():
                continue
            mu_m = np.maximum(mu[mask], eps)
            y_m  = y[mask]
            k    = float(nb_k_dict.get(vk, 50.0))
            k    = max(k, 0.5)
            ll = (sp_gammaln(y_m + k) - sp_gammaln(k) - sp_gammaln(y_m + 1.0)
                  + k * (np.log(k) - np.log(k + mu_m))
                  + y_m * (np.log(mu_m) - np.log(k + mu_m)))
            nll = float(np.mean(-ll))
            total += float(W_LOSS[wk]) * nll
        return float(total) if np.isfinite(total) else 1e12

    def obj(x):
        sol = simulate(x[0], x[1])
        if sol is None: return 1e12
        return loss_nb_single(calc_obs(sol), obs_real_dict)

    res = minimize(obj, [A0_init, K0_init], method="L-BFGS-B",
                   bounds=[(lower[0], upper[0]), (lower[1], upper[1])],
                   options={"maxiter": 200, "ftol": 1e-9})

    if not np.isfinite(res.fun):
        return A0_init, K0_init

    sol = simulate(res.x[0], res.x[1])
    if sol is None:
        return A0_init, K0_init

    return float(res.x[0]), float(res.x[1])


# ============================================================
# SECCION 7 — PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    # --- Ingesta de datos (misma logica que original) ---
    def leer_pestana(sheet):
        df = pd.read_excel(RUTA_EXCEL, sheet_name=sheet, dtype=str)
        df.columns = [c.strip().upper() for c in df.columns]
        df = df[df["ENTIDAD"].notna()]
        df = df[~df["ENTIDAD"].str.strip().isin(["", "EXTRANJERO"])]
        df["ANIO"] = pd.to_numeric(df["AÑO"], errors="coerce").astype("Int64")
        df["ENTIDAD"] = df["ENTIDAD"].apply(normalizar_estado)
        df = df[(df["ANIO"] >= ANIO_INICIO) & (df["ANIO"] <= ANIO_FIN)]
        for m in MESES:
            df[m] = pd.to_numeric(df.get(m, 0), errors="coerce").fillna(0)
        return df

    def agregar(df):
        return df.groupby(["ENTIDAD", "ANIO"])[MESES].sum().reset_index()

    def a_serie_larga(df_agg, var):
        rows = []
        for _, row in df_agg.iterrows():
            for i, mes in enumerate(MESES, 1):
                rows.append({
                    "ENTIDAD": row["ENTIDAD"],
                    "ANIO": int(row["ANIO"]),
                    "MES_NUM": i,
                    "T_MES": (int(row["ANIO"]) - ANIO_INICIO) * 12 + i,
                    var: float(row[mes]),
                })
        return pd.DataFrame(rows)

    print("\nLeyendo datos...")
    # ---- 8 hojas (v9: sin "CONTRA LA SALUD") ----
    sheets_vars = [
        ("HOMICIDIOS", "homicidios"),
        ("SECUESTRO", "secuestro"),
        ("EXTORSIÓN", "extorsion"),
        ("NARCOMENUDEO", "narcomenudeo"),
        ("FINANCIEROS", "financieros"),
        ("HIDROCARBUROS", "hidrocarburos"),
        ("TRAFICO", "trafico"),
        ("ARMAS", "armas"),
    ]

    base_cols = ["ENTIDAD", "ANIO", "MES_NUM", "T_MES"]
    datos_delitos = None
    for sheet, var in sheets_vars:
        tmp = a_serie_larga(agregar(leer_pestana(sheet)), var)
        datos_delitos = tmp if datos_delitos is None else datos_delitos.merge(
            tmp, on=base_cols, how="outer")
    datos_delitos[VARS_DELITO] = datos_delitos[VARS_DELITO].fillna(0)
    datos_delitos = datos_delitos.sort_values(["ENTIDAD", "T_MES"]).reset_index(drop=True)

    cn_raw = pd.read_excel(RUTA_EXCEL, sheet_name="CIFRA NEGRA", dtype=str)
    cn_raw.columns = [c.strip().upper() for c in cn_raw.columns]
    cn_raw = cn_raw[cn_raw["ENTIDAD"].notna()]
    cn_raw["ANIO"] = pd.to_numeric(cn_raw["AÑO"], errors="coerce").astype("Int64")
    cn_raw["ENTIDAD"] = cn_raw["ENTIDAD"].apply(normalizar_estado)
    cn_raw["cn_total"] = pd.to_numeric(cn_raw["TOTAL"], errors="coerce") / 100
    cn_raw["cn_ext"] = pd.to_numeric(cn_raw["EXTORSIÓN"], errors="coerce") / 100
    cn_raw = cn_raw[(cn_raw["ANIO"] >= ANIO_INICIO) & (cn_raw["ANIO"] <= ANIO_FIN)]

    ESTADOS_CANONICOS = sorted(datos_delitos["ENTIDAD"].unique())
    print(f"Estados en datos: {len(ESTADOS_CANONICOS)}")

    # Indice de criminalidad
    # 8 delitos: hom, sec, ext, nar, fin, hid, tra, arm
    W_K = [1.2, 1.1, 1.1, 0.6, 0.8, 0.7, 0.7, 0.9]
    base19 = datos_delitos[datos_delitos["ANIO"] == ANIO_INICIO].copy()
    base19["indice"] = sum(w * base19[v] for w, v in zip(W_K, VARS_DELITO))
    indice_df = base19.groupby("ENTIDAD")["indice"].sum().reset_index()
    indice_df["ratio"] = indice_df["indice"] / indice_df["indice"].mean()
    print("\nIndice de criminalidad relativa por estado:")
    print(indice_df.sort_values("ratio", ascending=False).to_string(index=False))

    # Estados a correr
    if (not ESTADOS_A_CORRER) or any(
            str(e).strip().upper() == "TODOS" for e in ESTADOS_A_CORRER):
        estados_finales = ESTADOS_CANONICOS
    else:
        estados_finales = []
        for e in ESTADOS_A_CORRER:
            en = normalizar_estado(e)
            if en in ESTADOS_CANONICOS:
                estados_finales.append(en)
            else:
                print(f"ADVERTENCIA: '{e}' no encontrado.")

    print(f"\nCorreran {len(estados_finales)} estado(s): {', '.join(estados_finales)}")
    print(f"Escenarios por estado: {N_ESCENARIOS:,}")
    print(f"Grilla (A0 x K0): {GRID_SIZE}x{GRID_SIZE} = {GRID_SIZE**2:,} puntos")
    print(f"Tamano de lote: {BATCH_SIZE:,}")
    print(f"Grid chunk (vmap paralelo): {GRID_CHUNK}")

    # --- Loop principal ---
    todas_series = []
    todos_rangos = []
    tabla_dic_rows = []

    for estado in estados_finales:
        print(f"\n{'='*60}\nESTADO: {estado}\n{'='*60}")

        obs_e = datos_delitos[datos_delitos["ENTIDAD"] == estado].sort_values("T_MES")
        if obs_e.empty:
            print("  Sin datos. Saltando.")
            continue

        n_meses = int(obs_e["T_MES"].max())
        pers_np, dem_np = make_inputs_estado(n_meses)

        row_r = indice_df[indice_df["ENTIDAD"] == estado]
        ratio = float(np.clip(
            row_r["ratio"].values[0] if not row_r.empty else 1.0, 0.1, 5.0))
        lower = np.array([500 * ratio, 5000 * ratio])
        upper = np.array([60000 * ratio, 250000 * ratio])
        print(f"  Indice relativo: {ratio:.3f}")

        cn_e = cn_raw[cn_raw["ENTIDAD"] == estado]
        cn_total = float(cn_e["cn_total"].mean()) if not cn_e.empty else np.nan
        cn_ext   = float(cn_e["cn_ext"].mean())   if not cn_e.empty else np.nan

        # Observados como arrays
        t_idx = obs_e["T_MES"].values - 1
        obs_real_dict = {}
        for v in VARS_DELITO:
            arr = np.zeros(n_meses, dtype=np.float32)
            arr[t_idx] = obs_e[v].values.astype(np.float32)
            obs_real_dict[v] = arr

        # obs_real como (T, 8) para JAX
        obs_real_2d = np.stack(
            [obs_real_dict[v] for v in VARS_DELITO], axis=-1)  # (T, 8)

        nb_k_arr = compute_nb_k(obs_real_dict)

        # Convertir a JAX
        pers_jax     = jnp.array(pers_np)
        dem_jax      = jnp.array(dem_np)
        obs_real_jax = jnp.array(obs_real_2d)
        nb_k_jax     = jnp.array(nb_k_arr)

        # Generar parametros
        print(f"  Generando {N_ESCENARIOS:,} conjuntos de parametros...")
        t_gen = time.time()
        params_np = generate_all_params(N_ESCENARIOS, 1000, cn_total, cn_ext)
        print(f"  Generados en {time.time()-t_gen:.1f}s "
              f"({params_np.nbytes/1e6:.0f} MB)")

        # Busqueda en grilla
        print(f"  Busqueda en grilla {GRID_SIZE}x{GRID_SIZE}...")
        t_grid = time.time()
        best_losses, best_A_means, best_A0, best_K0, best_A_final = \
            run_grid_search(
                params_np, pers_jax, dem_jax, obs_real_jax,
                nb_k_jax, W_ARRAY, lower, upper)
        t_grid_elapsed = time.time() - t_grid

        n_valid = np.sum(best_losses < 1e11)
        print(f"  Convergidos: {n_valid:,}/{N_ESCENARIOS:,}")
        print(f"  Tiempo grilla: {t_grid_elapsed:.1f}s")

        if n_valid == 0:
            print("  ADVERTENCIA: ningun escenario convergio.")
            continue

        # Mejor escenario
        best_idx = np.argmin(best_losses)
        best_loss_val = best_losses[best_idx]
        best_A0_val   = best_A0[best_idx]
        best_K0_val   = best_K0[best_idx]
        print(f"  Mejor escenario: idx={best_idx}, "
              f"loss={best_loss_val:.4f}, "
              f"A0={best_A0_val:,.0f}, K0={best_K0_val:,.0f}")

        # Refinamiento con scipy (solo el mejor, < 1s)
        print("  Refinando mejor escenario con L-BFGS-B...")
        nb_k_dict = {v: float(nb_k_arr[i]) for i, v in enumerate(VARS_DELITO)}
        A0_refined, K0_refined = refine_best(
            params_np[best_idx], obs_real_dict, pers_np, dem_np,
            float(best_A0_val), float(best_K0_val), lower, upper, nb_k_dict)
        print(f"  Refinado: A0={A0_refined:,.0f}, K0={K0_refined:,.0f}")

        # Re-simular el mejor para obtener series completas
        A_series, K_series = simulate_full_single(
            jnp.array(params_np[best_idx]),
            jnp.float32(A0_refined),
            jnp.float32(K0_refined),
            pers_jax, dem_jax)
        A_series_np = np.array(A_series)
        K_series_np = np.array(K_series)

        obs_pred = calc_observables_np(
            A_series_np, K_series_np, params_np[best_idx], pers_np, dem_np)

        # Construir DataFrame de resultados
        rows = []
        for t_mes in range(1, n_meses + 1):
            row = {
                "ENTIDAD": estado,
                "ANIO": ANIO_INICIO + (t_mes - 1) // 12,
                "MES_NUM": ((t_mes - 1) % 12) + 1,
                "T_MES": t_mes,
                "Miembros_activos_crimen": float(A_series_np[t_mes - 1]),
                "Recursos_criminales": float(K_series_np[t_mes - 1]),
                "loss": float(best_loss_val),
            }
            for v in VARS_DELITO:
                row[f"pred_{v}"] = float(obs_pred[v][t_mes - 1])
            rows.append(row)

        serie_df = pd.DataFrame(rows)
        todas_series.append(serie_df)

        # Rangos (percentiles de A_final para escenarios validos)
        valid_mask = best_losses < 1e11
        A_final_valid = best_A_final[valid_mask]          
        todos_rangos.append({
            "ENTIDAD": estado,
            "A_p10": float(np.percentile(A_final_valid, 10)),   
            "A_p50": float(np.percentile(A_final_valid, 50)),   
            "A_p90": float(np.percentile(A_final_valid, 90)),   
            "A_mejor": float(A_series_np[-1]),
            "loss_mejor": float(best_loss_val),
            "n_convergidos": int(n_valid),
        })
        tabla_dic_rows.append(
            serie_df[serie_df["MES_NUM"] == 12][
                ["ENTIDAD", "ANIO", "Miembros_activos_crimen"]].copy()
        )
        print(f"  A_dic2025={float(A_series_np[-1]):,.0f}  loss={best_loss_val:.4f}")

        # ── Grafica: todos los escenarios (submuestra) + mejor ──
        N_PLOT = min(200, n_valid)
        print(f"  Generando grafica de escenarios (submuestra {N_PLOT})...")
        valid_indices = np.where(best_losses < 1e11)[0]
        plot_indices = valid_indices[
            np.linspace(0, len(valid_indices)-1, N_PLOT, dtype=int)]

        # Re-simular submuestra para obtener trayectorias A(t)
        plot_params = jnp.array(params_np[plot_indices])
        plot_A0 = jnp.array(best_A0[plot_indices])
        plot_K0 = jnp.array(best_K0[plot_indices])

        # Batch re-simulation via vmap
        @jit
        def resim_batch(all_params, all_A0, all_K0, pers, dem):
            def single(p1, a0, k0):
                return simulate_full_single(p1, a0, k0, pers, dem)
            return jax.vmap(single)(all_params, all_A0, all_K0)

        A_all_plot, _ = resim_batch(plot_params, plot_A0, plot_K0,
                                     pers_jax, dem_jax)
        A_all_plot_np = np.array(A_all_plot)  # (N_PLOT, T)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker

        x_plot = np.arange(1, n_meses + 1)
        breaks_plot = list(range(1, n_meses + 1, 12))
        labels_plot = [f"Ene\n{ANIO_INICIO + (t-1)//12}" for t in breaks_plot]

        fig, ax = plt.subplots(figsize=(12, 5))
        for i in range(A_all_plot_np.shape[0]):
            ax.plot(x_plot, A_all_plot_np[i, :],
                    color=NAVY, alpha=0.08, linewidth=1.0)
        ax.plot(x_plot, A_series_np, color=GREEN, linewidth=2.8)
        ax.set_title(
            f"Escenarios estimados — {estado}\n"
            f"Escenarios = azul ({N_PLOT} de {n_valid:,}) | Mejor ajuste = verde",
            fontweight="bold", color=NAVY)
        ax.set_xlabel("Meses", color=NAVY)
        ax.set_ylabel("Miembros activos en organizaciones criminales", color=NAVY)
        ax.set_xticks(breaks_plot)
        ax.set_xticklabels(labels_plot)
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda y, _: f"{y:,.0f}"))
        fig.tight_layout()
        outname = f"resultados/graf_escenarios_vs_mejor_{estado.replace(' ', '_')}.png"
        fig.savefig(outname, dpi=200)
        plt.close(fig)
        print(f"  {outname}")

    # --- Resultados ---
    if not todas_series:
        print("\nNo hay resultados para mostrar.")
    else:
        df_series = pd.concat(todas_series, ignore_index=True)
        df_rangos = pd.DataFrame(todos_rangos)
        df_dic = pd.concat(tabla_dic_rows, ignore_index=True)
        df_dic_wide = (
            df_dic.pivot(index="ENTIDAD", columns="ANIO",
                         values="Miembros_activos_crimen")
                 .rename(columns=lambda c: f"Dic_{c}")
                 .reset_index()
        )

        print("\n" + "="*60)
        print("TABLA: Miembros activos al cierre de cada anio")
        print("="*60)
        print(df_dic_wide.to_string(index=False))

        print("\n" + "="*60)
        print(f"RANGO DE ESTIMACIONES ({N_ESCENARIOS:,} escenarios)")
        print("="*60)
        print(df_rangos.to_string(index=False))

        df_series.to_csv("resultados/resultados_mensuales_estados.csv",
                         index=False, encoding="utf-8-sig")
        df_dic_wide.to_csv("resultados/tabla_diciembre_estados.csv",
                           index=False, encoding="utf-8-sig")
        df_rangos.to_csv("resultados/rangos_escenarios_estados.csv",
                         index=False, encoding="utf-8-sig")

        # ── Graficas ──
        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.color": GREY_LT})

        n_max    = int(df_series["T_MES"].max())
        breaks_t = list(range(1, n_max+1, 12))
        labels_t = [f"Ene\n{y}" for y in range(ANIO_INICIO, ANIO_FIN+1)]
        colores  = [GREEN, NAVY, "#E57373", "#FFB300", "#7E57C2", "#26C6DA"]

        # Serie mensual
        fig, ax = plt.subplots(figsize=(12, 5))
        for i, df in enumerate(todas_series):
            ax.plot(df["T_MES"], df["Miembros_activos_crimen"],
                    color=colores[i % len(colores)], linewidth=1.8,
                    label=df["ENTIDAD"].iloc[0])
        ax.set_xticks(breaks_t)
        ax.set_xticklabels(labels_t[:len(breaks_t)])
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.set_title("Estimacion mensual de miembros activos en crimen organizado",
                      fontweight="bold", color=NAVY)
        ax.set_ylabel("Miembros activos", color=NAVY)
        ax.legend(loc="upper left", framealpha=0.7)
        fig.tight_layout()
        fig.savefig("resultados/graf_serie_mensual.png", dpi=300)
        plt.close(fig)

        # Cierre anual
        anios_u = sorted(df_dic["ANIO"].unique())
        fig, ax = plt.subplots(figsize=(12, 5))
        n_est = len(estados_finales)
        bar_w = 0.8 / max(n_est, 1)
        for i, est in enumerate(estados_finales):
            sub  = df_dic[df_dic["ENTIDAD"] == est]
            xs   = [j + (i - n_est/2 + 0.5) * bar_w for j in range(len(anios_u))]
            vals = [float(sub[sub["ANIO"] == a]["Miembros_activos_crimen"].values[0])
                    if len(sub[sub["ANIO"] == a]) > 0 else 0 for a in anios_u]
            ax.bar(xs, vals, width=bar_w*0.9,
                   color=colores[i % len(colores)], label=est, alpha=0.85)
        ax.set_xticks(range(len(anios_u)))
        ax.set_xticklabels([str(a) for a in anios_u])
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.set_title("Miembros activos al cierre de cada anio (diciembre)",
                      fontweight="bold", color=NAVY)
        ax.legend(loc="upper left", framealpha=0.7)
        fig.tight_layout()
        fig.savefig("resultados/graf_cierre_anual.png", dpi=300)
        plt.close(fig)

        # Obs vs Pred
        n_del   = len(VARS_DELITO)
        n_est_g = len(todas_series)
        fig, axes = plt.subplots(n_del, max(n_est_g, 1),
                                  figsize=(5*max(n_est_g, 1), 3*n_del))
        if n_est_g == 1:
            axes = axes.reshape(-1, 1)
        for j, df in enumerate(todas_series):
            est   = df["ENTIDAD"].iloc[0]
            obs_e = datos_delitos[datos_delitos["ENTIDAD"] == est]
            for i, v in enumerate(VARS_DELITO):
                ax    = axes[i, j]
                obs_m = obs_e.set_index("T_MES")[v].reindex(
                    range(1, n_max+1), fill_value=0)
                ax.bar(obs_m.index, obs_m.values,
                       color=NAVY, alpha=0.7, width=0.8)
                ax.plot(df["T_MES"], df[f"pred_{v}"],
                        color=GREEN, linewidth=1.2)
                ax.set_title(f"{est} — {v}", fontsize=8, color=NAVY)
                ax.set_xticks(breaks_t)
                ax.set_xticklabels(labels_t[:len(breaks_t)], fontsize=6)
                ax.yaxis.set_major_formatter(
                    mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        fig.suptitle("Observado vs Predicho", fontweight="bold", color=NAVY)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig("resultados/graf_obs_vs_pred.png", dpi=150)
        plt.close(fig)

        print("\n===== LISTO =====")
        for f in ["resultados_mensuales_estados.csv",
                  "tabla_diciembre_estados.csv",
                  "rangos_escenarios_estados.csv",
                  "graf_serie_mensual.png",
                  "graf_cierre_anual.png",
                  "graf_obs_vs_pred.png"]:
            print(f"  {f}")
