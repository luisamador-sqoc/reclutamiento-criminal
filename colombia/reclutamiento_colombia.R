# ======================================================================
# Calibra el modelo con datos anuales y mensuales de Colombia y genera las gráficas de miembros estimados.
#
# Entradas: ninguna
# Salidas: resultados/vf_bandas_miembros.png, resultados/vf_hist_miembros.png, resultados/vf_monthly_obs_vs_pred_1.png, resultados/vf_monthly_obs_vs_pred_2.png, resultados/vf_obs_vs_pred.png, resultados/vf_spaghetti_miembros.png
# Paquetes: deSolve, dplyr, ggplot2, scales, tibble, tidyr
# Nota: Autoría: Luis Amador y Valentina Carbonell, LAB-CO. Instala los paquetes que falten.
# Ejecutar desde la carpeta principal del repositorio.
# ======================================================================

# ============================================================
# Estimación del reclutamiento delictivo mediante dinámica de sistemas
# Autoría: Luis Amador y Valentina Carbonell, LAB-CO
# ============================================================

# ----------------------------
# 0) Paquetes
# ----------------------------
req <- c("deSolve", "ggplot2", "dplyr", "tidyr", "scales", "tibble")
to_install <- req[!sapply(req, requireNamespace, quietly = TRUE)]
if (length(to_install)) install.packages(to_install)
library(deSolve); library(ggplot2); library(dplyr)
library(tidyr); library(scales); library(tibble)

# ============================================================
# GLOSARIO rápido
# Miembros_activos_crimen(t): stock operativo (personas)
# Recursos_criminales(t): caja/recursos ilícitos
# Persecucion_delictiva(t): esfuerzo estatal (0–1)
# Demanda_ilicita(t): impulso de mercado (>=0)
# Pago_por_persona: K/A (proxy de atracción/retención)
# Flujos sobre personas: Flujo_reclutamiento / Flujo_incapacitacion / 
# Flujo_letalidad / Flujo_desercion
# Delitos verdaderos: ... + federales (salud, narcomenudeo, armas/expl., fin/fisc,
# hidrocarburos, tráfico personas)
# Tasas de reporte (cifra negra inversa)
# ============================================================

# ----------------------------
# 1) Observables en totales anuales 
# ----------------------------
obs <- list(
  # Delitos
  homicidios        = 43132,
  secuestro         = 487,
  extorsion         = 10240,
  salud_delitos              = 7828,
  narcomenudeo_delitos       = 560,
  armas_explosivos_delitos   = 14845,
  financieros_fiscales       = 4115,
  robo_hidrocarburos         = 6715,
  trafico_personas           = 749,
  # Otras variasbles de salida
  detenidos_alto_impacto = 6745,
  decomisos_drogas_kg    = 61100, 
  armas_aseguradas       = 3023,
  dinero_asegurado_MDD   = 6.02  )

# ----------------------------
# 1b) Observables mensuales (puedes dejar NA)
# ----------------------------
obs_ts <- tibble(
  month = 1:12,
  # Delitos
  homicidios      = c(3425, 3309, 3645, 3747, 4019, 3755, 3597, 3469, 3547, 3616, 3515, 3488),
  secuestro       = c(40, 35, 31, 45, 52, 42, 40, 44, 28, 35, 54, 41),
  extorsion       = c(851, 875, 801, 936, 874, 812, 818, 855, 853, 895, 880, 790),
  delitos_salud            = c(479, 554, 507, 519, 585, 487, 524, 575, 474, 586, 521, 469),
  narcomenudeo             = c(30, 38, 47, 38, 45, 50, 73, 43, 39, 40, 52, 65),
  armas_explosivos         = c(1225, 1270, 1209, 1222, 1340, 1190, 1219, 1195, 1141, 1290, 1288, 1256),
  financieros_fiscales_m   = c(351, 382, 344, 312, 378, 373, 348, 331, 342, 366, 293, 295),
  robo_hidrocarburos_m     = c(663, 622, 440, 626, 510, 520, 567, 543, 466, 579, 536, 643),
  trafico_personas_m       = c(76, 101, 69, 82, 74, 70, 56, 46, 41, 48, 50, 36),
  # Otras variasbles de salida
  detenidos_alto_impacto   = c(1243, 1279, 1216, 1227, 1349, 1198, 1230, 1211, 1157, 1303, 1299, 1264),
  decomisos_drogas_kg      = c(2159, 5340, 7205, 5899, 4500, 3356, 4700, 6150, 5991, 4800, 5900, 5100),
  armas_aseguradas         = c(190, 265, 338, 210, 275, 160, 305, 252, 198, 410, 215, 205),
  dinero_asegurado_MDD     = c(0.902, 1.1, 0.802, 0.502, 0.52, 0.341, 0.402, 0.302, 0.332, 0.222, 0.45, 0.145))

# ----------------------------
# 2) Entradas exógenas con oscilación por defecto
# ----------------------------
make_inputs_2024 <- function(Persecucion_series = NULL, Demanda_series = NULL, 
                             oscillate = TRUE) {
  meses <- 1:12
  if (is.null(Persecucion_series) && oscillate) {
    phi1 <- pi/6; phi2 <- -pi/8
    Persecucion_series <- 0.45 +
      0.15*sin(2*pi*(meses/12) + phi1) +
      0.05*sin(4*pi*(meses/12) + phi2) +
      c(0,0.03,0,-0.02,0,0.02,0,-0.03,0,0.02,0,-0.01)
    Persecucion_series <- pmax(pmin(Persecucion_series, 1.0), 0.0)
  }
  if (is.null(Demanda_series) && oscillate) {
    Demanda_series <- 1.00 +
      0.25*sin(2*pi*(meses/12) - pi/4) +
      0.05*cos(2*pi*(meses/12)) +
      seq(-0.05, 0.05, length.out = 12)
    Demanda_series <- pmax(pmin(Demanda_series, 1.5), 0.6)
  }
  if (is.null(Persecucion_series)) Persecucion_series <- rep(0.45, 12)
  if (is.null(Demanda_series))     Demanda_series     <- rep(1.00, 12)
  
  list(
    months = meses,
    Funcion_Persecucion_delictiva = approxfun(meses, Persecucion_series, rule = 2),
    Funcion_Demanda_ilicita       = approxfun(meses, Demanda_series,     rule = 2),
    Serie_Persecucion_delictiva   = Persecucion_series,
    Serie_Demanda_ilicita         = Demanda_series
  )
}

# ----------------------------
# 3) Núcleo del modelo (ODE)
# ----------------------------
ode_core <- function(t, state, p) {
  with(as.list(c(state, p)), {
    
    # Exógenas en t
    Persecucion_delictiva <- Funcion_Persecucion_delictiva(t); if (!is.finite(Persecucion_delictiva)) Persecucion_delictiva <- 0.45
    Persecucion_delictiva <- max(min(Persecucion_delictiva, 1), 0)
    Demanda_ilicita <- Funcion_Demanda_ilicita(t); if (!is.finite(Demanda_ilicita)) Demanda_ilicita <- 1.00
    Demanda_ilicita <- max(min(Demanda_ilicita, 3), 0)
    
    # Estados
    Miembros_activos_crimen <- if (is.finite(state["Miembros_activos_crimen"])) state["Miembros_activos_crimen"] else 1e-9
    Miembros_activos_crimen <- max(Miembros_activos_crimen, 1e-9)
    Recursos_criminales <- if (is.finite(state["Recursos_criminales"])) state["Recursos_criminales"] else 0
    Recursos_criminales <- max(Recursos_criminales, 0)
    
    Pago_por_persona <- Recursos_criminales / Miembros_activos_crimen
    if (!is.finite(Pago_por_persona)) Pago_por_persona <- 0
    
    # modulador financiero por K/A (acotado)
    mult_fin <- pmin(pmax(0.7 + 0.6 * (Pago_por_persona / (salario_minimo_deseado + 1e-9)), 0.5), 1.6)
    
    # Reclutamiento (↑ pago, ↓ persecución)
    Tasa_reclutamiento <- tasa_base_reclutamiento +
      sensibilidad_reclutamiento_pago * Pago_por_persona -
      sensibilidad_reclutamiento_persecucion * Persecucion_delictiva +
      componente_cooptacion_reclutamiento
    if (!is.finite(Tasa_reclutamiento) || Tasa_reclutamiento < 0) Tasa_reclutamiento <- 0
    Flujo_reclutamiento <- Tasa_reclutamiento * Miembros_activos_crimen
    
    # Salidas
    Flujo_incapacitacion <- tasa_incapacitacion_por_persecucion * Persecucion_delictiva * Miembros_activos_crimen
    Flujo_letalidad      <- tasa_letalidad_por_persecucion      * Persecucion_delictiva * Miembros_activos_crimen
    pago_insuficiente    <- max(salario_minimo_deseado - Pago_por_persona, 0)
    Flujo_desercion      <- (tasa_desercion_base + sensibilidad_desercion_pago_bajo * pago_insuficiente +
                               sensibilidad_desercion_persecucion * Persecucion_delictiva) * Miembros_activos_crimen
    Flujo_desercion <- max(Flujo_desercion, 0)
    
    dMiembros <- Flujo_reclutamiento - Flujo_incapacitacion - Flujo_letalidad - Flujo_desercion
    if (!is.finite(dMiembros)) dMiembros <- -0.1 * Miembros_activos_crimen
    if (Miembros_activos_crimen + dMiembros < 0) dMiembros <- -Miembros_activos_crimen
    
    # Caja/recursos
    Ingresos_ilicitos <- productividad_ingresos_por_miembro * Demanda_ilicita * Miembros_activos_crimen
    Costos_operativos <- (salario_minimo_deseado + costos_operativos_unitarios) * Miembros_activos_crimen
    Decomiso_de_caja  <- proporcion_decomiso_caja * Persecucion_delictiva * Recursos_criminales
    dRecursos <- Ingresos_ilicitos - Costos_operativos - Decomiso_de_caja
    if (!is.finite(dRecursos)) dRecursos <- -0.1 * Recursos_criminales
    if (Recursos_criminales + dRecursos < 0) dRecursos <- -Recursos_criminales
    
    # ----------------------------
    # Delitos verdaderos (existentes)
    # ----------------------------
    Delitos_extorsion_verdaderos <- tasa_extorsiones_por_miembro * Miembros_activos_crimen * Demanda_ilicita
    Delitos_secuestro_verdaderos <- tasa_secuestros_por_miembro  * Miembros_activos_crimen * Demanda_ilicita
    Delitos_homicidio_verdaderos <- productividad_homicidios     * Miembros_activos_crimen *
      (Persecucion_delictiva + competencia_interorganizacional)
    Delitos_salud_verdaderos            <- tasa_salud_por_miembro              * Miembros_activos_crimen * Demanda_ilicita
    Delitos_narcomenudeo_verdaderos     <- tasa_narcomenudeo_por_miembro       * Miembros_activos_crimen * Demanda_ilicita
    Delitos_armas_explosivos_verdaderos <- tasa_armas_explosivos_por_miembro   * Miembros_activos_crimen * (Persecucion_delictiva + competencia_interorganizacional)
    Delitos_fin_fisc_verdaderos       <- tasa_financieros_fiscales_por_miembro * Miembros_activos_crimen * mult_fin
    Delitos_hidrocarburos_verdaderos    <- tasa_hidrocarburos_por_miembro      * Miembros_activos_crimen * (Demanda_ilicita^0.7)
    Delitos_trafico_verdaderos          <- tasa_trafico_personas_por_miembro   * Miembros_activos_crimen * Demanda_ilicita
    
    # Tasas de reporte (acotadas)
    Tasa_reporte_extorsion <- max(min(Tasa_reporte_extorsion, 1), 0)
    Tasa_reporte_secuestro <- max(min(Tasa_reporte_secuestro, 1), 0)
    Tasa_reporte_homicidio <- max(min(Tasa_reporte_homicidio, 1), 0)
    Tasa_reporte_salud              <- max(min(Tasa_reporte_salud, 1), 0)
    Tasa_reporte_narcomenudeo       <- max(min(Tasa_reporte_narcomenudeo, 1), 0)
    Tasa_reporte_armas_explosivos   <- max(min(Tasa_reporte_armas_explosivos, 1), 0)
    Tasa_reporte_financieros_fiscales <- max(min(Tasa_reporte_financieros_fiscales, 1), 0)
    Tasa_reporte_hidrocarburos      <- max(min(Tasa_reporte_hidrocarburos, 1), 0)
    Tasa_reporte_trafico_personas   <- max(min(Tasa_reporte_trafico_personas, 1), 0)
    
    # Observables
    Extorsion_observada <- Tasa_reporte_extorsion * Delitos_extorsion_verdaderos
    Secuestro_observado <- Tasa_reporte_secuestro * Delitos_secuestro_verdaderos
    Homicidio_observado <- Tasa_reporte_homicidio * Delitos_homicidio_verdaderos
    Salud_observado              <- Tasa_reporte_salud              * Delitos_salud_verdaderos
    Narcomenudeo_observado       <- Tasa_reporte_narcomenudeo       * Delitos_narcomenudeo_verdaderos
    Armas_explosivos_observado   <- Tasa_reporte_armas_explosivos   * Delitos_armas_explosivos_verdaderos
    Financieros_fiscales_observado <- Tasa_reporte_financieros_fiscales * Delitos_fin_fisc_verdaderos
    Hidrocarburos_observado      <- Tasa_reporte_hidrocarburos      * Delitos_hidrocarburos_verdaderos
    Trafico_personas_observado   <- Tasa_reporte_trafico_personas   * Delitos_trafico_verdaderos
    
    # Detenidos / aseguramientos
    Detenidos_observados     <- factor_mapeo_detenidos  * Flujo_incapacitacion
    Decomisos_droga_kg       <- factor_mapeo_droga_kg   * Persecucion_delictiva * Recursos_criminales
    Armas_aseguradas         <- factor_mapeo_armas      * Persecucion_delictiva * Recursos_criminales
    Dinero_asegurado_unidades<- factor_mapeo_dinero     * Persecucion_delictiva * Recursos_criminales
    
    # Limpieza de no-finitos
    fix_nf <- function(x) ifelse(is.finite(x), x, 0)
    Flujo_reclutamiento <- fix_nf(Flujo_reclutamiento)
    Flujo_incapacitacion<- fix_nf(Flujo_incapacitacion)
    Flujo_letalidad     <- fix_nf(Flujo_letalidad)
    Flujo_desercion     <- fix_nf(Flujo_desercion)
    Extorsion_observada <- fix_nf(Extorsion_observada)
    Secuestro_observado <- fix_nf(Secuestro_observado)
    Homicidio_observado <- fix_nf(Homicidio_observado)
    Salud_observado     <- fix_nf(Salud_observado)
    Narcomenudeo_observado <- fix_nf(Narcomenudeo_observado)
    Armas_explosivos_observado <- fix_nf(Armas_explosivos_observado)
    Financieros_fiscales_observado <- fix_nf(Financieros_fiscales_observado)
    Hidrocarburos_observado <- fix_nf(Hidrocarburos_observado)
    Trafico_personas_observado <- fix_nf(Trafico_personas_observado)
    Detenidos_observados<- fix_nf(Detenidos_observados)
    Decomisos_droga_kg  <- fix_nf(Decomisos_droga_kg)
    Armas_aseguradas    <- fix_nf(Armas_aseguradas)
    Dinero_asegurado_unidades <- fix_nf(Dinero_asegurado_unidades)
    Pago_por_persona    <- fix_nf(Pago_por_persona)
    
    list(
      c(dMiembros, dRecursos),
      c(Persecucion_delictiva = Persecucion_delictiva,
        Demanda_ilicita = Demanda_ilicita,
        Pago_por_persona = Pago_por_persona,
        Flujo_reclutamiento = Flujo_reclutamiento,
        Flujo_incapacitacion = Flujo_incapacitacion,
        Flujo_letalidad = Flujo_letalidad,
        Flujo_desercion = Flujo_desercion,
        Delitos_extorsion_verdaderos = Delitos_extorsion_verdaderos,
        Delitos_secuestro_verdaderos = Delitos_secuestro_verdaderos,
        Delitos_homicidio_verdaderos = Delitos_homicidio_verdaderos,
        Extorsion_observada = Extorsion_observada,
        Secuestro_observado = Secuestro_observado,
        Homicidio_observado = Homicidio_observado,
        Salud_observado = Salud_observado,
        Narcomenudeo_observado = Narcomenudeo_observado,
        Armas_explosivos_observado = Armas_explosivos_observado,
        Financieros_fiscales_observado = Financieros_fiscales_observado,
        Hidrocarburos_observado = Hidrocarburos_observado,
        Trafico_personas_observado = Trafico_personas_observado,
        
        Detenidos_observados = Detenidos_observados,
        Decomisos_droga_kg = Decomisos_droga_kg,
        Armas_aseguradas = Armas_aseguradas,
        Dinero_asegurado_unidades = Dinero_asegurado_unidades)
    )
  })
}

# ----------------------------
# 4) Priors (rangos para escenarios)
# ----------------------------
draw_params <- function(inputs) {
  list(
    # --- Reclutamiento / salidas ---
    tasa_base_reclutamiento                = runif(1, 0.010, 0.020),
    sensibilidad_reclutamiento_pago        = runif(1, 0.001, 0.010),
    sensibilidad_reclutamiento_persecucion = runif(1, 0.010, 0.020),
    componente_cooptacion_reclutamiento    = runif(1, 0.000, 0.003),
    
    # --- Persecución / deserción ---
    tasa_incapacitacion_por_persecucion    = runif(1, 0.003, 0.007),
    tasa_letalidad_por_persecucion         = runif(1, 0.0006, 0.0015),
    tasa_desercion_base                    = runif(1, 0.003, 0.009),
    sensibilidad_desercion_pago_bajo       = runif(1, 0.020, 0.080),
    sensibilidad_desercion_persecucion     = runif(1, 0.006, 0.012),
    
    # --- Economía ilícita ---
    productividad_ingresos_por_miembro     = runif(1, 0.20, 0.60),
    salario_minimo_deseado                 = runif(1, 0.30, 0.60),
    costos_operativos_unitarios            = runif(1, 0.15, 0.35),
    proporcion_decomiso_caja               = runif(1, 0.03, 0.10),
    
    # --- Delitos verdaderos (locales) ---
    productividad_homicidios               = runif(1, 0.009, 0.050),
    tasa_extorsiones_por_miembro           = runif(1, 0.003, 0.018),
    tasa_secuestros_por_miembro            = runif(1, 0.00006, 0.00035),
    competencia_interorganizacional        = runif(1, 0.08, 0.16),
    
    # --- Reporte (locales) ---
    Tasa_reporte_extorsion                 = runif(1, 0.30, 0.45),
    Tasa_reporte_secuestro                 = runif(1, 0.75, 0.90),
    Tasa_reporte_homicidio                 = runif(1, 0.92, 0.97),
    
    # --- Mapeos a aseguramientos ---
    factor_mapeo_detenidos                 = runif(1, 0.8, 1.3),
    factor_mapeo_droga_kg                  = runif(1, 0.014, 0.075),
    factor_mapeo_armas                     = runif(1, 0.0007, 0.0038),
    factor_mapeo_dinero                    = runif(1, 1.0, 8.0),
    
    # --- Federales: tasas por miembro / mes ---
    tasa_salud_por_miembro                 = runif(1, 0.0020, 0.0045),
    tasa_narcomenudeo_por_miembro          = runif(1, 0.00012, 0.00030),
    tasa_armas_explosivos_por_miembro      = runif(1, 0.0030, 0.0075),
    tasa_financieros_fiscales_por_miembro  = runif(1, 0.0008, 0.0022),
    tasa_hidrocarburos_por_miembro         = runif(1, 0.0015, 0.0035),
    tasa_trafico_personas_por_miembro      = runif(1, 0.00018, 0.00048),
    
    # --- Federales: tasas de reporte ---
    Tasa_reporte_salud                     = runif(1, 0.70, 0.90),
    Tasa_reporte_narcomenudeo              = runif(1, 0.80, 0.95),
    Tasa_reporte_armas_explosivos          = runif(1, 0.85, 0.95),
    Tasa_reporte_financieros_fiscales      = runif(1, 0.80, 0.95),
    Tasa_reporte_hidrocarburos             = runif(1, 0.70, 0.90),
    Tasa_reporte_trafico_personas          = runif(1, 0.60, 0.85),
    
    # --- Funciones exógenas ---
    Funcion_Persecucion_delictiva = inputs$Funcion_Persecucion_delictiva,
    Funcion_Demanda_ilicita       = inputs$Funcion_Demanda_ilicita
  )
}

# ----------------------------
# 5) Utilidades de simulación/calibración
# ----------------------------
simulate_2024 <- function(A0, K0, p, inputs) {
  tiempos <- seq(1, 12, by = 1)
  y0 <- c(Miembros_activos_crimen = max(A0, 1e3),
          Recursos_criminales     = max(K0, 0))
  out <- try(
    ode(y = y0, times = tiempos,
        func = function(t, y, parms) ode_core(t, y, c(parms, inputs)),
        parms = p, method = "lsoda"),
    silent = TRUE
  )
  if (inherits(out, "try-error")) return(NA)
  if (any(!is.finite(as.numeric(out)))) return(NA)
  as.data.frame(out)
}

annual_totals <- function(sim_df) {
  if (is.null(sim_df) || is.na(sim_df)[1]) return(NULL)
  sim_df %>%
    summarise(
      homicidio_observado_total = sum(Homicidio_observado, na.rm = TRUE),
      secuestro_observado_total = sum(Secuestro_observado, na.rm = TRUE),
      extorsion_observada_total = sum(Extorsion_observada, na.rm = TRUE),
      salud_observado_total            = sum(Salud_observado, na.rm = TRUE),
      narcomenudeo_observado_total     = sum(Narcomenudeo_observado, na.rm = TRUE),
      armas_explosivos_observado_total = sum(Armas_explosivos_observado, na.rm = TRUE),
      fin_fisc_observado_total         = sum(Financieros_fiscales_observado, na.rm = TRUE),
      hidrocarburos_observado_total    = sum(Hidrocarburos_observado, na.rm = TRUE),
      trafico_personas_observado_total = sum(Trafico_personas_observado, na.rm = TRUE),
      
      detenidos_observados_total= sum(Detenidos_observados, na.rm = TRUE),
      decomisos_droga_kg_total  = sum(Decomisos_droga_kg, na.rm = TRUE),
      armas_aseguradas_total    = sum(Armas_aseguradas,    na.rm = TRUE),
      dinero_mdd_total          = sum(Dinero_asegurado_unidades, na.rm = TRUE) / 1e6
    ) %>% as.list()
}

# Pérdida mensual (si hay obs_ts con datos)
monthly_loss <- function(sim_df, obs_ts) {
  if (is.null(obs_ts) || nrow(obs_ts) != 12) return(0)
  if (!any(rowSums(!is.na(obs_ts[,-1])) > 0)) return(0)
  
  df_pred <- sim_df %>%
    transmute(
      month = as.integer(time),
      homicidio_observado_total        = Homicidio_observado,
      secuestro_observado_total        = Secuestro_observado,
      extorsion_observada_total        = Extorsion_observada, 
      salud_observado_total            = Salud_observado,
      narcomenudeo_observado_total     = Narcomenudeo_observado,
      armas_explosivos_observado_total = Armas_explosivos_observado,
      fin_fisc_observado_total         = Financieros_fiscales_observado,
      hidrocarburos_observado_total    = Hidrocarburos_observado,
      trafico_personas_observado_total = Trafico_personas_observado,
      
      detenidos_observados_total= Detenidos_observados,
      decomisos_droga_kg_total  = Decomisos_droga_kg,
      armas_aseguradas_total    = Armas_aseguradas,
      dinero_mdd_total          = Dinero_asegurado_unidades / 1e6
    )
  
  df <- left_join(
    df_pred,
    obs_ts %>%
      rename(
        homicidio_observado_total        = homicidios,
        secuestro_observado_total        = secuestro,
        extorsion_observada_total        = extorsion,
        salud_observado_total            = delitos_salud,
        narcomenudeo_observado_total     = narcomenudeo,
        armas_explosivos_observado_total = armas_explosivos,
        fin_fisc_observado_total         = financieros_fiscales_m,
        hidrocarburos_observado_total    = robo_hidrocarburos_m,
        trafico_personas_observado_total = trafico_personas_m,
        
        detenidos_observados_total= detenidos_alto_impacto,
        decomisos_droga_kg_total  = decomisos_drogas_kg,
        armas_aseguradas_total    = armas_aseguradas,
        dinero_mdd_total          = dinero_asegurado_MDD
      ),
    by = "month"
  )
  
  add <- function(p, o) ifelse(is.finite(o), ((p - o)^2) / (max(o,1e-9))^2, 0)
  pen_zero <- function(p, o, floor) ifelse(is.finite(o) & o>0 & p < floor, 10 * ((floor - p)/floor)^2, 0)
  
  floors <- list(ext=1, kid=1, drug=1, arms=1, salud=1, narco=1, armexp=1, finfisc=1, hidro=1, traf=1)
  w <- c(hom=1.2, kid=1.1, ext=1.1, salud=0.9, narco=0.6, armexp=0.9, finfisc=0.8, hidro=0.7, traf=0.7,
         det=0.7, drug=1.2, arms=0.9, money=0.3)
  
  val <- 0
  val <- val + w["hom"]   * sum(add(df$homicidio_observado_total.x, df$homicidio_observado_total.y), na.rm=TRUE)
  val <- val + w["kid"]   * sum(add(df$secuestro_observado_total.x, df$secuestro_observado_total.y) +
                                  pen_zero(df$secuestro_observado_total.x, df$secuestro_observado_total.y, floors$kid), na.rm=TRUE)
  val <- val + w["ext"]   * sum(add(df$extorsion_observada_total.x, df$extorsion_observada_total.y) +
                                  pen_zero(df$extorsion_observada_total.x, df$extorsion_observada_total.y, floors$ext), na.rm=TRUE)
  val <- val + w["salud"] * sum(add(df$salud_observado_total.x, df$salud_observado_total.y) +
                                  pen_zero(df$salud_observado_total.x, df$salud_observado_total.y, floors$salud), na.rm=TRUE)
  val <- val + w["narco"] * sum(add(df$narcomenudeo_observado_total.x, df$narcomenudeo_observado_total.y) +
                                  pen_zero(df$narcomenudeo_observado_total.x, df$narcomenudeo_observado_total.y, floors$narco), na.rm=TRUE)
  val <- val + w["armexp"]* sum(add(df$armas_explosivos_observado_total.x, df$armas_explosivos_observado_total.y) +
                                  pen_zero(df$armas_explosivos_observado_total.x, df$armas_explosivos_observado_total.y, floors$armexp), na.rm=TRUE)
  val <- val + w["finfisc"]*sum(add(df$fin_fisc_observado_total.x, df$fin_fisc_observado_total.y) +
                                  pen_zero(df$fin_fisc_observado_total.x, df$fin_fisc_observado_total.y, floors$finfisc), na.rm=TRUE)
  val <- val + w["hidro"] * sum(add(df$hidrocarburos_observado_total.x, df$hidrocarburos_observado_total.y) +
                                  pen_zero(df$hidrocarburos_observado_total.x, df$hidrocarburos_observado_total.y, floors$hidro), na.rm=TRUE)
  val <- val + w["traf"]  * sum(add(df$trafico_personas_observado_total.x, df$trafico_personas_observado_total.y) +
                                  pen_zero(df$trafico_personas_observado_total.x, df$trafico_personas_observado_total.y, floors$traf), na.rm=TRUE)
  
  val <- val + w["det"]   * sum(add(df$detenidos_observados_total.x, df$detenidos_observados_total.y), na.rm = TRUE)
  val <- val + w["drug"]  * sum(add(df$decomisos_droga_kg_total.x, df$decomisos_droga_kg_total.y) +
                                  pen_zero(df$decomisos_droga_kg_total.x, df$decomisos_droga_kg_total.y, floors$drug), na.rm = TRUE)
  val <- val + w["arms"]  * sum(add(df$armas_aseguradas_total.x, df$armas_aseguradas_total.y) +
                                  pen_zero(df$armas_aseguradas_total.x, df$armas_aseguradas_total.y, floors$arms), na.rm = TRUE)
  val <- val + w["money"] * sum(add(df$dinero_mdd_total.x, df$dinero_mdd_total.y), na.rm = TRUE)
  
  if (!is.finite(val)) 1e12 else val
}

# Wrapper de pérdida (mensual si hay series, si no anual)
loss_SSE_scaled <- function(pred_annual, obs_annual, sim_df = NULL, obs_ts = NULL) {
  if (!is.null(obs_ts) && is.data.frame(obs_ts) && any(rowSums(!is.na(obs_ts[,-1]))>0) && !is.null(sim_df)) {
    return(monthly_loss(sim_df, obs_ts))
  }
  if (is.null(pred_annual)) return(1e12)
  add <- function(p, o) if (is.finite(o)) ((p - o)^2 / (max(o,1e-9))^2) else 0
  w <- c(hom=1.2, kid=1.1, ext=1.1, salud=0.9, narco=0.6, armexp=0.9, finfisc=0.8, hidro=0.7, traf=0.7,
         det=0.7, drug=1.2, arms=0.9, money=0.3)
  val <- 0
  val <- val + w["hom"]   * add(pred_annual$homicidio_observado_total, obs_annual$homicidios)
  val <- val + w["kid"]   * add(pred_annual$secuestro_observado_total, obs_annual$secuestro)
  val <- val + w["ext"]   * add(pred_annual$extorsion_observada_total, obs_annual$extorsion)
  val <- val + w["salud"] * add(pred_annual$salud_observado_total,     obs_annual$salud_delitos)
  val <- val + w["narco"] * add(pred_annual$narcomenudeo_observado_total, obs_annual$narcomenudeo_delitos)
  val <- val + w["armexp"]* add(pred_annual$armas_explosivos_observado_total, obs_annual$armas_explosivos_delitos)
  val <- val + w["finfisc"]*add(pred_annual$fin_fisc_observado_total,     obs_annual$financieros_fiscales)
  val <- val + w["hidro"] * add(pred_annual$hidrocarburos_observado_total,obs_annual$robo_hidrocarburos)
  val <- val + w["traf"]  * add(pred_annual$trafico_personas_observado_total, obs_annual$trafico_personas)

  val <- val + w["det"]   * add(pred_annual$detenidos_observados_total, obs_annual$detenidos_alto_impacto)
  val <- val + w["drug"]  * add(pred_annual$decomisos_droga_kg_total,   obs_annual$decomisos_drogas_kg)
  val <- val + w["arms"]  * add(pred_annual$armas_aseguradas_total,     obs_annual$armas_aseguradas)
  val <- val + w["money"] * add(pred_annual$dinero_mdd_total,           obs_annual$dinero_asegurado_MDD)
  if (!is.finite(val)) 1e12 else val
}

# Ajuste de un escenario (optimiza A0 y K0)
fit_one <- function(p, inputs, obs, obs_ts = NULL) {
  lower <- c(225000, 500000)
  upper <- c(375000, 1000000)
  x0    <- c(A0 = runif(1, lower[1], upper[1]),
             K0 = runif(1, lower[2], upper[2]))
  obj <- function(x) {
    sim  <- simulate_2024(A0 = x[1], K0 = x[2], p = p, inputs = inputs)
    pred <- annual_totals(sim)
    loss_SSE_scaled(pred_annual = pred, obs_annual = obs, sim_df = sim, obs_ts = obs_ts)
  }
  opt <- try(optim(par = x0, fn = obj, method = "L-BFGS-B",
                   lower = lower, upper = upper, control = list(maxit = 200)),
             silent = TRUE)
  if (inherits(opt, "try-error") || !is.finite(opt$value) ||
      (isTRUE(all.equal(opt$par, x0)) && opt$convergence != 0)) {
    x0b <- c(A0 = runif(1, lower[1], upper[1]),
             K0 = runif(1, lower[2], upper[2]))
    opt <- try(optim(par = x0b, fn = obj, method = "L-BFGS-B",
                     lower = lower, upper = upper, control = list(maxit = 200)),
               silent = TRUE)
    if (inherits(opt, "try-error") || !is.finite(opt$value)) return(NULL)
  }
  sim <- simulate_2024(opt$par[1], opt$par[2], p, inputs)
  if (is.null(sim) || is.na(sim)[1]) return(NULL)
  sim <- sim %>% mutate(
    A_avg = mean(Miembros_activos_crimen, na.rm = TRUE),
    K_avg = mean(Recursos_criminales,     na.rm = TRUE)
  )
  list(opt = opt, sim = sim, pred = annual_totals(sim))
}

# Barrido de escenarios
run_scenarios <- function(n_scen = 1000, obs, obs_ts = NULL, inputs = NULL) {
  if (is.null(inputs)) inputs <- make_inputs_2024()
  results <- vector("list", n_scen); ok <- logical(n_scen)
  for (s in seq_len(n_scen)) {
    set.seed(1000 + s)
    p <- draw_params(inputs)
    fit <- try(fit_one(p, inputs, obs, obs_ts), silent = TRUE)
    if (inherits(fit, "try-error") || is.null(fit)) {
      results[[s]] <- list(scenario = s, failed = TRUE); next
    }
    loss_val <- loss_SSE_scaled(fit$pred, obs, sim_df = fit$sim, obs_ts = obs_ts)
    results[[s]] <- list(
      scenario = s, loss = loss_val,
      A0 = fit$opt$par[1], K0 = fit$opt$par[2],
      sim = fit$sim %>% mutate(scenario = s),
      pred = fit$pred, params = p, failed = FALSE
    )
    ok[s] <- TRUE
    cat(sprintf("Escenario %d/%d  pérdida=%.4f  A0=%0.f  Ā=%0.f\n",
                s, n_scen, loss_val, results[[s]]$A0,
                mean(results[[s]]$sim$Miembros_activos_crimen)))
  }
  results[ok]
}

# ----------------------------
# 6) Ejecutar escenarios
# ----------------------------
set.seed(1733)
results <- run_scenarios(n_scen = 1000, obs = obs, obs_ts = obs_ts)
if (length(results) < 1) stop("No hubo escenarios válidos. Ajusta rangos en draw_params().")

# ----------------------------
# 7) Preparar datos para gráficas
# ----------------------------
ts_all <- bind_rows(lapply(results, `[[`, "sim")) %>%
  rename(month = time) %>% mutate(month = as.integer(month))

scen_metrics <- ts_all %>%
  group_by(scenario) %>%
  summarise(A_avg = mean(Miembros_activos_crimen),
            K_avg = mean(Recursos_criminales), .groups = "drop")

bandas <- ts_all %>%
  group_by(month) %>%
  summarise(
    A_p50 = median(Miembros_activos_crimen),
    A_p25 = quantile(Miembros_activos_crimen, 0.25),
    A_p75 = quantile(Miembros_activos_crimen, 0.75),
    A_p10 = quantile(Miembros_activos_crimen, 0.10),
    A_p90 = quantile(Miembros_activos_crimen, 0.90),
    .groups = "drop"
  )

loss_vec <- sapply(results, `[[`, "loss")
best_idx <- which.min(loss_vec)
best_ts  <- results[[best_idx]]$sim
best_pred <- results[[best_idx]]$pred
best_Aavg <- mean(best_ts$Miembros_activos_crimen)

# ----------------------------
# 8) Tema y colores (paleta LAB-CO)
# ----------------------------
# Paleta aproximada LAB-CO (ajústala si tienes códigos oficiales)
labco_navy      <- "#285275"  # azul marino del sitio
labco_green     <- "#12B76A"  # verde acento LAB-CO
labco_green_soft<- "#56B894"  # verde muy claro para rellenos
labco_grey      <- "#64748B"  # gris texto secundario
labco_grey_lt   <- "#E5E7EB"  # gris claro líneas/fondo

theme_labco <- function() {
  theme_minimal(base_size = 13) +
    theme(
      text               = element_text(colour = labco_navy),
      plot.title         = element_text(face = "bold", colour = labco_navy),
      plot.subtitle      = element_text(colour = labco_grey),
      axis.title         = element_text(face = "bold", colour = labco_navy),
      axis.text          = element_text(colour = labco_navy),
      panel.grid.minor   = element_blank(),
      panel.grid.major   = element_line(colour = labco_grey_lt),
      legend.position    = "top",
      legend.title       = element_blank()
    )
}

# Colores para las series
col_spag_others <- labco_navy    # los “otros” escenarios (se usa con alpha abajo)
col_best        <- labco_green   # mejor ajuste = verde LAB-CO
col_band        <- labco_green   # bandas creíbles, se atenúan con alpha
col_med         <- labco_navy    # mediana

# ----------------------------
# 9) GRÁFICAS
# ----------------------------
# Spaguetti ---
p_spag <- ggplot(ts_all, aes(x = month, y = Miembros_activos_crimen, group = scenario)) +
  geom_line(linewidth = 0.5, color = scales::alpha(col_spag_others, 0.30)) +
  geom_line(data = best_ts, aes(x = time, y = Miembros_activos_crimen), inherit.aes = FALSE,
            color = col_best, linewidth = 1.2) +
  labs(title = "Evolución del tamaño operativo",
       subtitle = "Escenarios = azul | Escenario con mejor ajuste = verde",
       x = "Meses", y = "Miembros activos en organizaciones criminales") +
  scale_x_continuous(breaks = c(0, 6, 12), limits = c(0, 12)) +
  scale_y_continuous(
    breaks = c(200000, 300000, 400000),
    labels = c("200,000", "300,000", "400,000") # scales::label_number(scale = 1e-3)
  ) +
  theme_labco()

p_bandas <- ggplot(bandas, aes(x = month)) +
  geom_ribbon(aes(ymin = A_p10, ymax = A_p90), fill = scales::alpha(col_band, 0.18)) +
  geom_ribbon(aes(ymin = A_p25, ymax = A_p75), fill = scales::alpha(col_band, 0.32)) +
  geom_line(aes(y = A_p50), color = col_med, linewidth = 1.2) +
  geom_line(data = best_ts, aes(x = time, y = Miembros_activos_crimen), 
            color = col_best, linewidth = 1.1) +
  labs(title = "Rangos creíbles del tamaño operativo",
       subtitle = "Bandas 10–90% y 25–75% (verde suave); mejor escenario (verde)",
       x = "Meses", y = "Miembros activos del crimen") +
  theme_labco()

# Histograma - valores base 
med_A <- mean(scen_metrics$A_avg, na.rm = TRUE)
xr <- range(scen_metrics$A_avg, na.rm = TRUE)
pad <- diff(xr) * 0.012

# altura media del histograma (mismo # de bins que la gráfica)
gb <- ggplot_build(
  ggplot(scen_metrics, aes(A_avg)) + geom_histogram(bins = 25)
)
y_mid <- max(gb$data[[1]]$count, na.rm = TRUE) / 2

p_hist <- ggplot(scen_metrics, aes(x = A_avg)) +
  geom_histogram(bins = 25, fill = labco_green_soft, color = "white") +
  geom_vline(aes(xintercept = med_A), linetype = "dashed", linewidth = 1, color = labco_navy) +
  geom_vline(xintercept = best_Aavg, color = col_best, linewidth = 1) +
    annotate("text",
           x = med_A + pad, y = y_mid, hjust = 0, vjust = 2.5,
           label = paste0("Promedio Ā = ", round(med_A)),
           color = labco_navy, fontface = "bold") +
    annotate("text",
           x = best_Aavg + pad, y = Inf, vjust = 3.2, hjust = 0,
           label = paste0("Mejor Ā = ", round(best_Aavg)),
           color = col_best, fontface = "bold") +
  labs(title = "Distribución de escenarios de miembros activos en crimen organizado",
       subtitle = "Mejor escenario = línea verde | Mediana de escenarios = azul marino punteado",
       x = "Miembros activos del crimen", y = "Frecuencia de escenarios") +
  scale_x_continuous(
    breaks = c(200000, 250000, 300000, 350000),
    labels = scales::label_comma(accuracy = 1),
    expand = expansion(mult = c(0.02, 0.06))
  ) +
  coord_cartesian(clip = "off") +
  theme_labco() +
  theme(plot.margin = margin(5.5, 20, 5.5, 5.5))


# --- COMPARATIVO OBSERVADOS vs PREDICHOS (ANUAL) CON TODAS LAS VARIABLES ---
map_vars <- tibble::tibble(
  indicador = c(
    "Homicidios",
    "Secuestros",
    "Extorsiones",
    "Delitos contra la salud",
    "Narcomenudeo",
    "Armas y explosivos",
    "Delitos financieros",
    "Robo de hidrocarburos",
    "Tráfico de personas",
    "Detenidos alto impacto",
    "Decomisos droga (kg)",
    "Armas aseguradas"
  ),
  obs_key = c(
    "homicidios",
    "secuestro",
    "extorsion",
    "salud_delitos",
    "narcomenudeo_delitos",
    "armas_explosivos_delitos",
    "financieros_fiscales",
    "robo_hidrocarburos",
    "trafico_personas",
    "detenidos_alto_impacto",
    "decomisos_drogas_kg",
    "armas_aseguradas"
  ),
  pred_key = c(
    "homicidio_observado_total",
    "secuestro_observado_total",
    "extorsion_observada_total",
    "salud_observado_total",
    "narcomenudeo_observado_total",
    "armas_explosivos_observado_total",
    "fin_fisc_observado_total",
    "hidrocarburos_observado_total",
    "trafico_personas_observado_total",
    "detenidos_observados_total",
    "decomisos_droga_kg_total",
    "armas_aseguradas_total"
  )
)

comp_df <- map_vars %>%
  mutate(
    observado = sapply(obs_key, function(k) obs[[k]]),
    predicho  = sapply(pred_key, function(k) best_pred[[k]])
  ) %>%
  select(indicador, observado, predicho) %>%
  mutate(indicador = factor(indicador, levels = rev(indicador)))

p_comp <- ggplot(comp_df %>% filter(is.finite(observado) & is.finite(predicho)),
                 aes(x = observado, y = indicador)) +
  geom_segment(aes(xend = predicho, yend = indicador),
               color = scales::alpha(labco_navy, 0.25), linewidth = 2) +
  geom_point(aes(x = observado), color = labco_navy, size = 3) +
  geom_point(aes(x = predicho),  color = labco_green, size = 3) +
  labs(title = "Ajuste del mejor escenario pronosticado",
       subtitle = "Valores reales = azul marino | Valores pronosticados = verde",
       x = "Totales anuales", y = NULL) +
  theme_labco()

# ------------------------------------------------------------
# Series mensuales en 2 bloques (6 y 7)
# ------------------------------------------------------------

has_monthly <- is.data.frame(obs_ts) && nrow(obs_ts) == 12 &&
  any(rowSums(!is.na(obs_ts[,-1])) > 0)

if (has_monthly) {
  
  obs_fix <- obs_ts %>%
    dplyr::transmute(
      month,
      Homicidios_obs                   = homicidios,
      Secuestros_obs                   = secuestro,                 
      Extorsiones_obs                  = extorsion,               
      `Delitos contra la salud_obs`    = delitos_salud,
      `Narcomenudeo_obs`               = narcomenudeo,
      `Armas y explosivos_obs`         = armas_explosivos,
      `Delitos financieros_obs`        = financieros_fiscales_m,    
      `Robo de hidrocarburos_obs`      = robo_hidrocarburos_m,
      `Tráfico de personas_obs`        = trafico_personas_m,
      `Detenidos alto impacto_obs`     = detenidos_alto_impacto,
      `Decomisos droga (kg)_obs`       = decomisos_drogas_kg,
      `Armas aseguradas_obs`           = armas_aseguradas)
      #`Dinero asegurado (MDD)_obs`     = dinero_asegurado_MDD)
  
  monthly_comp <- dplyr::left_join(
    best_ts %>%
      dplyr::transmute(
        month = as.integer(time),
        Homicidios                       = Homicidio_observado,
        Secuestros                       = Secuestro_observado,          
        Extorsiones                      = Extorsion_observada,          
        `Delitos contra la salud`        = Salud_observado,
        `Narcomenudeo`                   = Narcomenudeo_observado,
        `Armas y explosivos`             = Armas_explosivos_observado,
        `Delitos financieros`            = Financieros_fiscales_observado,
        `Robo de hidrocarburos`          = Hidrocarburos_observado,
        `Tráfico de personas`            = Trafico_personas_observado,
        `Detenidos alto impacto`         = Detenidos_observados,
        `Decomisos droga (kg)`           = Decomisos_droga_kg,
        `Armas aseguradas`               = Armas_aseguradas),
       # `Dinero asegurado (MDD)`         = Dinero_asegurado_unidades/1e6),
    obs_fix,
    by = "month") %>%
    tidyr::pivot_longer(-month, names_to = "var", values_to = "value") %>%
    tidyr::separate(var, into = c("indicador","tipo"), sep = "_", fill = "right") %>%
    dplyr::mutate(
      tipo = dplyr::case_when(
        tipo == "obs" ~ "Observado",
        is.na(tipo)   ~ "Predicho",
        TRUE          ~ "Predicho"),
      tipo = factor(tipo, levels = c("Observado", "Predicho")))
  
  indicadores_bloque1 <- c(
    "Homicidios",
    "Secuestros",
    "Extorsiones",
    "Delitos contra la salud",
    "Narcomenudeo",
    "Tráfico de personas")
  
  indicadores_bloque2 <- c(
    "Robo de hidrocarburos",
    "Armas y explosivos",
    "Delitos financieros",          
    "Armas aseguradas",
    "Detenidos alto impacto",
    #"Dinero asegurado (MDD)",       
    "Decomisos droga (kg)")
  
  # --- Diagnóstico rápido de faltantes ---
  miss1 <- setdiff(indicadores_bloque1, unique(monthly_comp$indicador))
  miss2 <- setdiff(indicadores_bloque2, unique(monthly_comp$indicador))
  if (length(miss1)) message("Bloque 1: faltan en monthly_comp -> ", paste(miss1, collapse = ", "))
  if (length(miss2)) message("Bloque 2: faltan en monthly_comp -> ", paste(miss2, collapse = ", "))
  
  # --- Filtrado y orden en facetas ---
  mc1 <- monthly_comp %>%
    dplyr::filter(indicador %in% indicadores_bloque1) %>%
    dplyr::mutate(indicador = factor(indicador, levels = indicadores_bloque1))
  
  mc2 <- monthly_comp %>%
    dplyr::filter(indicador %in% indicadores_bloque2) %>%
    dplyr::mutate(indicador = factor(indicador, levels = indicadores_bloque2))
  
  # --- Gráfica Bloque 1 ---
  p_monthly_1 <- ggplot(mc1, aes(x = month, y = value)) +
    geom_col(
      data = dplyr::filter(mc1, tipo == "Observado"),
      aes(fill = tipo),
      width = 0.6, alpha = 0.75, show.legend = TRUE
    ) +
    geom_line(
      data = dplyr::filter(mc1, tipo == "Predicho"),
      aes(color = tipo),
      linewidth = 1.1, show.legend = TRUE
    ) +
    scale_fill_manual(values = c("Observado" = labco_navy, "Predicho" = labco_green),
                      breaks = "Observado", name = NULL) +
    scale_color_manual(values = c("Observado" = labco_navy, "Predicho" = labco_green),
                       breaks = "Predicho", name = NULL) +
    scale_x_continuous(limits = c(0, 12), breaks = c(0, 6, 12), expand = c(0, 0)) +
    facet_wrap(~ indicador, scales = "free_y", ncol = 3) +
    labs(title = "Comparativo de variables (mejor escenario)",
         x = "Meses 2024", y = NULL) +
    guides(fill = guide_legend(order = 1), color = guide_legend(order = 1)) +
    theme_labco()
  
  # --- Gráfica Bloque 2 ---
  p_monthly_2 <- ggplot(mc2, aes(x = month, y = value)) +
    geom_col(
      data = dplyr::filter(mc2, tipo == "Observado"),
      aes(fill = tipo),
      width = 0.6, alpha = 0.75, show.legend = TRUE
    ) +
    geom_line(
      data = dplyr::filter(mc2, tipo == "Predicho"),
      aes(color = tipo),
      linewidth = 1.1, show.legend = TRUE
    ) +
    scale_fill_manual(values = c("Observado" = labco_navy, "Predicho" = labco_green),
                      breaks = "Observado", name = NULL) +
    scale_color_manual(values = c("Observado" = labco_navy, "Predicho" = labco_green),
                       breaks = "Predicho", name = NULL) +
    scale_x_continuous(limits = c(0, 12), breaks = c(0, 6, 12), expand = c(0, 0)) +
    facet_wrap(~ indicador, scales = "free_y", ncol = 3) +
    labs(title = "Comparativo de variables (mejor escenario)",
         x = "Meses 2024", y = NULL) +
    guides(fill = guide_legend(order = 1), color = guide_legend(order = 1)) +
    theme_labco()
}

# --- Impresión de gráficos ---
print(p_spag); print(p_bandas); print(p_hist); print(p_comp); if (has_monthly) { print(p_monthly_1); print(p_monthly_2) }

# ----------------------------
# 10) Rango de personas necesarias (Ā)
# ----------------------------
A_range <- quantile(scen_metrics$A_avg, c(0.01, 0.5, .99), na.rm = TRUE)
cat(sprintf("\nRango estimado de Ā (p10–p50–p90): %0.f – %0.f – %0.f personas\n",
            A_range[1], A_range[2], A_range[3]))
cat(sprintf("Mejor escenario #%d | pérdida=%.4f | A0≈%0.f | Ā≈%0.f\n",
            best_idx, results[[best_idx]]$loss, results[[best_idx]]$A0, mean(best_ts$Miembros_activos_crimen)))

# ----------------------------
# 11) Exportar PNG (opcional)
# ----------------------------
ggsave("resultados/vf_spaghetti_miembros.png", p_spag, width = 9, height = 5, dpi = 300)
ggsave("resultados/vf_bandas_miembros.png",   p_bandas, width = 9, height = 5, dpi = 300)
ggsave("resultados/vf_hist_miembros.png",     p_hist, width = 9, height = 5, dpi = 300)
if (nrow(comp_df %>% filter(is.finite(observado) & is.finite(predicho))) > 0) {
  ggsave("resultados/vf_obs_vs_pred.png", p_comp, width = 9, height = 5, dpi = 300)
}
if (has_monthly) ggsave("resultados/vf_monthly_obs_vs_pred_1.png", p_monthly_1, width = 11, height = 7, dpi = 300)
if (has_monthly) ggsave("resultados/vf_monthly_obs_vs_pred_2.png", p_monthly_2, width = 11, height = 7, dpi = 300)
