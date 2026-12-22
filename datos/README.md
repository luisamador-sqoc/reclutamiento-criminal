# Datos de entrada

El Excel del modelo de México está incluido: son conteos por entidad y mes, sin datos de personas. Cualquier otro archivo que pongas aquí no se sube a GitHub.

| Archivo | Lo usa |
|---|---|
| `Reclutamiento_Data frame_20260218.xlsx` | `mexico/reclutamiento_optimizado.py`, `mexico/graficas_nacionales.py` |

## Estructura del Excel

Una hoja por delito: `HOMICIDIOS`, `SECUESTRO`, `EXTORSIÓN`, `NARCOMENUDEO`, `FINANCIEROS`, `HIDROCARBUROS`, `TRAFICO` y `ARMAS`. Cada una tiene las columnas `ENTIDAD`, `AÑO` y una por mes (`ENERO` a `DICIEMBRE`).

La hoja `CIFRA NEGRA` tiene `ENTIDAD`, `AÑO`, `TOTAL` y `EXTORSIÓN`, en porcentaje.
