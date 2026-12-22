# Datos de entrada

Esta carpeta no se sube a GitHub. Los scripts buscan aquí estos archivos:

| Archivo | Lo usa |
|---|---|
| `Reclutamiento_Data frame_20260218.xlsx` | `mexico/reclutamiento_optimizado.py`, `mexico/graficas_nacionales.py` |

## Estructura del Excel

Una hoja por delito: `HOMICIDIOS`, `SECUESTRO`, `EXTORSIÓN`, `NARCOMENUDEO`, `FINANCIEROS`, `HIDROCARBUROS`, `TRAFICO` y `ARMAS`. Cada una tiene las columnas `ENTIDAD`, `AÑO` y una por mes (`ENERO` a `DICIEMBRE`).

La hoja `CIFRA NEGRA` tiene `ENTIDAD`, `AÑO`, `TOTAL` y `EXTORSIÓN`, en porcentaje.
