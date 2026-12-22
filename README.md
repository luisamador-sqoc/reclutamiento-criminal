# Estimación del tamaño y reclutamiento del crimen organizado

Modelo de dinámica de sistemas que estima miembros y reclutamiento del crimen organizado a partir de delitos observados. Incluye el modelo por entidad para México (Python/JAX) y el modelo para Colombia (R/deSolve).

## Contenido

### `mexico/`

| Archivo | Qué hace |
|---|---|
| [reclutamiento_optimizado.py](mexico/reclutamiento_optimizado.py) | Simula un millón de escenarios por entidad con JAX, los ajusta a 8 delitos (2021-2025) y exporta estimaciones y rangos. |
| [graficas_nacionales.py](mexico/graficas_nacionales.py) | Grafica lo observado contra lo estimado a nivel nacional, en español o inglés. |

### `colombia/`

| Archivo | Qué hace |
|---|---|
| [reclutamiento_colombia.R](colombia/reclutamiento_colombia.R) | Calibra el modelo con datos anuales y mensuales de Colombia y genera las gráficas de miembros estimados. |
| [diagrama_modelo.mdl](colombia/diagrama_modelo.mdl) | Diagrama del modelo en Vensim. |
| [diagrama_modelo_eng.mdl](colombia/diagrama_modelo_eng.mdl) | Diagrama del modelo en Vensim, en inglés. |

## Cómo usarlo

1. Coloca los archivos de entrada en `datos/`; la lista está en [datos/README.md](datos/README.md).
2. Ejecuta los scripts desde la carpeta principal del repositorio. Lo que generan se guarda en `resultados/`.
3. Para R, instala los paquetes:

```r
install.packages(c("deSolve", "dplyr", "ggplot2", "scales", "tibble", "tidyr"))
```

Para Python:

```
pip install -r requirements.txt
```

`datos/` y `resultados/` están excluidos de Git: las bases no se suben.

## Notas

- `mexico/reclutamiento_optimizado.py`: Diseñado para GPU o TPU (Google Colab); en CPU es mucho más lento.
- `mexico/graficas_nacionales.py`: Requiere los resultados de reclutamiento_optimizado.py.
- `colombia/reclutamiento_colombia.R`: Autoría: Luis Amador y Valentina Carbonell, LAB-CO. Instala los paquetes que falten.

## Autoría

Trabajo desarrollado en LAB-CO. Según los documentos del proyecto, los autores son Luis Amador García, Carlos A. Pérez Ricart, Thomas Favennec y Valentina Carbonell. El modelo de Colombia es de Luis Amador y Valentina Carbonell.

Código de referencia de la organización: <https://github.com/lab-co/Crimen_Organizado>

**Antes de hacer público este repositorio**, acordarlo con los coautores y revisar las reglas de anonimato de la revista.
