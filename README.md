# Estimación del tamaño y reclutamiento del crimen organizado

Modelo de dinámica de sistemas que estima miembros y reclutamiento del crimen organizado a partir de delitos observados. Incluye el modelo por entidad para México (Python/JAX) y el modelo para Colombia (R/deSolve).

## Qué vas a encontrar

No existe un registro de cuántas personas integran el crimen organizado. Este proyecto lo estima de forma indirecta: simula cómo crecen o disminuyen los miembros activos y los recursos ilícitos, y busca los escenarios cuyos delitos simulados se parecen más a los registrados.

- **Quiénes entran y salen:** el modelo considera reclutamiento, incapacitación, letalidad y deserción.
- **Qué se compara:** en México, 8 delitos mensuales por entidad entre 2021 y 2025: homicidio, secuestro, extorsión, narcomenudeo, delitos financieros, hidrocarburos, tráfico y armas.
- **Delitos no denunciados:** se ajusta por la cifra negra.
- **Incertidumbre:** se prueban muchos escenarios y se reportan rangos, no solo un número.

## Para quién es

Para quienes investigan seguridad, criminología o política pública, y para quien quiera ver cómo calibrar un modelo de dinámica de sistemas con datos reales.

## Por dónde empezar

1. [diagrama_modelo.mdl](colombia/diagrama_modelo.mdl): la lógica del modelo de un vistazo (se abre con Vensim).
2. [reclutamiento_colombia.R](colombia/reclutamiento_colombia.R): incluye sus datos en el código, así que corre sin archivos externos. Con 1,000 escenarios tarda bastante; para una prueba, reduce `n_scen`.
3. [reclutamiento_optimizado.py](mexico/reclutamiento_optimizado.py): el modelo por entidad, pensado para Google Colab con GPU o TPU. Sus datos ya vienen incluidos y se describen en [datos/README.md](datos/README.md).

## Alcance y límites

- Son estimaciones que dependen de los supuestos del modelo, no un conteo.
- No hay una cifra independiente contra la cual validarlas.
- Heredan los problemas de los registros oficiales, como la falta de denuncia.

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

1. Los datos de entrada ya están en `datos/`; se describen en [datos/README.md](datos/README.md).
2. Ejecuta los scripts desde la carpeta principal del repositorio. Lo que generan se guarda en `resultados/`.
3. Para R, instala los paquetes:

```r
install.packages(c("deSolve", "dplyr", "ggplot2", "scales", "tibble", "tidyr"))
```

Para Python:

```
pip install -r requirements.txt
```

El Excel del modelo de México está en `datos/`. Los resultados no se suben.

## Notas

- `mexico/reclutamiento_optimizado.py`: Diseñado para GPU o TPU (Google Colab); en CPU es mucho más lento.
- `mexico/graficas_nacionales.py`: Requiere los resultados de reclutamiento_optimizado.py.
- `colombia/reclutamiento_colombia.R`: Autoría: Luis Amador y Valentina Carbonell, LAB-CO. Instala los paquetes que falten.

## Autoría

Luis Amador, Carlos A. Pérez Ricart, Thomas Favennec y Valentina Carbonell. El modelo de Colombia es de Luis Amador y Valentina Carbonell. Trabajo desarrollado en LAB-CO.

LAB-CO mantiene una versión anterior del modelo de México en [lab-co/Crimen_Organizado](https://github.com/lab-co/Crimen_Organizado).

## Licencia

[MIT](LICENSE): puedes usar, adaptar y compartir este código, siempre que conserves el aviso de autoría. Los datos de terceros siguen las condiciones de su fuente.
