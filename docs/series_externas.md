# Series externas (familias de la fase F3)

Descargadas el **2026-10-23** con `python3 ingestion/series_externas.py --descargar --construir --cargar`. Las tablas finales (una fila por clave y mes, con el último dato disponible en ese mes) están en `data/externas/` y en `pffeat.bronze.ext_*`.

| Tabla | Fuente | Qué contiene | Regla de **publicación** (el valor del mes t usa solo lo ya publicado) |
|---|---|---|---|
| `ext_tasa_mercado` | Freddie Mac, Primary Mortgage Market Survey (`PMMS_history.csv`, tasa fija a 30 años, promedio mensual de las semanales) | `tasa_mercado`, `tasa_mercado_prom12m` | dato del mes m disponible desde m+1 |
| `ext_desempleo_estado` | Oficina de Estadísticas Laborales de EE. UU. (BLS), tasa de desempleo estatal desestacionalizada, vía FRED (series `<ESTADO>UR`) | `desempleo`, cambio a 6 y 12 meses | dato del mes m disponible desde m+2 |
| `ext_precios_estado` | FHFA, House Price Index trimestral por estado, «all-transactions» (`hpi_master.csv`) | `indice_precios`, `precios_cambio_12m` | el trimestre que cierra en m disponible desde m+3 |

**Licencia y términos:** son datos públicos de organismos de EE. UU. (Freddie Mac, BLS, FHFA); aquí se usan para un trabajo interno, con atribución, y no se redistribuyen. No revisé el texto de los términos de cada sitio; antes de publicar los datos fuera de este proyecto hay que leerlos.

## Límites conocidos
- **Versiones:** se usa la última versión de cada serie, no la que se conocía en cada fecha (el desempleo estatal se revisa cada año; el HPI se revisa). Las revisiones no se pueden reconstruir. Riesgo: pequeño sesgo optimista. La regla de rezago mitiga la mayor parte, no toda.
- **Octubre de 2025:** BLS no publicó el desempleo de ese mes (la encuesta no se recolectó); la serie arrastra el último dato disponible.
- **Fecha de desembolso:** el LTV actualizado usa el nivel de precios de la fecha de desembolso tal como estaba disponible en esa fecha (con el mismo rezago), para no usar información posterior.
- **Poca variación macro nacional:** el panel va de 2020 a 2025; la tasa de mercado es la misma para todos los préstamos de un mes, así que discrimina entre meses, no entre préstamos.

## Pruebas
- `tests/test_corte_t.py` valida por mutación la prueba de corte T desplazado.
- `agent/auditar_variables.py --familias ...` reconstruye cada serie usando solo datos disponibles hasta T y exige que los valores con mes <= T no cambien (resultado en `pffeat.gold.auditoria_corte_t`).
