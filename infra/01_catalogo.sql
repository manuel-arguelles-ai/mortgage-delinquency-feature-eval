-- Catálogo del proyecto sobre un ADLS Gen2 con external location propia y volumen de aterrizaje gestionado.
CREATE CATALOG IF NOT EXISTS pffeat MANAGED LOCATION 'abfss://<container>@<storage-account>.dfs.core.windows.net/pffeat';
CREATE SCHEMA IF NOT EXISTS pffeat.bronze COMMENT 'RAW: copia fiel del panel con columnas de auditoría';
CREATE SCHEMA IF NOT EXISTS pffeat.silver COMMENT 'Datos tipados y validados';
CREATE SCHEMA IF NOT EXISTS pffeat.quarantine COMMENT 'Registros que fallan reglas bloqueantes, con motivo';
CREATE SCHEMA IF NOT EXISTS pffeat.gold COMMENT 'Features, etiqueta, predicciones y consumo';
CREATE SCHEMA IF NOT EXISTS pffeat.ops COMMENT 'Auditoría de corridas y resultados de calidad';
CREATE VOLUME IF NOT EXISTS pffeat.bronze.landing COMMENT 'Aterrizaje de archivos del panel';
SHOW SCHEMAS IN pffeat;
