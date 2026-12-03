# ADR-001: Contrato de Datos (BriefingContext v0.1) y Estrategia de Almacenamiento Point-in-Time

## Estado
**Aceptado**

## Contexto
El objetivo principal del sistema es proveer una terminal cuantitativa de opciones y macro para índices donde:
1. Ningún número sea inventado o calculado por el LLM.
2. Todo cálculo sea determinista, auditable y trazable hasta el dato de entrada crudo original (lineage inverso).
3. Se garantice la prohibición absoluta de *look-ahead bias* en backtesting y datasets de Machine Learning.
4. El sistema soporte tanto ingesta automatizada por API como carga manual de archivos (archivos de niveles de confluencia, exports del navegador de GEX Levels y SpotGamma).

## Decisiones

### 1. Contrato Único de Datos: `BriefingContext` (v0.1)
- La única fuente de verdad para la generación de cualquier briefing (pre-market, cierre o intradía) es una instancia validada de `BriefingContext` definida mediante modelos Pydantic v2 (`app/briefing/schemas.py`) y exportada a JSON Schema (`docs/briefing_context.schema.json`).
- Si un campo numérico o estadístico no puede calcularse por falta de datos o degradación de fuentes, se consigna explícitamente como `null` y se registra en la lista de `warnings`. Prohibido inventar o imputar sin declarar.
- Todo sesgo y probabilidad incluye un tag de método (`bias.method`, `probability_source`) y, de aplicar, tamaño de muestra ($N$).

### 2. Validador Numérico Post-LLM
- El texto redactado por el LLM pasa obligatoriamente por `app/briefing/validator.py` antes de cualquier aprobación o publicación.
- El validador parsea todos los números en formato español (punto para miles, coma para decimales) y los contrasta contra los números presentes en el `BriefingContext`.
- Niveles de precio: coincidencia exacta requerida.
- Valores derivados: tolerancias configuradas ($\pm 0,02\%$ en precio derivado, $\pm 0,05$ pp en porcentajes, $\pm 0,5$ pb en tasas).

### 3. Estrategia de Almacenamiento en Tres Capas
1. **Capa Raw Inmutable (`data/raw/`):**
   - Todo payload externo (línea pipe V4 de GEX Levels, CSV de SpotGamma, JSON de FRED) se guarda tal cual se recibe en disco, anexando el timestamp de recepción (`received_at_utc`).
2. **Capa Clean Columnar (`data/clean/` - DuckDB / Parquet):**
   - Datos normalizados para análisis de series temporales, cálculo de percentiles y entrenamiento ML. Permite consultas SQL OLAP de alto rendimiento con DuckDB.
3. **Capa Transaccional / Estado (`data/app.db` - SQLite):**
   - Estado de briefings (`draft`, `reviewed`, `approved`, `sent`), configuración dinámica, bitácora de auditoría de LLM y scorecard de aciertos.

### 4. Modelo de Ingesta GEX Levels
- El cliente principal soporta el formato estructurado V4 por tuberías (`SPX|V=4|UNIT=...|GP=...`) y la API REST paginada con cursor.
- Se infiere el perfil de gamma (`GP`) y se detecta el primer cruce a terreno positivo para identificar el G-Flip empírico cuando no viene explícito.

## Consecuencias
- **Positivas:** Reproducibilidad garantizada, auditoría completa de cada cifra, seguridad anti alucinaciones, y backtests point-in-time rigurosos.
- **Compromisos:** Cualquier nueva métrica que deba aparecer en el briefing exige actualizar primero el esquema `BriefingContext` y su cálculo en el motor cuantitativo.
