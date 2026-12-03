# Fórmulas Explícitas y Metodología Cuantitativa

Este documento recoge las definiciones matemáticas exactas, universos de datos, ventanas temporales y supuestos implementados en el motor cuantitativo de la terminal.

---

## 1. Rango Implícito Diario (Expected Move $\pm 1\sigma$)

### Fórmula
$$\text{Expected Move} = \text{Spot} \times \left(\frac{\text{IV}}{100}\right) \times \frac{1}{\sqrt{252}} \times k_\sigma$$

- **Parámetros:**
  - $\text{Spot}$: Precio de cierre o último precio de referencia.
  - $\text{IV}$: Volatilidad implícita anualizada en porcentaje.
    - Para cálculo estándar de 30 días: índice $\text{VIX}$ (CBOE).
    - Para operativa ultra-intradía / 0DTE: índice $\text{VIX1D}$ (CBOE 1-Day Volatility Index) cuando esté disponible.
  - $k_\sigma$: Múltiplo sigma configurable (por defecto $k_\sigma = 1,0$).
- **Bandas:**
  - $\text{Límite Superior} = \text{Spot} + \text{Expected Move}$
  - $\text{Límite Inferior} = \text{Spot} - \text{Expected Move}$
- **Regla de Auditoría:** El briefing declara SIEMPRE el múltiplo ($k_\sigma$) y el método utilizado (`vix_30d_annualized` o `vix1d_0dte`).

---

## 2. Percentil Histórico de Movimiento del VIX

### Fórmula y Universo
Para un cambio porcentual $\Delta \% \text{VIX}_t = \frac{\text{VIX}_t - \text{VIX}_{t-1}}{\text{VIX}_{t-1}} \times 100$:

$$\text{Percentil} = \frac{1}{N} \sum_{i=1}^N \mathbf{1}_{\{\Delta \% \text{VIX}_i \le \Delta \% \text{VIX}_t\}} \times 100$$

- **Universo:** Cierres diarios oficiales del VIX desde el **1990-01-02** hasta la fecha del reporte, filtrados por días hábiles NYSE.
- **Regla de Auditoría:** Todo reporte que mencione el percentil (o posición en el ranking histórico) debe incluir explícitamente $N$ (tamaño de la muestra histórica) y la fecha de corte.

---

## 3. Venta Correlacionada sin Refugio

### Condición de Activación
Se activa la condición `"Venta correlacionada sin refugio"` en la fecha $t$ si y solo si se cumplen simultáneamente las siguientes condiciones intradía/cierre:

1. $\text{Retorno}_{1d}(\text{SPX}) \le -\theta_{\text{sell}}$ (donde $\theta_{\text{sell}} = 1,0\%$).
2. $\text{Retorno}_{1d}(\text{TLT}) \le 0,0\%$ (Bonos del Tesoro de largo plazo no actúan como refugio).
3. $\text{Retorno}_{1d}(\text{GLD}) \le 0,0\%$ (Oro no actúa como refugio).
4. $\text{Retorno}_{1d}(\text{UUP}) \le 0,0\%$ (Dólar estadounidense no actúa como refugio).

- **Contexto adicional:** Correlación rolling de 20 días ($\rho_{20d}$) entre $\text{SPX}$ y $\text{TLT}$ como métrica complementaria de régimen macroeconómico.

---

## 4. Gamma Flip (G-Flip) y Perfil de Gamma

### Definición
Strike $K^*$ en el cual la Gamma Acumulada de los dealers cambia de signo:

$$K^* = \arg \min_K \left| \sum_{k \le K} \text{GEX}(k) \right| \quad \text{o cruce por cero de } \text{GEX}(K)$$

- **Supuesto Base:** "Dealer Net Short Gamma" en puts vendidas y "Dealer Net Long Gamma" en calls compradas, salvo que se disponga de Open Interest clasificado por iniciador.
- **Ventana temporal:** El GEX declara obligatoriamente su scope (`0DTE`, `7D`, `30D`, `total`).
- **GEX de terceros:** Reconocido como modelo de inferencia; todo nivel derivado consigna su proveedor (`gex_levels_v4`, `spotgamma`).

---

## 5. Biblioteca de Análogos y Tasa Base

### Niveles de Análogos
1. **Tier 1 (`long_history`):** Basado en variables con historia > 20 años: nivel del VIX, retorno previo de 1 a 5 días, pendiente de la curva de volatilidad ($\text{VIX} / \text{VIX3M}$).
2. **Tier 2 (`gamma_conditional`):** Condicionado al régimen de gamma y distancias a walls. Limitado al histórico disponible de GEX Levels. Muestra obligatoriamente alerta de muestra reducida si $N < 20$.

### Intervalo de Confianza de Wilson (95%)
Para $k$ aciertos en $n$ observaciones independientes:

$$\hat{p} = \frac{k}{n}, \quad z = 1,96$$

$$\text{CI} = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

### Muestra Efectiva y De-duplicación
Días contiguos con condiciones similares presentan autocorrelación serial. Se de-duplican agrupando secuencias consecutivas en clusters de evento único para calcular $N_{\text{efectivo}}$.

---

## 6. Conversión de Base Índice - Futuro (Basis)

$$\text{Nivel}_{\text{Futuro}} = \text{Nivel}_{\text{Índice}} + \text{Basis}_{\text{día}}$$

$$\text{Basis}_{\text{día}} = \text{Spot}_{\text{Futuro}} - \text{Spot}_{\text{Índice}}$$

- **Equivalencias:**
  - $\text{ES} \approx \text{SPX} + \text{Basis}_{\text{ES/SPX}}$
  - $\text{NQ} \approx \text{NDX} + \text{Basis}_{\text{NQ/NDX}}$
- **Alerta de Anomalía:** Se dispara alerta si $|\text{Basis}_t - \text{Basis}_{\text{median\_5d}}| > 2 \times \text{Std}(\text{Basis}_{5d})$.

---

## 7. Backtest Point-in-Time de Escenarios A/B/C

### Corte de información y holdout
- El pronóstico diario usa el último snapshot GEX cuyo `timestamp` y `received_at` sean anteriores o iguales a las 09:30 (`America/New_York`), ambos representados en DuckDB como UTC sin zona.
- `market_bars.bar_timestamp` representa el inicio de la barra y se almacena como UTC sin zona. Cada sesión debe tener la secuencia completa, sin huecos, para el `bar_interval_seconds` configurado (60 s por defecto), desde el corte hasta antes de las 16:00.
- Las barras OHLC posteriores al corte se usan únicamente para etiquetar el resultado.
- Las fechas se ordenan cronológicamente; el último 20% forma el holdout y sus resultados no participan en el cálculo de probabilidades.
- Las probabilidades del holdout usan frecuencias previas por instrumento y régimen GEX con suavizado Laplace ($\alpha=1$); si no hay frecuencia por régimen, se usa la frecuencia previa del instrumento.

### Etiquetado y Brier multicategoría
- **A:** el máximo de una barra alcanza primero `call_wall`.
- **B:** el mínimo de una barra alcanza primero `put_wall`.
- **C:** no se alcanza ninguna de las dos paredes durante la sesión regular (09:30–16:00, hora de Nueva York).
- Si `spot` no está entre ambas paredes, falta cobertura completa o una misma barra alcanza ambas, la sesión se excluye por falta de una etiqueta inequívoca.

Para $N$ pronósticos holdout y clases $k \in \{A,B,C\}$:

$$\text{Brier}_{3c} = \frac{1}{N}\sum_{i=1}^{N}\sum_{k \in \{A,B,C\}}(p_{ik} - \mathbf{1}_{\{y_i=k\}})^2$$

El Brier multicategoría se reporta aparte del score binario del diario (`TradeRecord`); no se combinan ambas métricas.
