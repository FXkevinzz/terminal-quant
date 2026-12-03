# Implied Volatility (Options X-Ray) y mejoras al template

## Implied Volatility: cómo leerlo

El panel de la pestaña Data dibuja cuatro líneas:

| Color | Línea | Qué es |
|---|---|---|
| Ámbar | **0DTE** | La volatilidad que descuentan las opciones que vencen **hoy**. Es la que más pesa en el intradía. |
| Azul | **Siguiente vencimiento** | La de mañana o el próximo vencimiento. |
| Morado | **OpEx** | La del vencimiento mensual. Es el «clima» de fondo. |
| Gris | **Realizada** | Lo que el ES **se ha movido de verdad** en las últimas 30 velas de 30 minutos. |

La IV es el **precio del seguro**: cuánto movimiento están pagando las opciones. La realizada es lo que de verdad pasó. La ventaja está en comparar las dos.

**1. IV (ámbar) por encima de la realizada (gris).** El mercado paga por un movimiento que no está llegando.
- Suele ir con días de **rango y vuelta a la media**: los extremos del rango (VAH/VAL, walls) aguantan.
- **Qué hacer:** fade en los extremos, objetivos cortos y no perseguir rupturas.

**2. IV por debajo de la realizada.** El precio se mueve más de lo que se esperaba.
- Suele ir con **expansión y tendencia**: los niveles se rompen.
- **Qué hacer:** opera a favor del movimiento, en pullbacks a VWAP o IB. No hagas fade.

**3. Estructura de la curva, comparando las tres IV entre sí.**
- **Normal** (0DTE < siguiente < OpEx): mercado tranquilo.
- **Invertida** (0DTE por encima de las demás): **hay miedo o un evento hoy** (CPI, FOMC, NFP). Baja el tamaño y espera a que pase la noticia.

**4. Dirección de la IV durante el día.**
- **El precio sube y la IV baja:** subida sana. Los dealers venden protección y eso frena las caídas.
- **El precio sube y la IV también sube:** subida frágil. Alguien está comprando protección.
- **El precio baja y la IV se dispara:** pánico. Las caídas se aceleran, así que no compres el primer rebote.

**5. Cuánto se va a mover hoy.**
- Fórmula: movimiento del día ≈ precio × IV ÷ 16.
- Ejemplo: con el ES en 7420 y la IV 0DTE al 16 %, salen unos **±74 puntos**.
- Si a media sesión el precio ya recorrió ese rango, **lo que queda es la cola**: no persigas, busca el giro.

Además, Market State y Expected Move ya usan esta IV por dentro. Este panel te enseña la causa de lo que ellos te resumen.

---

## Qué más mejoraría en tu template

Mirando tu OBB, el problema no es que falten indicadores: **sobran algunos y faltan referencias clave.**

**Quitaría, para liberar recursos:**
1. **Big Trades en ES 5m y NQ 1m.** Duplica a Adaptive Big Trades, que se ajusta solo al volumen del momento. Con uno basta.
2. **El indicador DOM del gráfico ES 5m.** Ya tienes MBO DOM, que es más completo, y el heatmap. Son tres lecturas del libro en la misma pestaña.

**Añadiría en el ES 5m:**
1. **VWAP con bandas de ±1σ y ±2σ.** Es la referencia institucional número uno y **tu 5m no la tiene**.
2. **Initial Balance** (09:30–10:30 NY). Te dice si el día es de rango o de tendencia. Con eso eliges entre fade y continuación.
3. **Relative Volume.** Confirma si una ruptura tiene combustible.

**Opcional en NQ 1m:** **CVD pro (multi)**, que separa el delta de lotes grandes y pequeños. Te sirve para ver si NQ confirma lo que hace ES.

El resultado es una pestaña más ligera, con menos duplicados, que tiene las tres referencias que te faltaban para decidir el tipo de día.
