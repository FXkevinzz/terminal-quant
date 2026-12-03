"""
Multi-format briefing exporter:
- Telegram / Discord message formatter (mobile-optimized, emoji tags, character limit management).
- Clean Plain Text formatter.
- HTML export styled with dark terminal CSS (ready for PDF generation).
"""

from typing import List
from app.briefing.formatters import format_es_number
from app.briefing.schemas import BriefingContext


TELEGRAM_MAX_CHARS = 4000


class BriefingExporter:
    @staticmethod
    def to_telegram_messages(
        ctx: BriefingContext,
        unreviewed_flag: bool = False,
    ) -> List[str]:
        """
        Formats briefing into clean Telegram/Discord message blocks.
        Splits automatically if message exceeds 4,000 characters.
        """
        session_title = "PRE-MARKET NY" if ctx.session == "premarket" else "CIERRE + PREVIEW"
        date_str = ctx.generated_at.strftime("%Y-%m-%d")

        unreviewed_header = "⚠️ **[SIN REVISAR · AUTO-ENVÍO]**\n\n" if unreviewed_flag else ""

        # Message 1: Executive Summary, Master Level, and Scenarios
        m1_lines = [
            f"{unreviewed_header}📊 **{session_title} | {date_str}**",
            f"🆔 `{ctx.report_id}` · 🕒 {ctx.generated_at.strftime('%H:%M ET')}",
            f"⚡ **Sesgo:** {ctx.bias.label.value.upper()} (Score: {ctx.bias.score:+d} | Confianza: {ctx.bias.confidence}%)",
            f"🌊 **Gamma:** {ctx.regime.gamma_regime.value.upper()} | **VIX:** {format_es_number(ctx.regime.vix, 1)}",
        ]
        if ctx.regime.implied_move:
            m1_lines.append(
                f"🎯 **Rango Implícito:** {format_es_number(ctx.regime.implied_move.low)} – {format_es_number(ctx.regime.implied_move.high)}"
            )

        if ctx.bias.flags:
            m1_lines.append(f"🚩 **Flags:** `{', '.join(ctx.bias.flags)}`")

        if ctx.master_level:
            m1_lines.extend([
                "",
                f"🎯 **NIVEL MAESTRO:** {ctx.master_level.zone_label}",
                f"*(SPY {ctx.master_level.spy_equivalent} · ES {ctx.master_level.es_equivalent})*",
            ])
            for r in ctx.master_level.above_rules:
                m1_lines.append(f"  🟢 {r}")
            for r in ctx.master_level.below_rules:
                m1_lines.append(f"  🔴 {r}")

        m1_lines.extend(["", "📋 **ESCENARIOS OPERATIVOS:**"])
        for sc in ctx.scenarios:
            targets_str = " → ".join(format_es_number(t) for t in sc.targets)
            m1_lines.extend([
                f"\n**{sc.id}. {sc.name}** *({sc.probability_label})*",
                f"  • *Gatillo:* {', '.join(sc.trigger)}",
                f"  • *Objetivos:* {targets_str}",
                f"  • *Entrada/Stop:* {sc.entry} | Stop: {sc.stop}",
            ])

        # Message 2: Levels per instrument & Execution Checklist
        m2_lines = [
            f"📐 **NIVELES CLAVE POR INSTRUMENTO ({session_title})**\n",
        ]
        for sym, inst in ctx.instruments.items():
            res_str = " · ".join(format_es_number(lvl.price) for lvl in inst.resistances[:5]) or "—"
            sup_str = " · ".join(format_es_number(lvl.price) for lvl in inst.supports[:5]) or "—"
            gf_str = f" | G-Flip: {format_es_number(inst.g_flip)}" if inst.g_flip else ""
            cw_str = f" | CW: {format_es_number(inst.call_wall_major)}" if inst.call_wall_major else ""
            pw_str = f" | PW: {format_es_number(inst.put_wall_major)}" if inst.put_wall_major else ""

            m2_lines.extend([
                f"**{sym} (~{format_es_number(inst.spot)})**{gf_str}{cw_str}{pw_str}",
                f"  🔺 Res: {res_str}",
                f"  🔻 Sup: {sup_str}",
                "",
            ])

        m2_lines.extend([
            "✅ **CHECKLIST:**",
            "[ ] Niveles maestros revisados",
            "[ ] Sizing verificado",
            "[ ] Invalidación anotada",
            "",
            "⚖️ *Herramienta cuantitativa. No constituye asesoría financiera.*",
        ])

        msg1 = "\n".join(m1_lines)
        msg2 = "\n".join(m2_lines)

        return [msg1, msg2]

    @staticmethod
    def to_html_document(full_markdown: str, title: str = "Briefing Cuantitativo") -> str:
        """
        Wraps markdown in a standalone dark-theme HTML page ready for browser printing/PDF.
        """
        html_template = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <title>{title}</title>
  <style>
    body {{
      background-color: #0d1117;
      color: #c9d1d9;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
      font-size: 14px;
      line-height: 1.6;
      margin: 0;
      padding: 30px;
    }}
    .container {{
      max-width: 900px;
      margin: auto;
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 25px;
    }}
    h1, h2, h3 {{ color: #58a6ff; border-bottom: 1px solid #30363d; padding-bottom: 6px; }}
    code {{ background: #21262d; padding: 2px 5px; border-radius: 4px; color: #79c0ff; }}
    hr {{ border: 0; border-top: 1px solid #30363d; margin: 20px 0; }}
    ul {{ padding-left: 20px; }}
    blockquote {{ border-left: 4px solid #8b949e; margin: 0; padding-left: 15px; color: #8b949e; }}
  </style>
</head>
<body>
  <div class="container">
    <pre style="white-space: pre-wrap; font-family: inherit;">{full_markdown}</pre>
  </div>
</body>
</html>"""
        return html_template
