#!/usr/bin/env python3
"""Gráfico de evolución del Gini de todos los entrenamientos, en orden cronológico -> docs/evolucion_gini.html

  .venv/bin/python tools/grafico_evolucion.py [--abrir]
Lee evidencias/corridas.json (una fila por tabla gold.model_metrics_<ronda>_<config>_s<semilla>, columna `al_dia`).
Los puntos se separan por conjunto de evaluación: los Gini de validación, de desarrollo B y de test no son comparables entre sí.
"""
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
runs = json.load(open(R / "evidencias/corridas.json"))["runs"]
runs.sort(key=lambda x: x["t"])
vistos, uniq = set(), []
for x in runs:  # fin_sin escribió las mismas tablas que fin/sin_familias: una sola fila por tabla
    k = (x["ronda"].replace("fin_sin", "fin"), x["cfg"], x["sem"])
    if k in vistos:
        continue
    vistos.add(k)
    uniq.append(x)
ORDEN = ["mr1", "mr2", "mr3", "aa", "sf", "fam", "cens"]  # panel A: validación, en el orden de las rondas
NOM_R = {"mr1": "R1 · una palanca", "mr2": "R2 · combinar", "mr3": "R3 · afinar", "aa": "A/A", "sf": "Muestra fija", "fam": "Familias", "cens": "Censura"}
val = sorted([x for x in uniq if x["ronda"] in ORDEN], key=lambda x: (ORDEN.index(x["ronda"]), x["t"]))
for i, x in enumerate(val):
    x["i"] = i + 1
n = len(val)
grp = {}
for x in val:
    grp.setdefault((x["ronda"], x["cfg"]), []).append(x)
verts = sorted((st.mean(r["i"] for r in v), st.mean(r["gini_al_dia"] for r in v), k) for k, v in grp.items())
C1, C2, C3 = "var(--c1)", "var(--c2)", "var(--c3)"
fx = lambda v: f"{v:.4f}".replace(".", ",")

# ---- panel A
W, H, L, Rr, T, B = 1000, 400, 56, 16, 16, 64
lo, hi = 0.57, 0.70
X = lambda i: L + (i - 0.5) / n * (W - L - Rr)
Y = lambda g: T + (hi - g) / (hi - lo) * (H - T - B)
o = []
for k in range(8):
    g = 0.58 + 0.02 * k
    o.append(f'<line class="g" x1="{L}" x2="{W-Rr}" y1="{Y(g):.1f}" y2="{Y(g):.1f}"/><text class="t" x="{L-8}" y="{Y(g)+4:.1f}" text-anchor="end">{f"{g:.2f}".replace(".", ",")}</text>')
ini = {}
for x in val:
    ini.setdefault(x["ronda"], [x["i"], x["i"]])[1] = x["i"]
for j, (r, (a_, b_)) in enumerate(ini.items()):
    xa, xb = X(a_ - 0.5), X(b_ + 0.5)
    o.append(f'<line class="g" x1="{xa:.1f}" x2="{xa:.1f}" y1="{T}" y2="{H-B}" stroke-dasharray="2 3"/>')
    o.append(f'<text class="t" x="{(xa+xb)/2:.1f}" y="{H-B+16+(j%2)*13}" text-anchor="middle">{NOM_R[r]}</text>')
o.append(f'<text class="t" x="{(L+W-Rr)/2}" y="{H-6}" text-anchor="middle">entrenamiento nº (por ronda, {n} en total)</text>')
o.append(f'<text class="t" transform="translate(14,{(T+H-B)/2}) rotate(-90)" text-anchor="middle">Gini, clientes al día</text>')
o.append('<polyline fill="none" stroke="var(--c1)" stroke-width="2" stroke-opacity=".55" points="' + " ".join(f"{X(a):.1f},{Y(g):.1f}" for a, g, _ in verts) + '"/>')
for x in val:
    o.append(f'<circle cx="{X(x["i"]):.1f}" cy="{Y(x["gini_al_dia"]):.1f}" r="3.2" fill="{C1}" fill-opacity=".8"><title>#{x["i"]} {x["ronda"]}/{x["cfg"]} semilla {x["sem"]}: Gini {fx(x["gini_al_dia"])}</title></circle>')
for a, g, k in verts:
    o.append(f'<circle cx="{X(a):.1f}" cy="{Y(g):.1f}" r="5" fill="var(--surface)" stroke="{C1}" stroke-width="2"><title>{k[0]}/{k[1]} media: {fx(g)}</title></circle>')
svgA = f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Gini de cada entrenamiento de validación, por ronda">' + "".join(o) + "</svg>"

# ---- panel B: otros conjuntos de evaluación, un grupo por configuración
GR = [("mor", "con_2020", "Con 2020", C2), ("mor", "sin_2020", "Sin 2020", C2), ("pt", "ever", "ever", C2), ("pt", "point", "point (otra pregunta)", C2),
      ("fin", "sin_familias", "Final, 2020-22", C3), ("fin", "sin_2020", "Final, desde 2021", C3), ("fin", "final", "Final + ltv", C3)]
W2, H2, L2, T2, B2 = 1000, 340, 56, 16, 64
lo2, hi2 = 0.65, 0.75
Y2 = lambda g: T2 + (hi2 - g) / (hi2 - lo2) * (H2 - T2 - B2)
w = (W2 - L2 - 16) / len(GR)
o = []
for k in range(6):
    g = 0.66 + 0.02 * k
    o.append(f'<line class="g" x1="{L2}" x2="{W2-16}" y1="{Y2(g):.1f}" y2="{Y2(g):.1f}"/><text class="t" x="{L2-8}" y="{Y2(g)+4:.1f}" text-anchor="end">{f"{g:.2f}".replace(".", ",")}</text>')
for gi, (r, c, et, col) in enumerate(GR):
    v = [x for x in uniq if x["ronda"] == r and x["cfg"] == c]
    cx = L2 + w * (gi + 0.5)
    for j, x in enumerate(sorted(v, key=lambda x: x["sem"])):
        o.append(f'<circle cx="{cx+(j-(len(v)-1)/2)*9:.1f}" cy="{Y2(x["gini_al_dia"]):.1f}" r="3.6" fill="{col}" fill-opacity=".85"><title>{r}/{c} semilla {x["sem"]}: Gini {fx(x["gini_al_dia"])}</title></circle>')
    m = st.mean(x["gini_al_dia"] for x in v)
    o.append(f'<line x1="{cx-w*0.3:.1f}" x2="{cx+w*0.3:.1f}" y1="{Y2(m):.1f}" y2="{Y2(m):.1f}" stroke="{col}" stroke-width="2.5"><title>media {fx(m)}</title></line>')
    o.append(f'<text class="t" x="{cx:.1f}" y="{H2-B2+16}" text-anchor="middle">{et}</text><text class="t" x="{cx:.1f}" y="{Y2(max(x["gini_al_dia"] for x in v))-9:.1f}" text-anchor="middle" font-weight="600">{f"{m:.3f}".replace(".", ",")}</text>')
for gi0, gi1, tx in ((0, 2, "Desarrollo B (prueba 2023 H1)"), (2, 4, "Validación, otra etiqueta"), (4, 7, "Test 2024")):
    xa = L2 + w * gi0
    o.append(f'<line class="g" x1="{xa:.1f}" x2="{xa:.1f}" y1="{T2}" y2="{H2-B2}" stroke-dasharray="2 3"/><text class="t" x="{xa+w*(gi1-gi0)/2:.1f}" y="{H2-B2+32}" text-anchor="middle" font-weight="600">{tx}</text>')
xa = L2 + w * 4
o.append(f'<line x1="{xa:.1f}" x2="{W2-16}" y1="{Y2(0.72):.1f}" y2="{Y2(0.72):.1f}" stroke="var(--meta)" stroke-width="1.5" stroke-dasharray="5 3"/><text class="t" x="{xa-6:.1f}" y="{Y2(0.72)+4:.1f}" text-anchor="end" fill="var(--meta)">meta 0,72</text>')
o.append(f'<line x1="{xa:.1f}" x2="{W2-16}" y1="{Y2(0.6935):.1f}" y2="{Y2(0.6935):.1f}" stroke="var(--muted)" stroke-width="1.2" stroke-dasharray="2 3"/><text class="t" x="{xa-6:.1f}" y="{Y2(0.6935)+4:.1f}" text-anchor="end">base original 0,694</text>')
o.append(f'<text class="t" transform="translate(14,{(T2+H2-B2)/2}) rotate(-90)" text-anchor="middle">Gini, clientes al día</text>')
svgB = f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="Gini en desarrollo B, otras etiquetas y test">' + "".join(o) + "</svg>"
ZONA = {"mor": "desarrollo B", "pt": "validación, etiqueta distinta", "fin": "test 2024"}
ETQ = {**NOM_R, "mor": "Moratoria 2020", "pt": "ever vs point", "fin": "Test final"}
# resúmenes por ronda
def mm(r):
    g = [x["gini_al_dia"] for x in uniq if x["ronda"] == r]
    return len(g), min(g), st.mean(g), max(g)
filas = "".join(f'<tr><td>{ETQ[r]}</td><td>{ZONA.get(r, "validación")}</td><td class="n">{mm(r)[0]}</td><td class="n">{mm(r)[1]:.3f}</td><td class="n">{mm(r)[2]:.3f}</td><td class="n">{mm(r)[3]:.3f}</td></tr>'.replace(".", ",") for r in ORDEN + ["mor", "pt", "fin"])
fx3 = lambda v: f"{v:.3f}".replace(".", ",")
r1 = [x["gini_al_dia"] for x in uniq if x["ronda"] == "mr1" and x["cfg"] == "base"]
r3 = [x["gini_al_dia"] for x in uniq if x["ronda"] == "mr3" and x["cfg"] == "base"]
html = f'''<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evolución del Gini por entrenamiento</title><style>
:root{{--bg:#f2f6f6;--surface:#fff;--ink:#0c2a32;--muted:#496166;--line:#cbd9d9;--c1:#0e6f7b;--c2:#7a6a9c;--c3:#c2571a;--meta:#1b7a43;color-scheme:light}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0a171a;--surface:#10242a;--ink:#e3eef0;--muted:#95adb2;--line:#254046;--c1:#52c3cf;--c2:#b4a3d8;--c3:#f0985a;--meta:#6fd29a;color-scheme:dark}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,sans-serif}}main{{max-width:1040px;margin:0 auto;padding:24px 16px 56px}}
h1{{font-size:26px;margin:4px 0 6px}}p{{margin:8px 0}}.m{{color:var(--muted);font-size:14px}}
.card{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px;margin:14px 0}}
svg{{width:100%;height:auto}}svg .g{{stroke:var(--line);stroke-width:1}}svg .t{{fill:var(--muted);font:11px system-ui,sans-serif}}
.leg{{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin:6px 4px}}.leg i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}}
table{{width:100%;border-collapse:collapse;font-size:14px;background:var(--surface);border:1px solid var(--line)}}th,td{{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left}}.n{{text-align:right;font-variant-numeric:tabular-nums}}.s{{overflow-x:auto}}
h2{{font-size:19px;margin:28px 0 6px}}</style></head><body><main>
<h1>Evolución del Gini, entrenamiento por entrenamiento</h1>
<p class="m">{len(uniq)} resultados distintos (22-23 oct 2026; hubo 168 entrenamientos, 5 repiten tabla). Punto = una semilla; círculo con borde = media de una configuración; la línea une esas medias. Pasa el cursor por un punto para ver su ronda, configuración y Gini.</p>
<h2>A · Validación: la historia de la mejora ({n} entrenamientos)</h2>
<div class="card">{svgA}</div>
<p><b>Cómo leerlo.</b> La configuración original (R1, base) da Gini {fx3(st.mean(r1))} y la final (R3, base) {fx3(st.mean(r3))}: <b>+{fx3(st.mean(r3)-st.mean(r1))}</b>. La mejora ocurre sobre todo entre R1 y R2 (al combinar profundidad 3, peso 1 y todos los préstamos); desde R3 el nivel se mantiene alrededor de 0,66: las rondas siguientes (A/A, muestra fija, familias, censura) <b>no buscaban subir el Gini</b>, sino medir ruido y probar ideas, y la mayoría no aportó o empeoró.</p>
<p><b>Las caídas</b> son configuraciones malas probadas a propósito (profundidad 7, familias <code>refi</code>/<code>macro</code>/<code>burnout</code>), no retrocesos del modelo. La dispersión vertical dentro de una configuración es el ruido entre semillas y muestras (σ ≈ 0,010).</p>
<h2>B · Otros conjuntos de evaluación (no se pueden unir con el panel A)</h2>
<div class="card">{svgB}</div>
<p>Aquí el nivel es distinto porque cambia el periodo de prueba: el test 2024 es más fácil que la validación 2022 (0,72 frente a 0,66 con casi la misma configuración). Por eso estos puntos <b>no son más progreso</b> sobre el panel A. Lo que sí muestran: en desarrollo B quitar 2020 sube el Gini; el test final queda sobre la meta en media (0,724) y <code>ltv</code> no agrega nada sobre «desde 2021».</p>
<div class="s"><table><tr><th>Ronda</th><th>Conjunto</th><th class="n">Entren.</th><th class="n">Mín.</th><th class="n">Media</th><th class="n">Máx.</th></tr>{filas}</table></div>
<p class="m">Fuente: tablas <code>pffeat.gold.model_metrics_*</code> (Gini en clientes al día); copia en <code>evidencias/corridas.json</code>. Regenerar: <code>.venv/bin/python tools/grafico_evolucion.py --abrir</code>.</p>
</main></body></html>'''.replace("Gini {", "Gini {")
out = R / "docs/evolucion_gini.html"
out.write_text(html)
print(out, n)
if "--abrir" in sys.argv:
    subprocess.run(["open", str(out)])
