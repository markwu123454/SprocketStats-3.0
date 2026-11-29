#!/usr/bin/env python3
"""
Build the raw-scan diagnostic report from data/raw_scan/<match>_raw_scan.json
(output of raw_scan.py -- see that file's docstring for what "raw" means
here: every changed-crop frame, classified, with NO settle/jump/dedup
gating applied). Groups reads by field and emits one embedded JSON blob
per match; the HTML template does the actual chart rendering client-side
(vanilla SVG + JS, per the dataviz skill's small-multiples + crosshair
pattern) so this script stays a straight data-shaping step.

Kept separate from raw_scan.py so the (slow, one-per-match-video) scan and
the (fast, rerun-often-while-tweaking) report render are independent --
re-running this after raw_scan.py finishes each match doesn't require
rescanning anything already done.

Usage
-----
  python broadcast/analysis/build_report.py
"""
import json, pathlib, re

ROOT = pathlib.Path(__file__).parent.parent  # broadcast/
RAW_DIR = ROOT / "data" / "raw_scan"
OUT = pathlib.Path(__file__).parent / "raw_scan_report.html"

ALL_MATCHES = ["match1", "match2", "match3", "match4", "match6", "match7", "match8", "match9", "match10"]
_FIELD_ORDER = ["blue_score", "red_score", "clock"]


def _field_sort_key(name: str):
    if name in _FIELD_ORDER:
        return (0, _FIELD_ORDER.index(name))
    return (1, name)


def _match_end_from_source(hi_bound_source: str):
    m = re.search(r"match_end=([\d.]+)", hi_bound_source)
    return float(m.group(1)) if m else None


def load_matches() -> dict:
    matches = {}
    for m in ALL_MATCHES:
        p = RAW_DIR / f"{m}_raw_scan.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        by_field = {}
        for r in data["reads"]:
            by_field.setdefault(r["field"], []).append(r)

        fields = []
        for name in sorted(by_field, key=_field_sort_key):
            reads = by_field[name]
            kind = reads[0]["kind"]
            values = [r["value"] for r in reads if r["value"] is not None]
            fields.append({
                "name": name,
                "kind": kind,
                "n": len(reads),
                "n_null": sum(1 for r in reads if r["value"] is None),
                "n_distinct_raw": len(set(r["raw"] for r in reads)),
                "vmin": min(values) if values else None,
                "vmax": max(values) if values else None,
                "worst_score_min": round(min(r["worst_glyph_score"] for r in reads), 3),
                "points": [
                    {"t": r["t_sec"], "v": r["value"], "raw": r["raw"],
                     "s": r["worst_glyph_score"], "n": r["n_glyphs"]}
                    for r in reads
                ],
            })

        matches[m] = {
            "fps": data["fps"],
            "hi_bound_source": data["hi_bound_source"],
            "match_end_sec": _match_end_from_source(data["hi_bound_source"]),
            "duration_sec": round(data["hi"] / data["fps"], 1),
            "fields": fields,
        }
    return matches


TEMPLATE = r"""<!doctype html>
<title>Raw Template-Match Scan</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root {
  color-scheme: light;
  --page:      #f9f9f7;
  --surface:   #fcfcfb;
  --text:      #0b0b0b;
  --text-2:    #52514e;
  --muted:     #898781;
  --grid:      #e1e0d9;
  --axis:      #c3c2b7;
  --border:    rgba(11,11,11,0.10);
  --blue:      #2a78d6;
  --red:       #e34948;
  --gray:      #6b6a66;
  --warn:      #fab219;
  --warn-text: #7a5200;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page:      #0d0d0d;
    --surface:   #1a1a19;
    --text:      #ffffff;
    --text-2:    #c3c2b7;
    --muted:     #898781;
    --grid:      #2c2c2a;
    --axis:      #383835;
    --border:    rgba(255,255,255,0.10);
    --blue:      #3987e5;
    --red:       #e66767;
    --gray:      #9a9890;
    --warn:      #c98500;
    --warn-text: #f5c360;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page:      #0d0d0d;
  --surface:   #1a1a19;
  --text:      #ffffff;
  --text-2:    #c3c2b7;
  --muted:     #898781;
  --grid:      #2c2c2a;
  --axis:      #383835;
  --border:    rgba(255,255,255,0.10);
  --blue:      #3987e5;
  --red:       #e66767;
  --gray:      #9a9890;
  --warn:      #c98500;
  --warn-text: #f5c360;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--page); color: var(--text);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
.wrap { max-width: 1040px; margin: 0 auto; padding: 32px 20px 80px; }
h1 { font-size: 22px; margin: 0 0 6px; }
p.lede { color: var(--text-2); max-width: 68ch; margin: 0 0 20px; }
.callout {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px; color: var(--text-2); font-size: 13px; margin-bottom: 28px;
}
.callout b { color: var(--text); }
nav.toc {
  display: flex; flex-wrap: wrap; gap: 6px 10px; margin-bottom: 32px;
  padding: 12px 14px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
}
nav.toc a {
  color: var(--blue); text-decoration: none; font-size: 13px; font-weight: 600;
}
nav.toc a:hover { text-decoration: underline; }
section.match {
  margin-bottom: 44px; padding-top: 8px; border-top: 1px solid var(--grid);
}
section.match:first-of-type { border-top: none; }
h2 { font-size: 17px; margin: 20px 0 2px; scroll-margin-top: 16px; }
.match-meta { color: var(--muted); font-size: 12.5px; margin-bottom: 14px; }
.field {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 12px 14px 6px; margin-bottom: 14px;
}
.field-head {
  display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap;
  gap: 4px 14px; margin-bottom: 4px;
}
.field-name { font-weight: 600; font-size: 13.5px; display: flex; align-items: center; gap: 7px; }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex: none; }
.field-stats { color: var(--muted); font-size: 11.5px; font-variant-numeric: tabular-nums; }
.field-stats b { color: var(--text-2); font-weight: 600; }
svg.chart { display: block; width: 100%; height: 150px; overflow: visible; }
.chart-line { fill: none; stroke-width: 1.5; opacity: 0.55; }
.chart-dot { stroke: var(--surface); stroke-width: 1.2; }
.chart-nullmark { stroke: var(--warn); stroke-width: 2; }
.gridline { stroke: var(--grid); stroke-width: 1; }
.axislabel { fill: var(--muted); font-size: 9.5px; }
.endline { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 3 3; }
.tooltip {
  position: fixed; pointer-events: none; z-index: 50; background: var(--surface);
  border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px;
  font-size: 12px; color: var(--text-2); box-shadow: 0 4px 16px rgba(0,0,0,0.18);
  display: none; white-space: nowrap;
}
.tooltip .v { color: var(--text); font-weight: 700; font-size: 13.5px; font-variant-numeric: tabular-nums; }
.tooltip .row { display: flex; gap: 8px; justify-content: space-between; }
.crosshair { stroke: var(--axis); stroke-width: 1; pointer-events: none; }
.legend-note { color: var(--muted); font-size: 11px; margin: -2px 0 16px; }
footer { color: var(--muted); font-size: 11.5px; margin-top: 40px; }
</style>
<div class="wrap">
  <h1>Raw template-match scan</h1>
  <p class="lede">Every changed-crop frame, classified against the digit-template bank, with
  <b>none</b> of 03_extract.py's defenses applied &mdash; no settle-agreement gating, no
  jump-rejection, no confirm-streak recovery, no dedup. This is the classifier's raw signal,
  full temporal resolution, exactly as it comes off <code>cv2.matchTemplate</code>.</p>
  <div class="callout">
    Generated by <b>broadcast/analysis/raw_scan.py</b> + <b>build_report.py</b>. A point is
    plotted whenever a field's crop pixel-differs from the immediately previous frame (the
    only gate kept, for cost &mdash; see raw_scan.py's docstring); it is <i>not</i> production's
    two-consecutive-frames-agree settle check, so single-frame transients that 03_extract.py
    would filter out are visible here as spikes. A <span style="color:var(--warn-text)">&#9679;
    amber tick</span> at the bottom marks a read that failed to parse entirely (e.g. clock
    seconds &ge; 60) &mdash; not a dropped point, its <code>raw</code> string is shown on hover.
  </div>
  <nav class="toc">__TOC__</nav>
  __SECTIONS__
  <footer>Scan window per match follows 03_extract.py's own scan-boundary logic (match_end
    + 5s tail margin when high-confidence audio phases exist, else the 0.85 length fraction)
    &mdash; identical to what production actually reads.</footer>
</div>
<div class="tooltip" id="tt"></div>
<script>
const DATA = __DATA__;
const COLOR = { score: null, clock: "var(--gray)", badge: null };
function colorFor(name, kind) {
  if (kind === "clock") return "var(--gray)";
  return name.startsWith("blue") ? "var(--blue)" : name.startsWith("red") ? "var(--red)" : "var(--gray)";
}
function fmtT(t) {
  const m = Math.floor(t / 60), s = (t % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

function renderChart(svg, field, matchEndSec, duration) {
  const W = 1000, H = 150, PAD_L = 34, PAD_R = 10, PAD_T = 10, PAD_B = 16;
  const plotW = W - PAD_L - PAD_R, plotH = H - PAD_T - PAD_B;
  const pts = field.points;
  const color = colorFor(field.name, field.kind);

  const vals = pts.map(p => p.v).filter(v => v !== null);
  let vmin = Math.min(...vals), vmax = Math.max(...vals);
  if (vmin === vmax) { vmin -= 1; vmax += 1; }
  const pad = (vmax - vmin) * 0.12 || 1;
  vmin -= pad; vmax += pad;

  const xOf = t => PAD_L + (t / duration) * plotW;
  const yOf = v => PAD_T + plotH - ((v - vmin) / (vmax - vmin)) * plotH;

  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("preserveAspectRatio", "none");
  const ns = "http://www.w3.org/2000/svg";
  const mk = (tag, attrs) => {
    const el = document.createElementNS(ns, tag);
    for (const k in attrs) el.setAttribute(k, attrs[k]);
    return el;
  };

  // gridlines: 3 horizontal steps
  for (let i = 0; i <= 2; i++) {
    const v = vmin + (vmax - vmin) * (i / 2);
    const y = yOf(v);
    svg.appendChild(mk("line", { x1: PAD_L, x2: W - PAD_R, y1: y, y2: y, class: "gridline" }));
    const lbl = mk("text", { x: 4, y: y + 3, class: "axislabel" });
    lbl.textContent = field.kind === "clock" ? fmtT(v) : Math.round(v);
    svg.appendChild(lbl);
  }

  if (matchEndSec !== null && matchEndSec <= duration) {
    svg.appendChild(mk("line", { x1: xOf(matchEndSec), x2: xOf(matchEndSec), y1: PAD_T, y2: PAD_T + plotH, class: "endline" }));
  }

  // connecting line across consecutive non-null points
  let d = "";
  pts.forEach(p => {
    if (p.v === null) return;
    const cmd = d === "" ? "M" : "L";
    d += `${cmd}${xOf(p.t).toFixed(1)},${yOf(p.v).toFixed(1)} `;
  });
  if (d) svg.appendChild(mk("path", { d, class: "chart-line", stroke: color }));

  // dots for non-null points, ticks for null points
  pts.forEach(p => {
    if (p.v === null) {
      svg.appendChild(mk("line", { x1: xOf(p.t), x2: xOf(p.t), y1: PAD_T + plotH - 5, y2: PAD_T + plotH, class: "chart-nullmark" }));
    } else {
      svg.appendChild(mk("circle", { cx: xOf(p.t), cy: yOf(p.v), r: 2.6, fill: color, class: "chart-dot" }));
    }
  });

  // hover layer: crosshair snapping to nearest point by t
  const hit = mk("rect", { x: PAD_L, y: 0, width: plotW, height: H, fill: "transparent" });
  svg.appendChild(hit);
  const cross = mk("line", { class: "crosshair", y1: PAD_T, y2: PAD_T + plotH, style: "display:none" });
  svg.appendChild(cross);
  const tt = document.getElementById("tt");

  hit.addEventListener("pointermove", e => {
    const rect = svg.getBoundingClientRect();
    const xFrac = (e.clientX - rect.left) / rect.width;
    const t = (xFrac * W - PAD_L) / plotW * duration;
    let best = null, bestDist = Infinity;
    for (const p of pts) {
      const dist = Math.abs(p.t - t);
      if (dist < bestDist) { bestDist = dist; best = p; }
    }
    if (!best) return;
    const px = xOf(best.t) / W * rect.width;
    cross.setAttribute("x1", xOf(best.t));
    cross.setAttribute("x2", xOf(best.t));
    cross.style.display = "";
    tt.style.display = "block";
    tt.style.left = (rect.left + px + 12) + "px";
    tt.style.top = (rect.top + rect.height / 2 - 20) + "px";
    tt.innerHTML = "";
    const row1 = document.createElement("div"); row1.className = "row";
    const valSpan = document.createElement("span"); valSpan.className = "v";
    valSpan.textContent = best.v === null ? "unparsed" : (field.kind === "clock" ? fmtT(best.v) : best.v);
    row1.appendChild(document.createTextNode(fmtT(best.t) + "  "));
    row1.appendChild(valSpan);
    const row2 = document.createElement("div"); row2.className = "row";
    row2.textContent = `raw="${best.raw}"  score=${best.s.toFixed(2)}  glyphs=${best.n}`;
    tt.appendChild(row1); tt.appendChild(row2);
  });
  hit.addEventListener("pointerleave", () => { tt.style.display = "none"; cross.style.display = "none"; });
}

for (const [matchName, m] of Object.entries(DATA)) {
  for (const field of m.fields) {
    const svg = document.getElementById(`chart-${matchName}-${field.name}`);
    if (svg) renderChart(svg, field, m.match_end_sec, m.duration_sec);
  }
}
</script>
"""

FIELD_TPL = """
    <div class="field">
      <div class="field-head">
        <span class="field-name"><span class="dot" style="background:{color_var}"></span>{name}</span>
        <span class="field-stats">{n} reads &middot; <b>{n_distinct_raw}</b> distinct strings &middot;
          range <b>{vrange}</b> &middot; worst score <b>{worst_score_min}</b> &middot;
          {n_null} unparsed</span>
      </div>
      <svg class="chart" id="chart-{match}-{name}"></svg>
    </div>"""

SECTION_TPL = """
  <section class="match" id="{match}">
    <h2>{match}</h2>
    <div class="match-meta">{duration_sec}s scanned &middot; scan bound: {hi_bound_source} &middot; {fps:.2f} fps</div>{fields_html}
  </section>"""


def color_var(name, kind):
    if kind == "clock":
        return "var(--gray)"
    return "var(--blue)" if name.startswith("blue") else "var(--red)" if name.startswith("red") else "var(--gray)"


def render(matches: dict) -> str:
    toc = " &middot; ".join(f'<a href="#{m}">{m}</a>' for m in matches)
    sections = []
    for match, m in matches.items():
        fields_html = ""
        for f in m["fields"]:
            vrange = f"{f['vmin']}–{f['vmax']}" if f["vmin"] is not None else "n/a"
            fields_html += FIELD_TPL.format(
                color_var=color_var(f["name"], f["kind"]), name=f["name"],
                n=f["n"], n_distinct_raw=f["n_distinct_raw"], vrange=vrange,
                worst_score_min=f["worst_score_min"], n_null=f["n_null"],
                match=match,
            )
        sections.append(SECTION_TPL.format(
            match=match, duration_sec=m["duration_sec"], hi_bound_source=m["hi_bound_source"],
            fps=m["fps"], fields_html=fields_html,
        ))
    html = TEMPLATE.replace("__TOC__", toc).replace("__SECTIONS__", "".join(sections))
    html = html.replace("__DATA__", json.dumps(
        {m: {"match_end_sec": d["match_end_sec"], "duration_sec": d["duration_sec"], "fields": d["fields"]}
         for m, d in matches.items()}
    ))
    return html


def main():
    matches = load_matches()
    if not matches:
        raise SystemExit(f"[error] no raw scan data under {RAW_DIR} -- run raw_scan.py first")
    OUT.write_text(render(matches), encoding="utf-8")
    print(f"[build] {len(matches)} matches -> {OUT}")


if __name__ == "__main__":
    main()
