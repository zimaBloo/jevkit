"""A self-contained HTML page for a :class:`~jevkit.bench.BenchReport`.

No scripts, fonts or images are loaded from anywhere: the page is one file that opens
offline and can be shared as it is. ``render_html(report)`` returns a complete document;
``fragment=True`` leaves out the ``<!doctype>``/``<html>``/``<head>``/``<body>`` wrapper for
hosts that add their own (the page then starts with its ``<title>`` and ``<style>``).
"""

from __future__ import annotations

import html
import math
import time
from collections.abc import Sequence
from typing import Any

from .bench import JEV, TUNED_DOCS, BenchReport, BenchRow, api_model

#: Series colours (light, dark), checked for colour-vision separation; Jev is always first.
SERIES = [("#0a66d8", "#4a8fe8"), ("#c2570c", "#d9772b"), ("#0e8a74", "#22a386"),
          ("#8b3fd9", "#a37aeb")]

_CSS = """
/* Layout: one reading column; summary first, then the evidence for it, then the raw rows. */
:root {
  --bg: #f3f5f9; --surface: #ffffff; --ink: #101521; --ink-2: #4a5263; --ink-3: #5f6778;
  --line: rgba(16, 21, 33, 0.10); --track: rgba(96, 108, 132, 0.16);
  --good: #11733a; --good-soft: rgba(47, 180, 95, 0.16);
  --bad: #c4122a; --bad-soft: rgba(236, 59, 79, 0.13);
  --warn: #8a4b00; --warn-soft: rgba(255, 159, 10, 0.20);
  --s0: %(s0l)s; --s1: %(s1l)s; --s2: %(s2l)s; --s3: %(s3l)s;
  --font: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, "Segoe UI", Roboto,
    "Helvetica Neue", Arial, sans-serif;
  --font-display: -apple-system, BlinkMacSystemFont, "SF Pro Display", system-ui, "Segoe UI",
    Roboto, sans-serif;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0b0e16; --surface: #141925; --ink: #f2f4f8; --ink-2: #b4bccb; --ink-3: #9aa3b4;
  --line: rgba(255, 255, 255, 0.10); --track: rgba(160, 172, 196, 0.18);
  --good: #5fd38a; --good-soft: rgba(47, 180, 95, 0.20);
  --bad: #ff6b7c; --bad-soft: rgba(236, 59, 79, 0.20);
  --warn: #ffbd5c; --warn-soft: rgba(255, 170, 40, 0.18);
  --s0: %(s0d)s; --s1: %(s1d)s; --s2: %(s2d)s; --s3: %(s3d)s; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #0b0e16; --surface: #141925; --ink: #f2f4f8; --ink-2: #b4bccb; --ink-3: #9aa3b4;
  --line: rgba(255, 255, 255, 0.10); --track: rgba(160, 172, 196, 0.18);
  --good: #5fd38a; --good-soft: rgba(47, 180, 95, 0.20);
  --bad: #ff6b7c; --bad-soft: rgba(236, 59, 79, 0.20);
  --warn: #ffbd5c; --warn-soft: rgba(255, 170, 40, 0.18);
  --s0: %(s0d)s; --s1: %(s1d)s; --s2: %(s2d)s; --s3: %(s3d)s; color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 var(--font);
  -webkit-font-smoothing: antialiased; }
main { max-width: 1040px; margin: 0 auto; padding-block: 40px 64px;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 40px; }
h1, h2, h3 { font-family: var(--font-display); text-wrap: balance; margin: 0; }
h1 { font-size: clamp(28px, 4vw, 38px); font-weight: 650; letter-spacing: -0.025em;
  line-height: 1.1; }
h2 { font-size: 21px; font-weight: 640; letter-spacing: -0.015em; }
h3 { font-size: 15px; font-weight: 620; }
p { margin: 0; max-width: 68ch; }
.eyebrow { font-size: 12px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--ink-3); }
.muted { color: var(--ink-2); }
.small { font-size: 13px; }
section { display: grid; gap: 16px; min-width: 0; }
header { display: grid; gap: 12px; }
.meta { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: var(--ink-2); }
.meta b { color: var(--ink); font-weight: 600; }
.findings { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }
.finding { background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
  padding: 16px 18px; display: grid; gap: 6px; align-content: start; min-width: 0; }
.finding .big { font-family: var(--font-display); font-size: 30px; font-weight: 650;
  letter-spacing: -0.02em; line-height: 1.1; font-variant-numeric: tabular-nums; }
.finding p { font-size: 14px; color: var(--ink-2); }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
  padding: 18px; display: grid; gap: 14px; min-width: 0; }
.scroll { overflow-x: auto; }
table { width: 100%%; border-collapse: collapse; font-size: 14px;
  font-variant-numeric: tabular-nums; }
th { text-align: left; font-weight: 600; font-size: 12px; color: var(--ink-3);
  letter-spacing: 0.02em; padding: 8px 10px; border-bottom: 1px solid var(--line);
  white-space: nowrap; }
td { padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
td.num, th.num { text-align: right; white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
.sys { display: inline-flex; align-items: center; gap: 8px; font-weight: 600;
  white-space: nowrap; }
.dot { width: 10px; height: 10px; border-radius: 3px; flex: none; }
.barcell { min-width: 150px; }
.bar { position: relative; height: 8px; border-radius: 4px; background: var(--track);
  overflow: hidden; }
.bar > i { position: absolute; inset: 0 auto 0 0; border-radius: 4px; }
.pair { display: grid; grid-template-columns: minmax(90px, 160px) 1fr; gap: 6px 14px;
  align-items: center; font-size: 13px; }
.pair .bars { display: grid; gap: 4px; min-width: 0; }
.pair .line { display: grid; grid-template-columns: 1fr 52px; gap: 8px; align-items: center; }
.pair .line span { text-align: right; font-variant-numeric: tabular-nums; color: var(--ink-2); }
.stack { display: flex; gap: 2px; height: 14px; border-radius: 5px; overflow: hidden; }
.stack > i { display: block; height: 100%%; min-width: 2px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: var(--ink-2); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.h2h { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
.kv { display: grid; grid-template-columns: auto 1fr; gap: 4px 16px; font-size: 14px; }
.kv dt { color: var(--ink-2); } .kv dd { margin: 0; font-variant-numeric: tabular-nums; }
.charts { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  align-items: start; }
svg text { fill: var(--ink-2); font: 11px var(--font); }
svg .axis { stroke: var(--line); }
svg .diag { stroke: var(--ink-3); stroke-dasharray: 3 4; }
.mark { display: inline-flex; align-items: center; gap: 4px; padding: 1px 7px; border-radius: 6px;
  font-size: 13px; white-space: nowrap; }
.ok { background: var(--good-soft); color: var(--good); }
.no { background: var(--bad-soft); color: var(--bad); }
.unsure { background: var(--warn-soft); color: var(--warn); }
.q { min-width: 260px; max-width: 420px; }
.q small { display: block; color: var(--ink-3); font-size: 12px; margin-top: 2px; }
details { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; }
details > summary { cursor: pointer; padding: 14px 18px; font-weight: 600; }
details > summary:focus-visible { outline: 3px solid var(--s0); outline-offset: 2px;
  border-radius: 12px; }
details > .inner { padding: 0 18px 18px; display: grid; gap: 12px; }
details.flat { background: none; border: 0; border-radius: 0; }
details.flat > summary { padding: 0; font-weight: 600; font-size: 13px; color: var(--ink-2); }
details.flat > .pair { margin-top: 10px; }
ul.notes { margin: 0; padding-left: 18px; color: var(--ink-2); font-size: 14px; display: grid;
  gap: 4px; }
code { font-family: var(--mono); font-size: 12.5px; }
@media (max-width: 560px) {
  .pair { grid-template-columns: 1fr; } .finding .big { font-size: 26px; } }
"""


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _pct(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{value * 100:.{digits}f}%"


def _money(value: float | None) -> str:
    if value is None:
        return "–"
    if value == 0:
        return "$0"
    if value < 0.001:
        return f"${value:.6f}".rstrip("0")
    if value < 1:
        return f"${value:.4f}".rstrip("0")
    return f"${value:,.2f}"


def _secs(value: float | None) -> str:
    return "–" if value is None else f"{value:.1f} s"


def _short(name: str) -> str:
    return "Jev" if name == JEV else name.rsplit("/", 1)[-1]


def _ci(interval: list[float] | None) -> str:
    """A 95% interval as a small "±" note, or nothing."""
    if not interval:
        return ""
    low, high = interval
    return f" <span class='muted small' title='95% interval {low * 100:.1f}–{high * 100:.1f}%'>" \
           f"±{(high - low) * 50:.1f}</span>"


def _sure_pct(report: BenchReport) -> str:
    return f"{float(report.options.get('sure_threshold') or 0.9) * 100:.0f}%"


def _times(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "–"
    return f"{value:,.0f}×" if value >= 10 else f"{value:.1f}×"


class _Colors:
    def __init__(self, systems: Sequence[str]) -> None:
        bases = list(dict.fromkeys(api_model(name) for name in systems))
        self.index = {name: bases.index(api_model(name)) % len(SERIES) for name in systems}

    def var(self, name: str) -> str:
        return f"var(--s{self.index.get(name, 0)})"

    def dot(self, name: str) -> str:
        return f'<i class="dot" style="background:{self.var(name)}"></i>'

    def sys(self, name: str) -> str:
        return f'<span class="sys">{self.dot(name)}{_e(_short(name))}</span>'


def _radius(n: int, total: int) -> float:
    """Dot radius for a calibration bin holding ``n`` of ``total`` answers."""
    return 3 + 5 * math.sqrt(n / max(1, total))


def _bar(fraction: float | None, color: str) -> str:
    width = 0.0 if fraction is None else max(0.0, min(1.0, fraction)) * 100
    return f'<div class="bar"><i style="width:{width:.1f}%;background:{color}"></i></div>'


def _mark(correct: bool, text: str) -> str:
    symbol = "✓" if correct else "✗"
    return f'<span class="mark {"ok" if correct else "no"}">{symbol} {_e(text)}</span>'


# -- sections ----------------------------------------------------------------------------

def _header(report: BenchReport, m: dict[str, Any],
            heading: str = "Jev and frontier LLMs on the same drawing questions") -> str:
    docs = sorted({row.doc for row in report.rows})
    when = time.strftime("%d %b %Y", time.localtime(report.started))
    models = ", ".join(_short(x) for x in report.llms) or "none"
    reasoning = report.options.get("reasoning")
    return f"""
<header>
  <span class="eyebrow">jevkit benchmark · {_e(when)}</span>
  <h1>{_e(heading)}</h1>
  <p class="muted">Every system read the same page (its text layer and its image) and picked
  from the same options. Afterwards Jev graded the LLMs' answers, and a right and a wrong answer
  to every question, without seeing the answer key.</p>
  <div class="meta">
    <span><b>{m['questions']}</b> questions</span>
    <span><b>{report.options.get('pages', '–')}</b> pages in <b>{len(docs)}</b>
      drawing {'set' if len(docs) == 1 else 'sets'}</span>
    <span>LLMs: <b>{_e(models)}</b>{f' (reasoning {_e(reasoning)})' if reasoning else ''}</span>
    <span>LLM pages: <b>{report.options.get('llm_pages_answered', 0)}</b></span>
    <span>Spent: <b>{_money(m['cost_usd'])}</b></span>
  </div>
</header>"""


def _findings(report: BenchReport, m: dict[str, Any]) -> str:
    cards = []
    jev = m["systems"][JEV]
    cards.append(f"""<div class="finding"><span class="eyebrow">Jev on every question</span>
      <span class="big">{_pct(jev['accuracy'])}</span>
      <p>{jev['correct']} of {jev['answered']} right; {jev['wrong_but_sure']} wrong while sure
      ({_sure_pct(report)}+).</p></div>""")
    for model, h in m["head_to_head"].items():
        if not h["questions"]:
            continue
        diff = (h["jev_accuracy"] or 0) - (h["llm_accuracy"] or 0)
        verdict = ("level with" if abs(diff) < 0.005 else
                   f"{abs(diff) * 100:.1f} points {'ahead of' if diff > 0 else 'behind'}")
        speed = (h["llm_median_seconds"] / h["jev_median_seconds"]
                 if h["llm_median_seconds"] and h["jev_median_seconds"] else None)
        cards.append(f"""<div class="finding"><span class="eyebrow">Jev vs {_e(_short(model))}
          </span><span class="big">{_pct(h['jev_accuracy'])} vs {_pct(h['llm_accuracy'])}</span>
          <p>On the same {h['questions']} questions Jev is {verdict} {_e(_short(model))}, which
          cost {_times(h['cost_ratio'])} as much and took {_times(speed)} as long per page.</p>
          </div>""")
    judge = m["judge"]
    wrong = judge.get("wrong")
    if wrong:
        cards.append(f"""<div class="finding"><span class="eyebrow">Jev as a judge</span>
          <span class="big">{_pct(wrong['wrong_flagged'])}</span>
          <p>of wrong answers were failed or sent to review, without the key;
          {wrong['wrong_passed_sure']} of {wrong['wrong_answers']} passed while sure.</p></div>""")
    return f'<section><div class="findings">{"".join(cards)}</div></section>'


def _systems(report: BenchReport, m: dict[str, Any], colors: _Colors) -> str:
    rows = []
    for name, s in m["systems"].items():
        if not s["asked"]:
            continue
        ece = s["calibration"]["ece"]
        rows.append(f"""<tr><td>{colors.sys(name)}</td>
          <td class="num">{s['answered']}</td>
          <td class="barcell">{_bar(s['accuracy'], colors.var(name))}</td>
          <td class="num">{_pct(s['accuracy'])}{_ci(s.get('accuracy_ci'))}</td>
          <td class="num">{_pct(s['accuracy_when_sure'])}</td>
          <td class="num">{s['wrong_but_sure']}</td>
          <td class="num">{'–' if ece is None else f'{ece:.3f}'}</td>
          <td class="num">{_money(s['cost_per_question'])}</td>
          <td class="num">{_secs(s['median_request_seconds'])}</td></tr>""")
    return f"""
<section>
  <h2>Every system</h2>
  <p class="muted small">Jev answered every question; the LLMs answered the pages the spending
  cap allowed, so compare them head to head below. "±" is the half-width of the 95% interval.
  "When sure" counts answers given with {_sure_pct(report)} or more confidence. ECE is the gap
  between stated confidence and accuracy (0 is perfect). Time is one request per page.</p>
  <div class="panel scroll"><table>
    <thead><tr><th>System</th><th class="num">Answered</th><th>Accuracy</th><th class="num"></th>
    <th class="num">When sure</th><th class="num">Wrong but sure</th><th class="num">ECE</th>
    <th class="num">Cost / question</th><th class="num">Median request</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
</section>"""


def _head_to_head(report: BenchReport, m: dict[str, Any], colors: _Colors) -> str:
    panels = []
    for model, h in m["head_to_head"].items():
        n = h["questions"]
        if not n:
            continue
        parts = [("both right", h["both_right"], "var(--good)"),
                 ("only Jev right", h["only_jev_right"], colors.var(JEV)),
                 (f"only {_short(model)} right", h["only_llm_right"], colors.var(model)),
                 ("both wrong", h["both_wrong"], "var(--bad)")]
        stack = "".join(
            f'<i style="width:{count / n * 100:.2f}%;background:{color}" '
            f'title="{_e(label)}: {count}"></i>' for label, count, color in parts if count)
        legend = "".join(
            f'<span><i class="dot" style="background:{color}"></i>{_e(label)} {count}</span>'
            for label, count, color in parts)
        kinds = _pairs(h["by_kind"], colors, model, _KIND_NAMES)
        levels = _pairs(h["by_level"], colors, model)
        speed = (h["llm_median_seconds"] / h["jev_median_seconds"]
                 if h["llm_median_seconds"] and h["jev_median_seconds"] else None)
        outcomes = _e(", ".join(f"{lbl} {c}" for lbl, c, _ in parts))
        panels.append(f"""
<div class="panel">
  <h3>{colors.sys(JEV)} &nbsp;vs&nbsp; {colors.sys(model)}</h3>
  <dl class="kv">
    <dt>Same questions</dt><dd>{n}</dd>
    <dt>Accuracy</dt><dd>Jev {_pct(h['jev_accuracy'])} · {_e(_short(model))}
      {_pct(h['llm_accuracy'])}</dd>
    <dt>Wrong but sure</dt><dd>Jev {h['jev_wrong_but_sure']} · {_e(_short(model))}
      {h['llm_wrong_but_sure']}</dd>
    <dt>Same answer</dt><dd>{_pct(h['agreement'])}</dd>
    <dt>Cost</dt><dd>Jev {_money(h['jev_cost'])} · {_e(_short(model))} {_money(h['llm_cost'])}
      ({_times(h['cost_ratio'])})</dd>
    <dt>Median request</dt><dd>Jev {_secs(h['jev_median_seconds'])} · {_e(_short(model))}
      {_secs(h['llm_median_seconds'])} ({_times(speed)})</dd>
  </dl>
  <div class="stack" role="img" aria-label="Outcomes: {outcomes}">
    {stack}</div>
  <div class="legend">{legend}</div>
  <div class="eyebrow">Accuracy by question type · Jev first</div>
  <div class="pair">{kinds}</div>
  <details class="flat"><summary>By question level</summary>
    <div class="pair">{levels}</div></details>
</div>""")
    if not panels:
        return ""
    return f"""<section><h2>Head to head</h2>
  <p class="muted small">Only the questions both systems answered.</p>
  <div class="h2h">{''.join(panels)}</div></section>"""


_KIND_NAMES = {"yesno": "yes / no", "choice": "choice", "locate": "locate", "scale": "scale"}


def _pairs(groups: dict[str, Any], colors: _Colors, model: str,
           names: dict[str, str] | None = None) -> str:
    """Two thin bars per group (Jev, then the LLM) with their accuracy."""
    return "".join(
        f"""<span>{_e((names or {}).get(key, key))} <span class="muted">({v['n']})</span></span>
        <div class="bars"><div class="line">{_bar(v['jev'], colors.var(JEV))}
        <span>{_pct(v['jev'], 0)}</span></div><div class="line">
        {_bar(v['llm'], colors.var(model))}<span>{_pct(v['llm'], 0)}</span></div></div>"""
        for key, v in sorted(groups.items(), key=lambda kv: -kv[1]["n"]))


def _reliability(report: BenchReport, m: dict[str, Any], colors: _Colors) -> str:
    width, height, pad = 340, 250, 36
    plot_w, plot_h = width - pad - 24, height - pad - 14

    def xy(conf: float, acc: float) -> tuple[float, float]:
        return pad + conf * plot_w, 14 + (1 - acc) * plot_h

    series = []
    tables = []
    for name, s in m["systems"].items():
        bins = s["calibration"]["bins"]
        if not bins:
            continue
        points = [(*xy(b["confidence"], b["accuracy"]), b) for b in bins]
        path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}"
                        for i, (x, y, _) in enumerate(points))
        dots = "".join(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{_radius(b["n"], s["answered"]):.1f}" '
            f'style="fill:{colors.var(name)};stroke:var(--surface);stroke-width:2">'
            f'<title>{_e(_short(name))}: said {b["confidence"] * 100:.0f}%, right '
            f'{b["accuracy"] * 100:.0f}% ({b["n"]} answers)</title></circle>'
            for x, y, b in points)
        series.append(f'<path d="{path}" fill="none" style="stroke:{colors.var(name)}" '
                      f'stroke-width="2"/>{dots}')
        rows = "".join(f"<tr><td>{b['from']:.1f}–{b['to']:.1f}</td><td class='num'>{b['n']}</td>"
                       f"<td class='num'>{_pct(b['confidence'], 0)}</td>"
                       f"<td class='num'>{_pct(b['accuracy'], 0)}</td></tr>" for b in bins)
        tables.append(f"<h3>{colors.sys(name)}</h3><div class='scroll'><table><thead><tr>"
                      "<th>Confidence</th><th class='num'>Answers</th><th class='num'>Said</th>"
                      f"<th class='num'>Right</th></tr></thead><tbody>{rows}</tbody></table></div>")
    if not series:
        return ""
    ticks = "".join(
        f'<line class="axis" x1="{pad}" x2="{pad + plot_w}" y1="{14 + (1 - t) * plot_h:.1f}" '
        f'y2="{14 + (1 - t) * plot_h:.1f}"/>'
        f'<text x="{pad - 6}" y="{14 + (1 - t) * plot_h + 4:.1f}" '
        f'text-anchor="end">{t * 100:.0f}%</text>'
        f'<text x="{pad + t * plot_w:.1f}" y="{height - 16}" text-anchor="middle">'
        f'{t * 100:.0f}%</text>' for t in (0, 0.5, 1))
    legend = "".join(f"<span>{colors.dot(name)}{_e(_short(name))}</span>"
                     for name, s in m["systems"].items() if s["calibration"]["bins"])
    svg = f"""<svg viewBox="0 0 {width} {height}" width="100%" role="img"
      aria-label="Stated confidence against accuracy per system">
      {ticks}<line class="diag" x1="{pad}" y1="{14 + plot_h}" x2="{pad + plot_w}" y2="14"/>
      {''.join(series)}
      <text x="{pad + plot_w / 2:.0f}" y="{height - 2}"
        text-anchor="middle">stated confidence</text>
    </svg>"""
    return f"""
<section>
  <h2>Does confidence mean anything?</h2>
  <p class="muted small">Each dot is a group of answers with similar stated confidence, placed at
  how often they were right. On the dashed line, "90% sure" means right 90% of the time. Jev's
  confidence is a probability from the model; the LLMs state theirs in words. Most answers sit
  near 100%, so the low bins hold few answers.</p>
  <div class="charts"><div class="panel">{svg}<div class="legend">{legend}</div></div>
  <details><summary>Calibration as a table</summary><div class="inner">{''.join(tables)}</div>
  </details></div>
</section>"""


def _judge(report: BenchReport, m: dict[str, Any]) -> str:
    judge = m["judge"]
    if not judge.get("all"):
        return ""
    labels = {"key": "The correct answer", "wrong": "A wrong answer", "llm": "The LLMs' answers"}
    rows = []
    for name, label in labels.items():
        g = judge.get(name)
        if not g:
            continue
        rows.append(f"""<tr><td>{_e(label)}</td><td class="num">{g['n']}</td>
          <td class="num">{_pct(g['accuracy'])}{_ci(g.get('accuracy_ci'))}</td>
          <td class="num">{_pct(g['sure_share'], 0)}</td>
          <td class="num">{_pct(g['accuracy_when_sure'])}</td>
          <td class="num">{(_pct(g['wrong_flagged']) + _ci(g.get('wrong_flagged_ci')))
                           if g['wrong_answers'] else '–'}</td>
          <td class="num">{g['wrong_passed_sure'] if g['wrong_answers'] else '–'}</td>
          <td class="num">{g['right_failed_sure']}</td>
          <td class="num">{_pct(g['right_sent_to_review'], 0) if g['correct_answers'] else '–'}
          </td></tr>""")
    per_model = "".join(
        f"<li>{_e(_short(name.split(':', 1)[1]))}: "
        + (f"{g['wrong_answers']} wrong answers, {_pct(g['wrong_flagged'], 0)} of them flagged"
           if g['wrong_answers'] else "no wrong answers to catch")
        + f"; {g['right_failed_sure']} right answers failed while sure.</li>"
        for name, g in judge.items() if name.startswith("llm:"))
    return f"""
<section>
  <h2>Jev as a judge, without the answer key</h2>
  <p class="muted small">Jev saw the page and one proposed answer per question, and said whether
  it is correct. "Flagged" means failed or sent to review (certainty below {_sure_pct(report)}),
  so a person or a bigger model would look. The cost of this judging is included in the spend
  above.</p>
  <div class="panel scroll"><table><thead><tr><th>Answer graded</th><th class="num">n</th>
    <th class="num">Accuracy</th><th class="num">Sure</th><th class="num">When sure</th>
    <th class="num">Wrong flagged</th><th class="num">Wrong passed, sure</th>
    <th class="num">Right failed, sure</th><th class="num">Right sent to review</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
  {f'<ul class="notes">{per_model}</ul>' if per_model else ''}
  {_stability(m)}
  {_disagreements(m)}
</section>"""


def _num3(value: float | None) -> str:
    return "–" if value is None else f"{value:.3f}"


def _judge_eval(report: BenchReport, m: dict[str, Any], colors: _Colors) -> str:
    """Jev's probability of correctness as an evaluator: estimate vs truth, filter, calibration."""
    ev = m.get("judge_eval") or {}
    if not ev:
        return ""
    rows = "".join(
        f"<tr><td>{colors.sys(model)}</td><td class='num'>{s['n']}</td>"
        f"<td class='num'>{_pct(s['true_accuracy'])}</td>"
        f"<td class='num'>{_pct(s['estimated_accuracy'])}</td>"
        f"<td class='num'>{(s['estimated_accuracy'] - s['true_accuracy']) * 100:+.1f}</td>"
        f"<td class='num'>{_num3(s['auroc'])}</td>"
        f"<td class='num'>{s['wrong_answers']}</td></tr>"
        for model, s in ev["models"].items())
    a = ev["all"]
    rows += (f"<tr><td><b>All answers</b></td><td class='num'><b>{a['n']}</b></td>"
             f"<td class='num'><b>{_pct(a['true_accuracy'])}</b></td>"
             f"<td class='num'><b>{_pct(a['estimated_accuracy'])}</b></td>"
             f"<td class='num'>{(a['estimated_accuracy'] - a['true_accuracy']) * 100:+.1f}</td>"
             f"<td class='num'><b>{_num3(a['auroc'])}</b></td>"
             f"<td class='num'>{a['wrong_answers']}</td></tr>")
    f = ev["filter"]
    n = f["n"] or 1
    accepted_share = (f["accepted_wrong"] / f["accepted"] * 100) if f["accepted"] else 0.0
    lines = [
        ("All answers, before filtering", f["n"], "100%",
         f"{f['wrong']} ({f['wrong'] / n * 100:.1f}%)"),
        ("<b>Accepted</b> (Jev sure it is right)", f["accepted"],
         f"{f['accepted'] / n * 100:.1f}%",
         f"<b>{f['accepted_wrong']} ({accepted_share:.2f}%)</b>"),
        ("Sent to review (unsure)", f["review"], f"{f['review'] / n * 100:.1f}%",
         str(f["review_wrong"])),
        ("Rejected (Jev sure it is wrong)", f["rejected"], f"{f['rejected'] / n * 100:.1f}%",
         f"{f['rejected'] - f['rejected_right']} wrong, {f['rejected_right']} right"),
    ]
    filt = "".join(f"<tr><td>{label}</td><td class='num'>{count}</td><td class='num'>{share}</td>"
                   f"<td class='num'>{wrong}</td></tr>" for label, count, share, wrong in lines)
    bins = ev["calibration"]["bins"]
    bars = "".join(
        f"""<span>{b['from']:.1f}–{b['to']:.1f} <span class="muted">({b['n']})</span></span>
        <div class="bars"><div class="line">{_bar(b['accuracy'], colors.var(JEV))}
        <span>{_pct(b['accuracy'], 1)}</span></div></div>""" for b in bins)
    return f"""
<section>
  <h2>Jev's yes/no probability as an evaluator</h2>
  <p class="muted small">For every LLM answer Jev was shown the page and asked "Is the proposed
  answer a correct answer to the question according to this material?", without the answer key.
  Its probability of yes is its estimate that the answer is correct. Below: how well that
  estimates each model's accuracy, how well it separates right from wrong answers (AUROC: 1 is
  perfect, 0.5 is chance), and what happens when it is used as a filter
  (sure = {_sure_pct(report)} or more).</p>
  <div class="panel scroll"><table><thead><tr><th>Model (all runs)</th><th class="num">Answers</th>
    <th class="num">True accuracy (key)</th><th class="num">Jev's estimate (p ≥ 0.5)</th>
    <th class="num">Difference (points)</th><th class="num">AUROC</th>
    <th class="num">Wrong answers</th>
    </tr></thead><tbody>{rows}</tbody></table></div>
  <div class="charts">
    <div class="panel scroll"><h3>As a filter</h3><table><thead><tr><th></th>
      <th class="num">Answers</th><th class="num">Share</th><th class="num">Of which wrong</th></tr>
      </thead><tbody>{filt}</tbody></table></div>
    <div class="panel"><h3>Calibration: share right per band of Jev's probability</h3>
      <div class="pair">{bars}</div></div>
  </div>
</section>"""


def _stability(m: dict[str, Any]) -> str:
    parts = []
    st = m.get("judge_stability") or {}
    if st.get("pairs"):
        parts.append(f"<li>Jev graded the same answer text in separate requests {st['pairs']} "
                     f"times; its pass/fail agreed {_pct(st['consistent'])}"
                     f"{_ci(st.get('consistent_ci'))} of the time.</li>")
    for base, r in (m.get("repeats") or {}).items():
        runs = ", ".join(_pct(a) for a in r["accuracy_per_run"])
        spread = (f" (standard deviation {r['accuracy_stdev'] * 100:.1f} points)"
                  if r.get("accuracy_stdev") is not None else "")
        parts.append(f"<li>{_e(_short(base))} answered {r['runs']} times: accuracy per run "
                     f"{runs}{spread}; the same answer in every run for "
                     f"{_pct(r['same_answer_every_run'])} of the {r['questions_in_all_runs']} "
                     "questions all runs answered.</li>")
    return f'<h3>Stability</h3><ul class="notes">{"".join(parts)}</ul>' if parts else ""


def _disagreements(m: dict[str, Any]) -> str:
    items = m.get("judge_disagreements") or []
    if not items:
        return ""
    def source(name: str) -> str:
        return name if name in ("key", "wrong") else _short(name)

    body = "".join(
        f"<tr><td class='q'>{_e(d['question'])}<small>{_e(d['doc'])} p.{d['page']}</small></td>"
        f"<td>{_e(d['expect'])}</td><td>{_e(source(d['source']))}</td><td>{_e(d['answer'])}</td>"
        f"<td>{_mark(d['truth'], 'right' if d['truth'] else 'wrong')}</td>"
        f"<td><span class='mark {'ok' if d['verdict'] == 'pass' else 'no'}'>{_e(d['verdict'])} "
        f"{d['p_pass'] * 100:.0f}%</span></td></tr>" for d in items)
    return f"""<details><summary>Sure verdicts that contradict the key ({len(items)})</summary>
      <div class="inner"><p class="muted small">Each is either a judging mistake by Jev or a wrong
      key entry; both are worth a look.</p><div class="scroll"><table><thead><tr>
      <th>Question</th><th>Key</th><th>Answer from</th><th>Answer</th><th>By the key</th>
      <th>Jev said</th></tr></thead><tbody>{body}</tbody></table></div></div></details>"""


def _by_doc(report: BenchReport, m: dict[str, Any], colors: _Colors) -> str:
    docs = sorted({row.doc for row in report.rows})
    header = "".join(f"<th class='num'>{colors.sys(name)}</th>" for name in report.systems
                     if m["systems"][name]["asked"])
    rows = []
    for doc in docs:
        cells = []
        for name in report.systems:
            if not m["systems"][name]["asked"]:
                continue
            v = m["systems"][name]["by_doc"].get(doc)
            cells.append(f"<td class='num'>{_pct(v['accuracy'])} <span class='muted'>"
                         f"({v['n']})</span></td>" if v else "<td class='num'>–</td>")
        rows.append(f"<tr><td><code>{_e(doc)}</code></td>{''.join(cells)}</tr>")
    tuned = [doc for doc in docs if doc.lower() in TUNED_DOCS]
    caption = "Accuracy (questions answered)."
    if tuned:
        caption += (f" {', '.join(tuned)} is the drawing set jevkit was tuned on; the others "
                    "are new to it.")
    return f"""<section><h2>By drawing set</h2>
  <p class="muted small">{_e(caption)}</p>
  <div class="panel scroll"><table><thead><tr><th>Drawing set</th>{header}</tr></thead>
  <tbody>{''.join(rows)}</tbody></table></div></section>"""


def _row_cells(row: BenchRow, systems: Sequence[str]) -> str:
    cells = []
    for name in systems:
        a = row.answers.get(name)
        if a is None:
            cells.append("<td class='muted'>–</td>")
        elif a.error:
            cells.append("<td><span class='mark unsure'>error</span></td>")
        else:
            if row.kind == "locate":  # the label is not the answer; the box is
                a = a.model_copy(update={"got": "box" if a.detail.get("box") else "no box"})
            conf = ("" if a.confidence is None
                    else f" <span class='muted small'>{a.confidence * 100:.0f}%</span>")
            cells.append(f"<td>{_mark(a.correct, a.got or '—')}{conf}</td>")
    return "".join(cells)


def _question_table(rows: Sequence[BenchRow], systems: Sequence[str], colors: _Colors) -> str:
    head = "".join(f"<th>{colors.sys(name)}</th>" for name in systems)
    body = "".join(
        f"<tr><td class='q'>{_e(row.question)}<small>{_e(row.doc)} p.{row.page} · {_e(row.level)}"
        f" · {_e(row.kind)}</small></td><td>{_e(row.expect)}</td>{_row_cells(row, systems)}</tr>"
        for row in rows)
    return (f"<div class='scroll'><table><thead><tr><th>Question</th><th>Key</th>{head}</tr>"
            f"</thead><tbody>{body}</tbody></table></div>")


def _rows(report: BenchReport, m: dict[str, Any], colors: _Colors) -> str:
    systems = [s for s in report.systems if m["systems"][s]["asked"]]
    llm_rows = [r for r in report.rows if any(x in r.answers for x in report.llms)]
    def key(row: BenchRow, a: Any) -> Any:
        return a.correct if row.kind == "locate" else (a.got.strip().lower(), a.correct)

    differ = [r for r in llm_rows
              if len({key(r, a) for n, a in r.answers.items()
                      if n in systems and a.error is None}) > 1
              or not all(a.correct for a in r.answers.values() if a.error is None)]
    jev_misses = [r for r in report.rows if JEV in r.answers and r.answers[JEV].error is None
                  and not r.answers[JEV].correct]
    suspects = m["suspect_keys"]
    parts = []
    if differ:
        parts.append(f"""<details open><summary>Questions where the systems differ or someone was
          wrong ({len(differ)})</summary><div class="inner">
          {_question_table(differ, systems, colors)}</div></details>""")
    if jev_misses:
        parts.append(f"""<details><summary>Every question Jev got wrong ({len(jev_misses)})
          </summary><div class="inner">{_question_table(jev_misses, systems, colors)}</div>
          </details>""")
    if llm_rows:
        parts.append(f"""<details><summary>Every question the LLMs answered ({len(llm_rows)})
          </summary><div class="inner">{_question_table(llm_rows, systems, colors)}</div>
          </details>""")
    if suspects:
        items = "".join(f"<li><code>{_e(s['id'])}</code>: key “{_e(s['expect'])}”, every system "
                        f"said “{_e(s['systems_say'])}”</li>" for s in suspects)
        parts.append(f"""<details><summary>Answer-key entries to re-check ({len(suspects)})
          </summary><div class="inner"><p class="muted small">At least two systems agreed with
          each other against the key.</p><ul class="notes">{items}</ul></div></details>""")
    if not parts:
        return ""
    return f"<section><h2>The questions</h2>{''.join(parts)}</section>"


def _method(report: BenchReport) -> str:
    notes = "".join(f"<li>{_e(n)}</li>" for n in report.notes)
    opts = report.options
    sets = "".join(f"<li><code>{_e(name)}</code>: {_e(text)}</li>"
                   for name, text in (opts.get("sets") or {}).items() if text)
    return f"""
<section>
  <h2>How this was run</h2>
  <ul class="notes">
    <li>Questions: yes/no, multiple choice and locate, each tied to one page of a drawing set.
      How each set's answer key was made is described with the set below.</li>
    <li>Same material for every system: the page's text layer and a 1568-pixel image of it, the
      question and its options. Each system answered a page's questions in one request.</li>
    <li>Jev model <code>{_e(report.jev_model)}</code>; LLMs through OpenRouter with reasoning
      effort <code>{_e(opts.get('reasoning'))}</code> and a JSON answer format. LLMs answered
      pages in a shuffled order that takes one page from each question set in turn (seed
      {_e(opts.get('seed'))}) until the spending cap ({_money(opts.get('max_cost'))}) was near.</li>
    <li>Judge: for every question Jev graded the correct answer, one wrong option (or the
      opposite yes/no) and each LLM's answer, seeing the page but not the key.</li>
    {notes}
  </ul>
  {f'<h3>Question sets</h3><ul class="notes">{sets}</ul>' if sets else ''}
</section>"""


def _judge_findings(report: BenchReport, m: dict[str, Any]) -> str:
    ev = m.get("judge_eval") or {}
    if not ev:
        return _findings(report, m)
    a, f = ev["all"], ev["filter"]
    gaps = [abs(s["estimated_accuracy"] - s["true_accuracy"]) for s in ev["models"].values()]
    accepted_err = f["accepted_wrong"] / f["accepted"] if f["accepted"] else 0.0
    cards = [
        ("Accuracy estimated without a key", f"within {max(gaps) * 100:.1f} pts",
         f"Jev's estimate of each model's accuracy was within {max(gaps) * 100:.1f} points of the "
         f"truth ({len(gaps)} models, {a['n']} answers)."),
        ("Errors left after filtering", f"{accepted_err * 100:.2f}%",
         f"of the {f['accepted']} answers Jev accepted were wrong, against "
         f"{f['wrong'] / max(1, f['n']) * 100:.1f}% of all answers before filtering."),
        ("Sent to review", f"{f['review'] / max(1, f['n']) * 100:.0f}%",
         f"of answers; {f['accepted'] / max(1, f['n']) * 100:.0f}% were accepted and "
         f"{f['rejected'] / max(1, f['n']) * 100:.0f}% rejected automatically."),
        ("Separates right from wrong", f"AUROC {_num3(a['auroc'])}",
         "1.0 would rank every right answer above every wrong one; 0.5 is chance."),
    ]
    body = "".join(f"""<div class="finding"><span class="eyebrow">{_e(k)}</span>
      <span class="big">{_e(v)}</span><p>{_e(text)}</p></div>""" for k, v, text in cards)
    return f'<section><div class="findings">{body}</div></section>'


def render_html(report: BenchReport, *, fragment: bool = False,
                title: str = "Jev Drawing Benchmark",
                heading: str = "Jev and frontier LLMs on the same drawing questions",
                judge_first: bool = False) -> str:
    """The report as one HTML page (see the module docstring). ``judge_first`` leads with
    Jev as an evaluator of the LLMs' answers (for runs whose point is the judge); Jev's own
    answers then follow as a secondary comparison."""
    m = report.metrics()
    colors = _Colors(report.systems)
    css = _CSS % {f"s{i}{mode}": SERIES[i][j] for i in range(len(SERIES))
                  for j, mode in enumerate("ld")}
    if judge_first:
        sections = [
            _header(report, m, heading), _judge_findings(report, m),
            _judge_eval(report, m, colors), _judge(report, m),
            '<section><h2>Secondary: Jev answering the same questions itself</h2><p class="muted '
            'small">Not the judge test: here Jev answers the questions like the LLMs do, as a '
            'comparison of the two as readers.</p></section>',
            _systems(report, m, colors), _head_to_head(report, m, colors),
            _reliability(report, m, colors), _by_doc(report, m, colors),
            _rows(report, m, colors), _method(report)]
    else:
        sections = [
            _header(report, m, heading), _findings(report, m), _systems(report, m, colors),
            _head_to_head(report, m, colors), _judge(report, m), _judge_eval(report, m, colors),
            _reliability(report, m, colors), _by_doc(report, m, colors),
            _rows(report, m, colors), _method(report)]
    body = "".join(sections)
    head = (f'<title>{_e(title)}</title>\n'
            '<meta name="claude:viewport-fit-sides" content="cover">\n'
            f"<style>{css}</style>\n")
    page = f"{head}<main>{body}</main>\n"
    if fragment:
        return page
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, '
            'viewport-fit=cover">\n'
            f"{head}</head>\n<body>\n<main>{body}</main>\n</body>\n</html>\n")
