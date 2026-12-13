"""Build episodes.html for the Space: every episode of the reproduce run, base and replscout side by side.

    python space/explorer.py --base <dir> --tuned <dir>

Each directory holds the four record files `judge_eval.py --seed 1` writes (final, heldout, renamed, real). The
page draws one square per task, marked by which model solved it, and opens both transcripts on a click. REPL
output is cut at 1,500 characters per call; the records are embedded, so the page needs no server.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITES = [("final", "Generated libraries · final"), ("heldout", "Generated libraries · heldout"),
          ("renamed", "Renamed stdlib functions (strict)"), ("real", "Real PyPI packages · realtest2")]
CUT = 1500

STYLE = """
:root { color-scheme: light; --ink:#0a0a0a; --muted:#555; --faint:#8a8a8a; --line:#e4e4e4; --paper:#fff; --soft:#f5f5f5;
  --both:#c9c9c9; --tuned:#0969da; --base:#bc4c00; --mono:"Geist Mono", ui-monospace, Menlo, monospace; }
* { box-sizing: border-box; }
body { margin:0; background:var(--paper); color:var(--ink); font:15px/1.55 "Geist", ui-sans-serif, system-ui, -apple-system, sans-serif; }
main { max-width: 1280px; margin: 0 auto; padding: 36px 20px 80px; }
h1 { font-size: 1.7rem; margin: 0 0 .3em; } a { color: var(--ink); } .muted { color: var(--muted); }
.filters { display:flex; flex-wrap:wrap; gap:6px; margin: 18px 0 6px; }
.filters button { font: 13px var(--mono); padding: 6px 11px; border: 1px solid var(--line); border-radius: 8px; background: none; color: var(--ink); cursor: pointer; }
.filters button.on { background: var(--ink); color: var(--paper); border-color: var(--ink); }
.legend { display:flex; flex-wrap:wrap; gap:16px; font-size:13px; color:var(--muted); margin: 10px 0 4px; }
.sw { display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }
.sw.both { background: var(--both); } .sw.tuned { background: var(--tuned); } .sw.base { background: var(--base); }
.sw.none { background: var(--paper); border: 1px solid var(--faint); }
.suite { margin: 14px 0; } .suite h2 { font: 600 14px var(--mono); margin: 0 0 6px; }
.suite h2 span { color: var(--muted); font-weight: 400; }
.cells { display:flex; flex-wrap:wrap; gap:2px; }
.cell { width: 18px; height: 18px; border-radius: 3px; border: 0; padding: 0; cursor: pointer; position: relative; }
.cell.both { background: var(--both); } .cell.tuned { background: var(--tuned); } .cell.base { background: var(--base); }
.cell.none { background: var(--paper); box-shadow: inset 0 0 0 1px var(--faint); }
.cell.dim { opacity: .12; } .cell.sel { outline: 2px solid var(--ink); outline-offset: 1px; }
.cell.tuned::after { content:""; position:absolute; inset:6px; border-radius:50%; background: var(--paper); }
.cell.base::after { content:""; position:absolute; left:4px; right:4px; top:8px; height:2px; background: var(--paper); }
#tip { position: fixed; pointer-events: none; background: var(--ink); color: var(--paper); font: 12px/1.45 var(--mono); padding: 6px 8px; border-radius: 6px; display: none; z-index: 9; }
#view { margin-top: 26px; border-top: 1px solid var(--line); padding-top: 18px; }
.task { background: var(--soft); border-radius: 8px; padding: 12px 14px; white-space: pre-wrap; }
.cols { display:grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 14px; }
@media (max-width: 860px) { .cols { grid-template-columns: 1fr; } }
.cols > * { min-width: 0; } pre { white-space: pre-wrap; overflow-wrap: anywhere; }
.col h3 { font-size: 1rem; margin: 0 0 6px; } .end { font: 600 13px var(--mono); }
.ok { color: #1a7f37; } .bad { color: #cf222e; }
.turn { padding: 2px 0; margin: 10px 0; }
.say { white-space: pre-wrap; } pre { background: var(--soft); padding: 8px 10px; border-radius: 6px; overflow-x: auto; margin: 6px 0; font: 12.5px/1.5 var(--mono); }
.out { color: var(--muted); max-height: 220px; overflow: auto; scrollbar-width: thin; scrollbar-color: #c9c9c9 transparent; }
.nav { display:flex; gap:8px; margin-top: 10px; } .nav button { font: 13px var(--mono); padding: 5px 10px; border:1px solid var(--line); border-radius: 8px; background:none; cursor:pointer; }
"""
KEEP = r"""<script>
// A private Space signs the page address; carry that signature to the other pages of the Space.
(() => { if (!location.hostname.endsWith(".hf.space") || !location.search) return;
  document.querySelectorAll("a[href]").forEach(a => { const h = a.getAttribute("href");
    if (/^(\.\/)?[\w.-]+\.html$/.test(h)) a.setAttribute("href", h + location.search); }); })();
</script>
"""
SCRIPT = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const KIND = {both: 'both solved', tuned: 'only replscout solved', base: 'only the base solved', none: 'neither solved'};
let suite = 'all', kind = 'all', current = -1;
const kindOf = t => t.b.ok && t.r.ok ? 'both' : t.r.ok ? 'tuned' : t.b.ok ? 'base' : 'none';
D.tasks.forEach(t => t.kind = kindOf(t));
function counts(list) { const c = {both:0,tuned:0,base:0,none:0}; list.forEach(t => c[t.kind]++); return c; }
function filters() {
  const sb = [['all','All suites'], ...D.suites.map(([k, l]) => [k, l])].map(([k, l]) => `<button data-s="${k}" class="${suite===k?'on':''}">${esc(l)}</button>`).join('');
  const kb = [['all','Every outcome'], ...Object.entries(KIND)].map(([k, l]) => `<button data-k="${k}" class="${kind===k?'on':''}">${esc(l)}</button>`).join('');
  document.getElementById('filters').innerHTML = sb + '<span style="width:100%"></span>' + kb;
  document.querySelectorAll('[data-s]').forEach(b => b.onclick = () => { suite = b.dataset.s; draw(); });
  document.querySelectorAll('[data-k]').forEach(b => b.onclick = () => { kind = b.dataset.k; draw(); });
}
const tip = document.getElementById('tip');
function draw() {
  filters();
  document.getElementById('grid').innerHTML = D.suites.filter(([k]) => suite === 'all' || suite === k).map(([k, label]) => {
    const list = D.tasks.map((t, i) => [t, i]).filter(([t]) => t.s === k);
    const c = counts(list.map(([t]) => t)), n = list.length;
    const pct = x => (100 * x / n).toFixed(1);
    return `<div class="suite"><h2>${esc(label)} <span>· ${n} tasks · base ${pct(c.both + c.base)}% · replscout ${pct(c.both + c.tuned)}% · only replscout ${c.tuned} · only base ${c.base}</span></h2><div class="cells">`
      + list.map(([t, i]) => `<button class="cell ${t.kind}${kind !== 'all' && t.kind !== kind ? ' dim' : ''}${i === current ? ' sel' : ''}" data-i="${i}" aria-label="${esc(t.id)}: ${KIND[t.kind]}"></button>`).join('')
      + '</div></div>';
  }).join('');
  document.querySelectorAll('.cell').forEach(c => {
    const t = D.tasks[+c.dataset.i];
    c.onclick = () => show(+c.dataset.i);
    c.onmousemove = e => { tip.innerHTML = `${esc(t.id)} · ${KIND[t.kind]}<br>base ${t.b.calls} calls · replscout ${t.r.calls} calls`; tip.style.display = 'block'; tip.style.left = Math.min(e.clientX + 12, innerWidth - 260) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; };
    c.onmouseleave = () => tip.style.display = 'none';
  });
}
function column(name, r) {
  let out = `<div class="col"><h3>${esc(name)}</h3><div class="end ${r.ok ? 'ok' : 'bad'}">${r.ok ? 'solved' : 'not solved'} · ${r.calls} python calls · submitted ${esc(r.sub ?? 'nothing')} · ended: ${esc(r.end)}</div>`;
  for (const m of r.m) {
    if (m[0] === 'a') {
      out += '<div class="turn">' + (m[1] ? `<div class="say">${esc(m[1])}</div>` : '');
      for (const [n, a] of m[2]) out += n === 'python' ? `<pre>${esc(a)}</pre>` : `<pre>${esc(n)}(${esc(a)})</pre>`;
      out += '</div>';
    } else out += `<pre class="out">${esc(m[1])}</pre>`;
  }
  return out + '</div>';
}
function visible() { return D.tasks.map((t, i) => [t, i]).filter(([t]) => (suite === 'all' || t.s === suite) && (kind === 'all' || t.kind === kind)).map(([, i]) => i); }
function show(i) {
  current = i; draw();
  const t = D.tasks[i], v = visible(), at = v.indexOf(i);
  document.getElementById('view').innerHTML = `<p class="muted">${esc(t.id)} · ${esc(D.suites.find(([k]) => k === t.s)[1])} · ${KIND[t.kind]} · expected answer ${esc(t.exp)}</p>`
    + `<div class="task">${esc(t.task)}</div><div class="nav"><button id="prev">← previous</button><button id="next">next →</button></div>`
    + `<div class="cols">${column('Base: Ministral 3 8B Instruct', t.b)}${column('replscout', t.r)}</div>`;
  document.getElementById('prev').onclick = () => show(v[(at - 1 + v.length) % v.length] ?? i);
  document.getElementById('next').onclick = () => show(v[(at + 1) % v.length] ?? i);
  document.getElementById('view').scrollIntoView({behavior: 'smooth', block: 'start'});
}
draw();
"""


def slim(record: dict, strict: bool) -> dict:
    messages = []
    for m in record["messages"]:
        if m["role"] == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                args = c["function"]["arguments"]
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except json.JSONDecodeError:
                    pass
                if isinstance(args, dict):
                    args = args.get("code") if c["function"]["name"] == "python" and "code" in args else json.dumps(args)
                calls.append([c["function"]["name"], str(args)])
            messages.append(["a", m.get("content") or "", calls])
        elif m["role"] == "tool":
            text = str(m.get("content") or "")
            messages.append(["t", text if len(text) <= CUT else text[:CUT] + f"\n[... {len(text) - CUT} more characters]"])
    ok = record["strict_success"] if strict else record["success"]
    return {"ok": bool(ok), "calls": record["python_calls"], "end": record["end"], "sub": record["submitted"], "m": messages}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--tuned", required=True)
    parser.add_argument("--out", default=str(HERE / "episodes.html"))
    args = parser.parse_args()
    tasks = []
    for suite, _ in SUITES:
        base = {r["id"]: r for r in map(json.loads, Path(args.base, f"{suite}-seed1.jsonl").read_text().splitlines())}
        tuned = {r["id"]: r for r in map(json.loads, Path(args.tuned, f"{suite}-seed1.jsonl").read_text().splitlines())}
        if base.keys() != tuned.keys():
            raise SystemExit(f"{suite}: the two runs hold different tasks")
        for task in sorted(tuned):
            t = tuned[task]
            text = next(m["content"] for m in t["messages"] if m["role"] == "user")
            tasks.append({"id": task, "s": suite, "task": text, "exp": t["expected"],
                          "b": slim(base[task], suite == "renamed"), "r": slim(t, suite == "renamed")})
    data = json.dumps({"suites": SUITES, "tasks": tasks}, separators=(",", ":")).replace("</", "<\\/")
    Path(args.out).write_text(
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>All episodes · replscout</title><link href=\"https://fonts.googleapis.com/css2?family=Geist:wght@400;600;800&family=Geist+Mono:wght@400;600&display=swap\" rel=\"stylesheet\">"
        f"<style>{STYLE}</style></head><body><main><h1>All {len(tasks)} episodes</h1>"
        "<p class=\"muted\">Every task of the reproduce command (<code>judge_eval.py --seed 1</code>), played by the base model and by "
        "replscout with the same REPL, tools and 12 turns, greedy decoding. One square per task; click one to read both transcripts. "
        "<a href=\"./explainer.html\">Back to the overview</a> · <a href=\"./index.html\">Writeup</a></p>"
        "<div class=\"legend\"><span><i class=\"sw both\"></i>both solved</span><span><i class=\"sw tuned\"></i>only replscout (dot)</span>"
        "<span><i class=\"sw base\"></i>only the base (bar)</span><span><i class=\"sw none\"></i>neither</span></div>"
        "<div id=\"filters\" class=\"filters\"></div><div id=\"grid\"></div><div id=\"view\"><p class=\"muted\">Pick a square.</p></div><div id=\"tip\"></div>"
        f"<script type=\"application/json\" id=\"data\">{data}</script><script>{SCRIPT}</script></main>" + KEEP + "</body></html>\n")
    print(args.out, len(tasks), "tasks", Path(args.out).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
