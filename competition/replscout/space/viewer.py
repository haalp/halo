"""Build trajectories.html for the Space: the base model and replscout on the same tasks, turn by turn, side by side.

    python space/viewer.py --pair "<title>" base.jsonl tuned.jsonl <task id> [--pair ...]

Each pair names two record files (agent.py records) and one task id found in both; the page shows the task, then
each model's turns: what it wrote, the code it ran and what the REPL answered, and how the episode ended. The
records are embedded in the page, so it needs no server.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STYLE = """
:root { color-scheme: light; --fg:#0a0a0a; --muted:#555555; --line:#e4e4e4; --bg:#fff; --code:#f5f5f5; --ok:#1a7f37; --bad:#cf222e; --accent:#0a0a0a; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font: 15px/1.55 "Geist", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1280px; margin: 0 auto; padding: 36px 20px 80px; }
h1 { font-size: 1.7rem; margin: 0 0 .3em; } h2 { font-size: 1.2rem; margin: 2em 0 .5em; }
a { color: var(--accent); } .muted { color: var(--muted); }
nav button { font: inherit; padding: 6px 12px; margin: 0 6px 6px 0; border: 1px solid var(--line); border-radius: 8px; font-family: "Geist Mono", ui-monospace, Menlo, monospace; font-size: 13px; background: none; color: var(--fg); cursor: pointer; }
nav button.on { background: var(--fg); color: var(--bg); }
.task { background: var(--code); border-radius: 8px; padding: 12px 14px; white-space: pre-wrap; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 14px; }
@media (max-width: 860px) { .cols { grid-template-columns: 1fr; } }
.col h3 { font-size: 1rem; margin: 0 0 8px; }
.end { font-weight: 600; } .ok { color: var(--ok); } .bad { color: var(--bad); }
.turn { border-left: 3px solid var(--line); padding: 2px 0 2px 10px; margin: 10px 0; }
.say { white-space: pre-wrap; } pre { background: var(--code); padding: 8px 10px; border-radius: 6px; overflow-x: auto; margin: 6px 0; font-size: .85rem; }
.out { color: var(--muted); max-height: 220px; overflow: auto; }
"""
KEEP = r"""<script>
// A private Space signs the page address; carry that signature to the other pages of the Space.
(() => { if (!location.hostname.endsWith(".hf.space") || !location.search) return;
  document.querySelectorAll("a[href]").forEach(a => { const h = a.getAttribute("href");
    if (/^(\.\/)?[\w.-]+\.html$/.test(h)) a.setAttribute("href", h + location.search); }); })();
</script>
"""
SCRIPT = """
const pairs = JSON.parse(document.getElementById('data').textContent);
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function column(name, r) {
  let out = `<div class="col"><h3>${esc(name)}</h3><div class="end ${r.success ? 'ok' : 'bad'}">${r.success ? 'solved' : 'not solved'}`
    + ` &middot; ${r.python_calls} python calls &middot; ended: ${esc(r.end)}</div>`;
  const msgs = r.messages.filter(m => m.role === 'assistant' || m.role === 'tool');
  for (const m of msgs) {
    if (m.role === 'assistant') {
      out += '<div class="turn">';
      if (m.content) out += `<div class="say">${esc(m.content)}</div>`;
      for (const c of (m.tool_calls || [])) {
        let a = c.function.arguments; try { a = typeof a === 'string' ? JSON.parse(a) : a; } catch (e) {}
        out += c.function.name === 'python' ? `<pre>${esc(a.code ?? JSON.stringify(a))}</pre>` : `<pre>submit(${esc(JSON.stringify(a))})</pre>`;
      }
      out += '</div>';
    } else {
      out += `<pre class="out">${esc(m.content)}</pre>`;
    }
  }
  return out + '</div>';
}
function show(i) {
  const p = pairs[i];
  document.querySelectorAll('nav button').forEach((b, j) => b.classList.toggle('on', i === j));
  document.getElementById('view').innerHTML = `<p class="muted">${esc(p.note)}</p><div class="task">${esc(p.task)}</div>`
    + `<div class="cols">${column('Base: Ministral 3 8B Instruct', p.base)}${column('replscout', p.tuned)}</div>`;
}
document.querySelector('nav').innerHTML = pairs.map((p, i) => `<button onclick="show(${i})">${esc(p.title)}</button>`).join('');
show(0);
"""


def load(path: str, task: str) -> dict:
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        if record["id"] == task:
            return {k: record[k] for k in ("success", "python_calls", "end", "messages")}
    raise SystemExit(f"{task} not in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pair", nargs=5, action="append", metavar=("TITLE", "NOTE", "BASE", "TUNED", "TASK"), required=True)
    parser.add_argument("--out", default=str(HERE / "trajectories.html"))
    args = parser.parse_args()
    pairs = []
    for title, note, base, tuned, task in args.pair:
        b, t = load(base, task), load(tuned, task)
        user = next(m["content"] for m in t["messages"] if m["role"] == "user")
        pairs.append({"title": title, "note": note, "task": user, "base": b, "tuned": t})
    data = json.dumps(pairs).replace("</", "<\\/")
    Path(args.out).write_text(
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>replscout: episodes side by side</title><link href=\"https://fonts.googleapis.com/css2?family=Geist:wght@400;600;800&family=Geist+Mono:wght@400;600&display=swap\" rel=\"stylesheet\"><style>{STYLE}</style></head><body><main>"
        "<h1>Episodes side by side</h1><p class=\"muted\">The base model and replscout (the submitted model) on the same task, with the same REPL "
        "and the same tools, greedy decoding. Every python call and every REPL answer is shown. "
        "<a href=\"./explainer.html\">Back to the overview</a> · <a href=\"./index.html\">Writeup</a> · <a href=\"./episodes.html\">All 393 episodes</a></p><nav></nav><div id=\"view\"></div>"
        f"<script type=\"application/json\" id=\"data\">{data}</script><script>{SCRIPT}</script></main>"
        + KEEP + "</body></html>\n")
    print(args.out, len(pairs), "pairs")


if __name__ == "__main__":
    main()
