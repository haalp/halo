"""Render WRITEUP.md into index.html for the Hugging Face Space (python space/build.py, needs `markdown`)."""

from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
page = (HERE / "index.html").read_text()
head, rest = page.split("<main>", 1)
_, tail = rest.split("</main>", 1)
body = markdown.markdown((HERE.parent / "WRITEUP.md").read_text(), extensions=["tables", "fenced_code"])
(HERE / "index.html").write_text(f"{head}<main>\n{body}\n</main>{tail}")
