"""One page that shows every run: a thumbnail, the question and links to what it made."""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from mythos.lesson.runner import EXPLORE_FILE, OUTPUTS

TEMPLATE = Path(__file__).with_name("gallery.html")
FILE = "index.html"


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # a run that is still going, or was stopped halfway
        return {}
    return data if isinstance(data, dict) else {}


def _card(run_dir: Path) -> str:
    """Everything a person or a model wrote is escaped."""
    manifest, lesson = _read(run_dir / "manifest.json"), _read(run_dir / "lesson.json")
    question = str(manifest.get("question") or run_dir.name)
    title = str(lesson.get("title") or question)
    has = {name: (run_dir / file).exists()
           for name, file in {**OUTPUTS, "explore": EXPLORE_FILE}.items()}

    def link(file: str) -> str:
        return html.escape(f"{quote(run_dir.name)}/{file}")

    best = next((n for n in ("explore", "explainer", "video", "gif", "plot", "text") if has[n]), None)
    files = {**OUTPUTS, "explore": EXPLORE_FILE}
    if has["gif"] or has["plot"]:
        still = (f'<source media="(prefers-reduced-motion: reduce)" srcset="{link(OUTPUTS["plot"])}">'
                 if has["gif"] and has["plot"] else "")
        shown = link(OUTPUTS["gif" if has["gif"] else "plot"])
        picture = f'<picture>{still}<img loading="lazy" alt="" src="{shown}"></picture>'
        thumb = f'<a class="thumb" href="{link(files[best])}" aria-label="{html.escape(title)}">{picture}</a>'
    else:
        thumb = '<div class="thumb none">No picture</div>'
    try:
        date = f"{datetime.fromisoformat(manifest['created_utc']).astimezone():%-d %B %Y, %H:%M}"
    except (KeyError, TypeError, ValueError):
        date = ""
    change = " ".join(f"{k}={v:g}" for k, v in (manifest.get("changed_params") or {}).items()) \
        or manifest.get("change_request") or ""
    status = manifest.get("status", "unfinished")
    lines = [f"<h2>{html.escape(title)}</h2>"]
    if question != title:
        lines.append(f"<p>{html.escape(question)}</p>")
    if change:
        lines.append(f'<p class="note">Changed: {html.escape(change)}</p>')
    if status != "completed":
        lines.append(f'<p class="note">{html.escape(status.capitalize())}</p>')
    lines.append(f'<p class="muted">{date}</p>')
    links = "".join(f'<a href="{link(file)}">{name}</a>' for name, file in files.items() if has[name])
    answer = str((lesson.get("answer") or {}).get("text") or "")
    text = html.escape(" ".join([title, question, change, answer]).lower())
    return (f'<li data-text="{text}">{thumb}<div class="about">{"".join(lines)}'
            f"<nav>{links}</nav></div></li>")


def write(runs_dir: Path) -> Path:
    """Write the page into ``runs_dir``, newest run first."""
    runs = sorted((p.parent for p in Path(runs_dir).glob("*/manifest.json")), reverse=True)
    if not runs:
        raise ValueError(f"no runs in {runs_dir}")
    out = Path(runs_dir) / FILE
    cards = "\n".join(_card(run) for run in runs)
    out.write_text(TEMPLATE.read_text(encoding="utf-8").replace("@@CARDS@@", cards), encoding="utf-8")
    return out
