"""A tiny local web UI: pick files, scrub them, download the redacted copies.

Pure standard library. The page is served on 127.0.0.1 (never the network);
files you choose are processed on this machine and never uploaded anywhere.

Run: ``scrub --ui`` or ``scrub-ui``.
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote

from . import config

# (category, label) for the optional "what to black out" toggles.
CATEGORIES = [
    ("name", "Names"),
    ("address", "Addresses"),
    ("dob", "Date of birth"),
    ("id", "ID numbers"),
    ("email", "Emails"),
    ("phone", "Phones"),
    ("bank", "Card / bank"),
    ("face", "Faces"),
    ("qr", "QR / barcodes"),
]
_KEYS = [c for c, _ in CATEGORIES]

# Where redacted outputs are kept for download (created at startup).
_OUT = Path(tempfile.mkdtemp(prefix="scrub-ui-"))


def _parse_multipart(body: bytes, boundary: bytes):
    """Return (fields: dict[str,list[str]], files: list[(filename, bytes)])."""
    fields: dict[str, list[str]] = {}
    files: list[tuple[str, bytes]] = []
    for part in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        head, data = part.split(b"\r\n\r\n", 1)
        if data.endswith(b"\r\n"):
            data = data[:-2]
        name_m = re.search(rb'name="([^"]*)"', head)
        file_m = re.search(rb'filename="([^"]*)"', head)
        name = name_m.group(1).decode() if name_m else ""
        if file_m and file_m.group(1):
            files.append((Path(file_m.group(1).decode()).name, data))
        elif name:
            fields.setdefault(name, []).append(data.decode("utf-8", "replace"))
    return fields, files


def _scrub_files(files: list[tuple[str, bytes]], checked: set[str]):
    """Scrub uploaded files in a temp workspace; return list of output names."""
    work = Path(tempfile.mkdtemp(prefix="scrub-work-"))
    try:
        for name, blob in files:
            (work / name).write_bytes(blob)
        if checked:
            body = "\n".join(
                f"{c} = {'on' if c in checked else 'off'}" for c in _KEYS
            )
            (work / config.CONFIG_FILENAME).write_text(body + "\n")
        scrub_bin = Path(sys.executable).with_name("scrub")
        cmd = [str(scrub_bin)] if scrub_bin.exists() else [sys.executable, "-m", "scrub"]
        proc = subprocess.run(
            cmd + [str(work)], capture_output=True, text=True
        )
        outputs = []
        for out in sorted(work.glob("*_safe.*")):
            dest = _OUT / out.name
            shutil.move(str(out), dest)
            outputs.append(out.name)
        return outputs, proc.stderr
    finally:
        shutil.rmtree(work, ignore_errors=True)


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _render_preview(name: str) -> bytes | None:
    """A small PNG thumbnail of a redacted output (first page for PDFs)."""
    from io import BytesIO

    target = _OUT / Path(name).name
    if not target.is_file() or target.parent != _OUT:
        return None
    suffix = target.suffix.lower()
    try:
        if suffix in _IMAGE_SUFFIXES:
            from PIL import Image

            image = Image.open(target)
            image.thumbnail((640, 640))
            buffer = BytesIO()
            image.convert("RGB").save(buffer, "PNG")
            return buffer.getvalue()
        if suffix == ".pdf":
            import pymupdf

            doc = pymupdf.open(target)
            png = doc[0].get_pixmap(dpi=90).tobytes("png")
            doc.close()
            return png
    except Exception:
        return None
    return None


def _page(message: str = "", outputs: list[str] | None = None) -> str:
    cats = "".join(
        f'<label class="chip"><input type="checkbox" name="cat" value="{k}">'
        f"<span>{html.escape(lbl)}</span></label>"
        for k, lbl in CATEGORIES
    )
    results = ""
    if outputs:
        cards = "".join(
            f'<figure class="card"><a href="/download/{html.escape(n)}" download '
            f'title="Download {html.escape(n)}"><img loading="lazy" '
            f'src="/preview/{html.escape(n)}" alt="{html.escape(n)}"></a>'
            f'<figcaption><span>{html.escape(n)}</span>'
            f'<a class="dl" href="/download/{html.escape(n)}" download>Download</a>'
            f"</figcaption></figure>"
            for n in outputs
        )
        results = (
            f'<section class="results"><h2>Redacted {len(outputs)} file(s) - '
            f'check before sharing</h2><div class="grid">{cards}</div></section>'
        )
    note = f'<div class="msg">{html.escape(message)}</div>' if message else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>scrub</title><style>
:root{{--ink:#0b0c0e;--mut:#6b7280;--line:#e6e8eb;--bg:#f3f4f6;--accent:#111827}}
*{{box-sizing:border-box}}
body{{font:15px/1.5 -apple-system,BlinkMacSystemFont,system-ui,sans-serif;margin:0;
background:radial-gradient(120% 120% at 50% 0%,#fbfcfe 0%,var(--bg) 70%);color:var(--ink);min-height:100vh}}
.wrap{{max-width:640px;margin:0 auto;padding:48px 22px 60px}}
header{{display:flex;align-items:center;gap:11px;margin-bottom:6px}}
.logo{{width:34px;height:34px;border-radius:9px;background:var(--accent);color:#fff;display:grid;place-items:center;font-weight:700}}
h1{{font-size:21px;margin:0;letter-spacing:-.02em}}
.sub{{color:var(--mut);margin:0 0 26px;font-size:14px}}
.panel{{background:#fff;border:1px solid var(--line);border-radius:16px;padding:22px;box-shadow:0 1px 2px rgba(16,24,40,.04),0 8px 24px rgba(16,24,40,.05)}}
.drop{{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:5px;border:2px dashed #cdd3da;border-radius:14px;padding:38px 18px;text-align:center;background:#fafbfc;cursor:pointer;transition:.15s}}
.drop:hover{{border-color:#9aa3af;background:#f6f8fa}} .drop.over{{border-color:var(--accent);background:#eef1ff}}
.drop svg{{color:#9aa3af}} .drop b{{font-size:15px}} .drop span{{color:var(--mut);font-size:13px}}
.drop input[type=file]{{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0 0 0 0);border:0}}
.files{{list-style:none;padding:0;margin:14px 0 0;display:flex;flex-wrap:wrap;gap:8px}}
.files li{{background:#f1f3f5;border:1px solid var(--line);border-radius:8px;padding:5px 10px;font-size:13px;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
details{{margin-top:16px;border-top:1px solid var(--line);padding-top:14px}}
summary{{cursor:pointer;color:var(--mut);font-size:14px;user-select:none}}
.chips{{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}}
.chip{{display:inline-flex;align-items:center;gap:7px;padding:7px 12px;border:1px solid var(--line);border-radius:22px;font-size:13px;cursor:pointer;user-select:none}}
.chip input{{accent-color:var(--accent)}} .chip:has(:checked){{background:var(--accent);color:#fff;border-color:var(--accent)}}
.go{{width:100%;font:600 15px inherit;padding:13px;border-radius:11px;border:0;background:var(--accent);color:#fff;cursor:pointer;margin-top:18px;transition:.15s}}
.go:hover{{opacity:.92}} .go[disabled]{{opacity:.35;cursor:default}}
.hint{{color:#9aa3af;font-size:12px;text-align:center;margin-top:16px}}
.msg{{background:#fff7ed;border:1px solid #fed7aa;color:#9a3412;padding:11px 13px;border-radius:10px;margin-bottom:18px;white-space:pre-wrap;font-size:13px}}
.results{{margin-bottom:26px}} .results h2{{font-size:15px;margin:0 0 14px;color:#067647}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:14px}}
.card{{margin:0;border:1px solid var(--line);border-radius:13px;overflow:hidden;background:#fff;box-shadow:0 1px 2px rgba(16,24,40,.05)}}
.card img{{display:block;width:100%;height:150px;object-fit:contain;background:#f1f3f5;border-bottom:1px solid var(--line)}}
.card figcaption{{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:9px 11px;font-size:12px}}
.card figcaption span{{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--mut)}}
.card .dl{{color:var(--accent);font-weight:600;text-decoration:none;white-space:nowrap}}
#busy{{position:fixed;inset:0;background:rgba(248,249,251,.86);backdrop-filter:blur(2px);display:none;place-items:center;z-index:9}}
#busy.on{{display:grid}} .spin{{width:34px;height:34px;border:3px solid #d1d5db;border-top-color:var(--accent);border-radius:50%;animation:r .8s linear infinite;margin:0 auto 12px}}
@keyframes r{{to{{transform:rotate(360deg)}}}} #busy p{{color:var(--mut);font-size:14px}}
</style></head><body>
<div id="busy"><div><div class="spin"></div><p>Blacking out your documents...</p></div></div>
<div class="wrap">
<header><div class="logo">S</div><h1>scrub</h1></header>
<p class="sub">Drop in images or PDFs. They are blacked out on this machine and never uploaded.</p>
{note}{results}
<div class="panel">
<form method="post" enctype="multipart/form-data" id="form">
<label class="drop" id="drop">
<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M12 16V4m0 0L7 9m5-5l5 5"/><path d="M4 17v2a2 2 0 002 2h12a2 2 0 002-2v-2"/></svg>
<b>Drop files here</b><span>or click to choose (PDF, PNG, JPG ...)</span>
<input id="file" type="file" name="files" multiple accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp">
</label>
<ul class="files" id="list"></ul>
<details><summary>What to black out (default: everything)</summary><div class="chips">{cats}</div></details>
<button class="go" id="go" type="submit" disabled>Scrub</button>
</form>
</div>
<p class="hint">Everything runs locally on 127.0.0.1. Nothing is uploaded.</p>
</div>
<script>
var d=document.getElementById('drop'),f=document.getElementById('file'),L=document.getElementById('list'),g=document.getElementById('go'),F=document.getElementById('form'),B=document.getElementById('busy');
function show(){{L.innerHTML='';[].forEach.call(f.files,function(x){{var li=document.createElement('li');li.textContent=x.name;L.appendChild(li)}});g.disabled=!f.files.length;}}
f.onchange=show;
d.ondragover=function(e){{e.preventDefault();d.classList.add('over')}};
d.ondragleave=function(){{d.classList.remove('over')}};
d.ondrop=function(e){{e.preventDefault();d.classList.remove('over');f.files=e.dataTransfer.files;show()}};
F.onsubmit=function(){{if(!f.files.length)return false;B.classList.add('on')}};
</script>
</body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype="text/html; charset=utf-8", extra=None):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/preview/"):
            png = _render_preview(unquote(self.path[len("/preview/"):]))
            if png is not None:
                self._send(png, "image/png")
                return
            self.send_response(404)
            self.end_headers()
            return
        if self.path.startswith("/download/"):
            name = unquote(self.path[len("/download/"):])
            target = _OUT / Path(name).name
            if target.is_file() and target.parent == _OUT:
                self._send(
                    target.read_bytes(),
                    "application/octet-stream",
                    {"Content-Disposition": f'attachment; filename="{target.name}"'},
                )
                return
            self.send_response(404)
            self.end_headers()
            return
        if self.path not in ("/", "/index.html"):
            self.send_response(404)
            self.end_headers()
            return
        self._send(_page().encode())

    def do_POST(self):
        ctype = self.headers.get("Content-Type", "")
        m = re.search(r"boundary=(.+)$", ctype)
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        if not m:
            self._send(_page("No files received.").encode())
            return
        fields, files = _parse_multipart(body, m.group(1).encode())
        files = [(n, b) for n, b in files if b]
        if not files:
            self._send(_page("Please choose at least one file.").encode())
            return
        checked = {c for c in fields.get("cat", []) if c in _KEYS}
        outputs, err = _scrub_files(files, checked)
        if not outputs:
            self._send(_page("Could not redact those files.\n" + (err or "")).encode())
            return
        self._send(_page("", outputs).encode())

    def log_message(self, *args):
        pass


def main(argv: list[str] | None = None) -> int:
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"scrub UI ready. Open {url} (Ctrl-C to stop)")
    threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        shutil.rmtree(_OUT, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
