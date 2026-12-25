"""report/report.md -> report/report.pdf (headless Chrome; set CHROME to its path).

python scripts/build_report.py             full version, handed in
python scripts/build_report.py --public    version of the repository: figures with hidden faces, no student ID
"""
import base64, os, re, subprocess, sys
from pathlib import Path
import markdown

REPO = Path(__file__).resolve().parents[1]
CHROME = os.environ.get("CHROME", "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe")
CSS = """@page{size:A4;margin:13mm 16mm 12mm}*{box-sizing:border-box}
body{font:9.8pt/1.33 Arial,Helvetica,sans-serif;color:#1a1a1a;margin:0}
h1{font-size:18pt;margin:0 0 3pt}h2{font-size:13.5pt;margin:11pt 0 5pt;border-bottom:1px solid #999;padding-bottom:2pt}h3{font-size:11.2pt;margin:8pt 0 4pt}
h1,h2,h3{break-after:avoid}p{margin:4pt 0}.cap{font-size:8.6pt;color:#666;line-height:1.3}.author{font-size:11pt;margin:0 0 5pt}
code{font-family:Consolas,monospace;font-size:.9em;background:#f3f3f3;padding:0 2px}
table{border-collapse:collapse;width:100%;font-size:8.6pt;line-height:1.18;margin:5pt 0}th,td{border:1px solid #bbb;padding:2pt 4pt;text-align:left;vertical-align:top}th{background:#eee}tr{break-inside:avoid}
img{display:block;margin:4pt auto;max-width:100%}.row{display:flex;gap:10px}.row img{width:49%}"""


def main(public):
    src = (REPO / "report/report.md").read_text()
    sid = REPO / "private/student_id.txt"
    if not public and sid.exists():
        src = src.replace("</b></p>", f"</b> · Student ID: {sid.read_text().strip()}</p>", 1)
    body = markdown.markdown(src, extensions=["tables", "md_in_html"])

    def inline(m):
        f = (REPO / "report" / m[1]).resolve()
        if not public and (REPO / "private" / f.name).exists():      # same figure with visible faces, never pushed
            f = REPO / "private" / f.name
        return f'src="data:image/png;base64,{base64.b64encode(f.read_bytes()).decode()}"'
    body = re.sub(r'src="([^"]+)"', inline, body)
    html = REPO / "report/_tmp.html"
    html.write_text(f"<!doctype html><meta charset=utf-8><title>YOLO Bonus Challenge</title><style>{CSS}</style>{body}")
    out = REPO / ("report/report.pdf" if public else "private/report.pdf")
    out.parent.mkdir(exist_ok=True)
    win = (lambda p: subprocess.check_output(["wslpath", "-w", str(p)], text=True).strip()) if CHROME.startswith("/mnt/") else str
    out.touch()
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={win(out)}", win(html)],
                   check=True, stderr=subprocess.DEVNULL, timeout=60)
    html.unlink()
    print(out.relative_to(REPO), len(re.findall(rb"/Type\s*/Page\b", out.read_bytes())), "pages")


if __name__ == "__main__":
    main("--public" in sys.argv)
