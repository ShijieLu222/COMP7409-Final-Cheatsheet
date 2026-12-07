#!/usr/bin/env python3
"""
Compile the 5 COMP7409 Markdown cheatsheets (10 sides) into a print-ready
A4 Landscape compact multi-column HTML and exact 10-page PDF using Google Chrome.
"""
import html
import re
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MD_FILES = [
    "01_ML_Foundations_Classification_Trees.md",
    "02_TimeSeries_Forecasting_Backtesting.md",
    "03_Portfolio_and_NN_Foundations.md",
    "04_Neural_Forecasting_RNN_LSTM.md",
    "05_RL_Algorithms_Trading_Python.md",
]

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def format_inline(text: str) -> str:
    """Convert markdown inline formatting while preserving embedded HTML spans/tags."""
    code_tokens = []

    def repl_code(m):
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_tokens)-1}\x00"

    text = re.sub(r"`([^`]+)`", repl_code, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)

    for idx, tok in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", tok)
    return text


def split_table_row(line: str) -> list[str]:
    """Split a markdown table row on unescaped | characters."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    cells = re.split(r"(?<!\\)\|", s)
    return [c.replace(r"\|", "|").strip() for c in cells]


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("> **配色图例**"):
            i += 1
            continue

        # Code block ```...```
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            escaped = html.escape("\n".join(code_lines))
            out.append(f'<pre class="code-block"><code class="lang-{lang}">{escaped}</code></pre>')
            continue

        # Headings
        if stripped.startswith("# "):
            i += 1
            continue
        if stripped.startswith("## "):
            out.append(f'<h2>{format_inline(stripped[3:].strip())}</h2>')
            i += 1
            continue
        if stripped.startswith("### "):
            out.append(f'<h3>{format_inline(stripped[4:].strip())}</h3>')
            i += 1
            continue

        # Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            header_cells = split_table_row(stripped)
            i += 2
            body_rows = []
            while i < n and lines[i].strip().startswith("|"):
                body_rows.append(split_table_row(lines[i]))
                i += 1
            tbl = ["<table><thead><tr>"]
            for c in header_cells:
                tbl.append(f"<th>{format_inline(c)}</th>")
            tbl.append("</tr></thead><tbody>")
            for r in body_rows:
                tbl.append("<tr>")
                for c in r:
                    tbl.append(f"<td>{format_inline(c)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table>")
            out.append("".join(tbl))
            continue

        # Lists with proper nested sub-lists so <ol> numbering never resets
        if re.match(r"^(\s*)([-*]|\d+\.)\s+", line):
            is_ol = bool(re.match(r"^\s*\d+\.\s+", line))
            top_items = []
            while i < n and re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[i]):
                m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[i])
                indent = len(m.group(1))
                content = m.group(3).strip()
                while (
                    i + 1 < n
                    and lines[i + 1].strip()
                    and not re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[i + 1])
                    and not lines[i + 1].strip().startswith(("#", "|", "```", ">"))
                ):
                    i += 1
                    content += " " + lines[i].strip()

                if indent >= 2 and top_items:
                    top_items[-1]["subs"].append(format_inline(content))
                else:
                    top_items.append({"text": format_inline(content), "subs": []})
                i += 1

            tag = "ol" if is_ol else "ul"
            html_items = []
            for item in top_items:
                if item["subs"]:
                    sub_html = "<ul class='sublist'>" + "".join(f"<li>{s}</li>" for s in item["subs"]) + "</ul>"
                    html_items.append(f"<li>{item['text']}{sub_html}</li>")
                else:
                    html_items.append(f"<li>{item['text']}</li>")
            out.append(f"<{tag}>{''.join(html_items)}</{tag}>")
            continue

        # Paragraph
        para_lines = [stripped]
        while (
            i + 1 < n
            and lines[i + 1].strip()
            and not lines[i + 1].strip().startswith(("#", "|", "```", ">"))
            and not re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[i + 1])
        ):
            i += 1
            para_lines.append(lines[i].strip())
        out.append(f'<p>{format_inline(" ".join(para_lines))}</p>')
        i += 1

    return "\n".join(out)


def extract_sides():
    sides = []
    for fname in MD_FILES:
        text = (BASE_DIR / fname).read_text(encoding="utf-8")
        parts = re.split(r"\n---\n", text, maxsplit=1)
        assert len(parts) == 2, f"{fname} must contain exactly 2 sides separated by ---"
        for part in parts:
            title_m = re.search(r"^#\s+(.+)$", part, flags=re.M)
            title = title_m.group(1).strip() if title_m else fname
            body_html = md_to_html(part)
            sides.append((title, body_html))
    return sides


CSS = r"""
@page {
  size: A4 landscape;
  margin: 0;
}
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}
body {
  font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  color: #111111;
  background: #ffffff;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
.page {
  width: 297mm;
  height: 210mm;
  padding: 2.0mm 2.4mm 1.8mm 2.4mm;
  page-break-after: always;
  break-after: page;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  position: relative;
}
.page:last-child {
  page-break-after: auto;
  break-after: auto;
}
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  background: #0f172a;
  color: #ffffff;
  padding: 0.55mm 1.8mm;
  border-radius: 0.8mm;
  margin-bottom: 0.85mm;
  flex-shrink: 0;
}
.page-title {
  font-size: 6.6pt;
  font-weight: 700;
  letter-spacing: 0.05pt;
}
.page-legend {
  font-size: 5.1pt;
  color: #e2e8f0;
  display: flex;
  gap: 1.8mm;
}
.page-legend .lg-b { color: #93c5fd; font-weight: 700; }
.page-legend .lg-r { color: #fca5a5; font-weight: 700; }
.page-num {
  font-size: 6.2pt;
  font-weight: 700;
  background: #1e293b;
  padding: 0.3mm 1.5mm;
  border-radius: 0.8mm;
  border: 0.35pt solid #475569;
}

.columns {
  flex: 1;
  height: 200mm;
  column-count: 4;
  column-gap: 1.55mm;
  column-rule: 0.4pt solid #cbd5e1;
  column-fill: auto;
  font-size: 6.0pt;
  line-height: 1.14;
  text-align: left;
  overflow: visible;
}

h2 {
  font-size: 1.05em;
  font-weight: 800;
  color: #0f172a;
  background: #e2e8f0;
  border-left: 2.0pt solid #0052CC;
  padding: 0.28mm 0.9mm;
  margin: 0.75mm 0 0.4mm 0;
  line-height: 1.12;
  break-after: avoid;
}
.columns > h2:first-child {
  margin-top: 0;
}
h3 {
  font-size: 1.0em;
  font-weight: 700;
  color: #1e3a8a;
  border-bottom: 0.35pt dashed #94a3b8;
  padding-bottom: 0.15mm;
  margin: 0.65mm 0 0.3mm 0;
  line-height: 1.12;
  break-after: avoid;
}
p {
  margin: 0 0 0.35mm 0;
}
ul, ol {
  margin: 0 0 0.35mm 0;
  padding-left: 2.5mm;
}
li {
  margin-bottom: 0.18mm;
}
ul.sublist {
  margin: 0.2mm 0 0.25mm 0;
  padding-left: 2.4mm;
  list-style-type: circle;
  font-size: 0.96em;
}
strong {
  color: #000000;
  font-weight: 700;
}
code {
  font-family: "SF Mono", "Menlo", "Monaco", "Consolas", monospace;
  font-size: 0.88em;
  color: #0052CC;
  background: #eff6ff;
  padding: 0 0.45mm;
  border-radius: 0.35mm;
}
pre.code-block {
  font-family: "SF Mono", "Menlo", "Monaco", "Consolas", monospace;
  font-size: 0.80em;
  line-height: 1.12;
  background: #f8fafc;
  border: 0.35pt solid #cbd5e1;
  border-left: 1.4pt solid #0052CC;
  border-radius: 0.5mm;
  padding: 0.45mm 0.7mm;
  margin: 0.35mm 0 0.45mm 0;
  white-space: pre-wrap;
  word-break: break-word;
  color: #0f172a;
}
pre.code-block code {
  background: transparent;
  padding: 0;
  color: #003d99;
  font-size: inherit;
}
table {
  width: 100%;
  table-layout: fixed;
  border-collapse: collapse;
  margin: 0.3mm 0 0.4mm 0;
  font-size: 0.84em;
  line-height: 1.10;
  break-inside: auto;
}
th, td {
  border: 0.3pt solid #94a3b8;
  padding: 0.22mm 0.4mm;
  vertical-align: top;
  word-break: break-word;
  overflow-wrap: anywhere;
}
th {
  background: #f1f5f9;
  font-weight: 700;
  color: #0f172a;
  text-align: left;
}
sup, sub {
  font-size: 74%;
  line-height: 0;
}
"""


def make_page_blocks(sides, font_sizes=None):
    page_blocks = []
    for idx, (title, body_html) in enumerate(sides, start=1):
        sheet_num = (idx + 1) // 2
        side_label = "正面 Front" if idx % 2 == 1 else "反面 Back"
        fs = None if not font_sizes else font_sizes.get(idx)
        style_attr = f' style="font-size:{fs}pt"' if fs else ""
        page_blocks.append(
            f"""
<section class="page" id="page-{idx}">
  <header class="page-header">
    <div class="page-title">COMP7409 Final Cheatsheet ｜ {title}</div>
    <div class="page-legend">
      <span>黑=概念</span>
      <span><b>粗=核心词</b></span>
      <span class="lg-b">蓝=公式/手算/代码</span>
      <span class="lg-r">红=考点/易错坑</span>
    </div>
    <div class="page-num">Sheet {sheet_num}/5 · {side_label} ({idx}/10)</div>
  </header>
  <div class="columns" data-page="{idx}"{style_attr}>
    {body_html}
  </div>
</section>
"""
        )
    return page_blocks


def measure_font_sizes(html_path: Path) -> dict:
    """Run headless Chrome autofit per page and return {page: font_pt}."""
    probe_js = r"""
<script>
window.addEventListener('DOMContentLoaded', () => {
  const report = [];
  document.querySelectorAll('.columns').forEach((el) => {
    const p = el.dataset.page;
    let fs = 7.0;
    el.style.fontSize = fs + 'pt';
    while (el.scrollWidth > el.clientWidth + 1 && fs > 4.2) {
      fs = +(fs - 0.05).toFixed(2);
      el.style.fontSize = fs + 'pt';
    }
    // nudge one step smaller so the last column packs tighter
    fs = +Math.max(4.2, fs - 0.1).toFixed(2);
    el.style.fontSize = fs + 'pt';
    report.push(p + ':' + fs);
  });
  document.title = 'AUTOFIT:' + report.join(',');
});
</script>
"""
    raw = html_path.read_text(encoding="utf-8")
    raw = re.sub(r"<script>[\s\S]*?</script>", "", raw)
    raw = raw.replace("</body>", probe_js + "\n</body>")
    probe_path = html_path.with_name("_autofit_probe.html")
    probe_path.write_text(raw, encoding="utf-8")
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--virtual-time-budget=6000",
        "--dump-dom",
        probe_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    probe_path.unlink(missing_ok=True)
    m = re.search(r"<title>AUTOFIT:([^<]+)</title>", res.stdout)
    if not m:
        print("Chrome stderr:", res.stderr[-1000:])
        raise RuntimeError("Failed to measure autofit font sizes")
    sizes = {}
    for part in m.group(1).split(","):
        p, fs = part.split(":")
        sizes[int(p)] = float(fs)
    return sizes


def build():
    sides = extract_sides()
    assert len(sides) == 10, f"Expected 10 sides, got {len(sides)}"

    html_path = BASE_DIR / "COMP7409_Cheatsheet_Print.html"
    pdf_path = BASE_DIR / "COMP7409_Cheatsheet_5Sheets_10Pages.pdf"

    # Pass 1: write HTML without fixed fonts, measure autofit sizes.
    draft = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>COMP7409 Final Cheatsheet (5 A4 Sheets / 10 Sides)</title>
  <style>{CSS}</style>
</head>
<body>
{''.join(make_page_blocks(sides))}
</body>
</html>
"""
    html_path.write_text(draft, encoding="utf-8")
    sizes = measure_font_sizes(html_path)
    report = " | ".join(f"P{i}:{sizes[i]}pt" for i in range(1, 11))
    print("AUTOFIT_BAKED:", report)

    # Pass 2: bake measured fonts into HTML so print-to-pdf is deterministic.
    final = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>COMP7409 Final Cheatsheet (5 A4 Sheets / 10 Sides)</title>
  <style>{CSS}</style>
</head>
<body>
{''.join(make_page_blocks(sides, sizes))}
</body>
</html>
"""
    html_path.write_text(final, encoding="utf-8")

    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--print-to-pdf-no-header",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=2000",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("Chrome stderr:", res.stderr)
        raise RuntimeError(f"Chrome PDF generation failed with code {res.returncode}")

    pdf_bytes = pdf_path.read_bytes()
    page_count = len(re.findall(rb"/Type\s*/Page(?!s)\b", pdf_bytes))
    print(f"Generated HTML: {html_path}")
    print(f"Generated PDF:  {pdf_path} ({pdf_path.stat().st_size:,} bytes, {page_count} pages)")
    assert page_count == 10, f"Expected 10 pages, got {page_count}!"


if __name__ == "__main__":
    build()
