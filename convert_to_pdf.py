"""
convert_to_pdf.py
=================
Converts all project deliverables to PDF for portal upload.

Outputs go to: autonomous/submission_pdfs/
"""

import os
import sys
from pathlib import Path
from fpdf import FPDF
from PIL import Image

BASE = Path(__file__).parent
OUT = BASE / "submission_pdfs"
OUT.mkdir(exist_ok=True)

# ── helpers ────────────────────────────────────────────────────────────────

def png_to_pdf(src: Path, dst: Path):
    """Convert a PNG image to a single-page PDF (landscape)."""
    img = Image.open(src).convert("RGB")
    w, h = img.size
    # A4 landscape in mm: 297 x 210
    # Scale image to fit within A4 landscape keeping aspect ratio
    a4_w_mm, a4_h_mm = 297, 210
    dpi = 96
    img_w_mm = w / dpi * 25.4
    img_h_mm = h / dpi * 25.4
    scale = min(a4_w_mm / img_w_mm, a4_h_mm / img_h_mm, 1.0)
    final_w = img_w_mm * scale
    final_h = img_h_mm * scale
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.add_page()
    # Save temp png
    tmp = OUT / "_tmp.jpg"
    img.save(tmp, "JPEG", quality=95)
    pdf.image(str(tmp), x=(a4_w_mm - final_w) / 2, y=(a4_h_mm - final_h) / 2,
              w=final_w, h=final_h)
    pdf.output(str(dst))
    tmp.unlink(missing_ok=True)
    print(f"  ✓ {dst.name}")


def code_to_pdf(files: list[Path], dst: Path, title: str):
    """Combine multiple Python source files into one PDF."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)

    for filepath in files:
        pdf.add_page()
        pdf.set_font("Courier", "B", 12)
        pdf.set_fill_color(230, 230, 230)
        pdf.cell(0, 8, f"File: {filepath.name}", border=0, ln=True, fill=True)
        pdf.set_font("Courier", "", 7.5)
        pdf.set_text_color(20, 20, 20)
        try:
            lines = filepath.read_text(encoding="utf-8").splitlines()
        except Exception as e:
            lines = [f"[Error reading file: {e}]"]
        for i, line in enumerate(lines, 1):
            line = _safe(line.replace("\t", "    "))
            if len(line) > 130:
                line = line[:127] + "..."
            try:
                pdf.cell(0, 3.8, f"{i:4d}  {line}")
                pdf.ln()
            except Exception:
                pdf.cell(0, 3.8, f"{i:4d}  [line encoding error]")
                pdf.ln()

    pdf.output(str(dst))
    print(f"  ✓ {dst.name}  ({len(files)} files)")


def _safe(text: str) -> str:
    """Strip/replace characters outside latin-1 so fpdf core fonts work."""
    return (
        text
        .replace("\u2014", "--")   # em-dash
        .replace("\u2013", "-")    # en-dash
        .replace("\u2019", "'")    # right single quote
        .replace("\u2018", "'")    # left single quote
        .replace("\u201c", '"')    # left double quote
        .replace("\u201d", '"')    # right double quote
        .replace("\u2265", ">=")   # >=
        .replace("\u00b2", "^2")   # superscript 2
        .replace("\u00b3", "^3")   # superscript 3
        .replace("\u03c4", "tau")  # tau
        .replace("\u00b1", "+/-")  # plus-minus
        .replace("\u2192", "->")   # right arrow
        .encode("latin-1", errors="replace").decode("latin-1")
    )


def text_to_pdf(src: Path, dst: Path):
    """Convert a plain text / markdown file to PDF."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, src.name, ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 30, 30)
    lines = src.read_text(encoding="utf-8").splitlines()
    for line in lines:
        line = _safe(line.replace("\t", "    "))
        if len(line) > 150:
            line = line[:147] + "..."
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 6, line[2:])
            pdf.ln()
            pdf.set_font("Helvetica", "", 9)
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 5.5, line[3:])
            pdf.ln()
            pdf.set_font("Helvetica", "", 9)
        else:
            try:
                pdf.cell(0, 4.5, line)
                pdf.ln()
            except Exception:
                pdf.cell(0, 4.5, "[encoding error]")
                pdf.ln()
    pdf.output(str(dst))
    print(f"  ✓ {dst.name}")


# ── MAIN ───────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  CONVERTING ALL DELIVERABLES TO PDF")
print("="*60)

# 1. Plots → individual PDFs
print("\n[1/4] Converting plots …")
plots = {
    "plot_step_test.pdf":        BASE / "plots" / "step_test.png",
    "plot_model_validation.pdf": BASE / "plots" / "model_validation.png",
    "plot_scenario_a.pdf":       BASE / "plots" / "scenario_a.png",
    "plot_scenario_b.pdf":       BASE / "plots" / "scenario_b.png",
    "plot_scenario_c.pdf":       BASE / "plots" / "scenario_c.png",
}
for name, src in plots.items():
    if src.exists():
        png_to_pdf(src, OUT / name)
    else:
        print(f"  ✗ {src} not found — skipping")

# 2. Python source code → one combined PDF
print("\n[2/4] Converting Python source code …")
py_files = [
    "config.py", "simulator.py", "model_identification.py",
    "controller.py", "scenarios.py", "plotting.py", "main.py",
]
code_to_pdf(
    [BASE / f for f in py_files if (BASE / f).exists()],
    OUT / "python_source_code.pdf",
    "Autonomous Choke Controller — Source Code",
)

# 3. README → PDF
print("\n[3/4] Converting README …")
text_to_pdf(BASE / "README.md", OUT / "README.pdf")

# 4. Notebook → HTML (open in browser and print to PDF)
print("\n[4/4] Exporting notebook as HTML …")
nb = BASE / "notebook.ipynb"
html_out = OUT / "notebook.html"
ret = os.system(f'"{sys.executable}" -m nbconvert --to html "{nb}" --output "{html_out}" 2>/dev/null')
if html_out.exists():
    print(f"  ✓ notebook.html  (open in browser → File → Print → Save as PDF)")
else:
    print("  ✗ nbconvert failed — open notebook.ipynb in Jupyter and use File → Save and Export → PDF")

# Summary
print("\n" + "="*60)
print(f"  DONE — all files in:  submission_pdfs/")
print("="*60)
pdfs = sorted(OUT.glob("*.pdf"))
for p in pdfs:
    size_kb = p.stat().st_size // 1024
    print(f"    {p.name:<45} {size_kb:>5} KB")
if html_out.exists():
    print(f"    {'notebook.html':<45} — open & print to PDF")
print()
