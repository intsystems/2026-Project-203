#!/usr/bin/env python3
"""Build the AAAI 2027 paper, Codex PDF, source ZIP and technical supplement.

Requires pdfLaTeX, BibTeX and PyMuPDF.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import fitz

from arxiv.make_arxiv import (
    AUTHORS, BACKMATTER, SRC, code_of, copy_assets, flatten, set_codex_colour, split_preamble,
)


MAIN = "Smirnova"
REVIEW = "Smirnova_codex"
SUPPLEMENT = "SignMuon_AAAI_supplement"
OUTPUT = SRC / "build" / "camera_ready"
REF = re.compile(r"\\(ref|eqref)\{([^{}]+)\}")
LABEL = re.compile(r"(?m)^\\newlabel\{([^{}]+)\}\{\{([^{}]+)\}\{(\d+)\}")
END_LABEL = "aaai:main-end"


def latex(work: Path, name: str, bibliography: bool = True) -> None:
    tex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"]
    commands = [tex, ["bibtex", name], tex, tex] if bibliography else [tex]
    for command in commands:
        result = subprocess.run(command, cwd=work, capture_output=True)
        if result.returncode:
            raise SystemExit(result.stdout.decode(errors="replace")[-4200:])


def front_matter() -> tuple[str, str, str]:
    head, title, _ = split_preamble((SRC / "signmuon_preamble.tex").read_text(encoding="utf-8"))
    head = head.replace(r"\usepackage[submission]{aaai2027}", r"\usepackage{aaai2027}", 1)
    # Use the official float settings in the proceedings version.
    head = re.sub(
        r"(?m)^\\(?:renewcommand\{\\(?:dbltop|dblfloatpage|top|bottom|text|floatpage)fraction\}"
        r"|setcounter\{(?:dbltop|top|bottom|total)number\})\{[^{}]+\}\n",
        "", head,
    )
    authors = AUTHORS.read_text(encoding="utf-8")
    block = authors[authors.index(r"\author{"):authors.index("% Plain text")].strip()
    names = re.search(r"\\newcommand\{\\arxivpdfauthor\}\{([^{}]+)\}", authors)[1]
    return head + "\n" + title + "\n" + block, title[title.index("{") + 1:-1], names


def supplement_body(title: str, names: str) -> str:
    appendix = flatten(SRC / "signmuon_appendix.tex")
    return "\n".join([
        r"\onecolumn",
        r"\begin{center}",
        r"{\Large\bf Supplementary Material}\\[4pt]",
        rf"{{\large {title}}}\\[5pt]",
        names,
        r"\end{center}",
        r"\renewcommand{\thefigure}{A\arabic{figure}}",
        r"\renewcommand{\thetable}{A\arabic{table}}",
        r"\renewcommand{\thealgorithm}{A\arabic{algorithm}}",
        appendix,
        r"\bibliography{references}",
    ])


def outline_figure(path: Path) -> None:
    """Convert figure text to vector paths when the PDF uses CID or bitmap fonts."""
    with fitz.open(path) as original:
        if not any(font[2] in {"Type0", "Type3"} or font[5] == "Identity-H"
                   for page in original for font in page.get_fonts()):
            return
        with fitz.open() as result:
            for page in original:
                with fitz.open("svg", page.get_svg_image(text_as_path=True).encode("utf-8")) as svg:
                    with fitz.open("pdf", svg.convert_to_pdf()) as vector:
                        result.insert_pdf(vector)
            data = result.tobytes(garbage=4, deflate=True)
    path.write_bytes(data)


def write_document(work: Path, name: str, preamble: str, body: str) -> list[str]:
    doc = f"{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"
    with (work / f"{name}.tex").open("w", encoding="utf-8", newline="\n") as out:
        out.write(doc)
    images = copy_assets(doc, work, keep_bib=True)
    for image in images:
        path = work / image
        if path.suffix.lower() == ".pdf":
            outline_figure(path)
    return images


def labels(work: Path, name: str) -> dict[str, tuple[str, int]]:
    aux = (work / f"{name}.aux").read_text(encoding="utf-8", errors="replace")
    return {key: (number, int(page)) for key, number, page in LABEL.findall(aux)}


def external_refs(body: str, crossrefs: dict[str, tuple[str, int]]) -> str:
    """Substitute the printed numbers of references to the other PDF."""
    def replace(match: re.Match) -> str:
        kind, key = match.groups()
        if key not in crossrefs:
            return match[0]
        number, _ = crossrefs[key]
        return f"({number})" if kind == "eqref" else number

    return REF.sub(replace, body)


def verify_log(work: Path, name: str) -> None:
    log = (work / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    warnings = re.findall(r"(?mi)^.*(?:undefined references|undefined citation|multiply defined|Overfull).*$", log)
    for warning in warnings:
        print(f"{name}: {warning.strip()}")
    if re.search(r"undefined references|undefined citations|multiply defined", log, re.I):
        raise SystemExit(f"Unresolved references in {name}")


def verify_paper(work: Path, name: str) -> None:
    pages = labels(work, name)
    if pages[END_LABEL][1] > 7:
        raise SystemExit(f"{name}: technical content exceeds 7 pages")
    with fitz.open(work / f"{name}.pdf") as paper:
        if len(paper) > 9 or any((p.rect.width, p.rect.height) != (612, 792) for p in paper):
            raise SystemExit(f"{name}: expected a US Letter PDF of at most 9 pages")
        if paper.get_toc() or any(p.get_links() for p in paper):
            raise SystemExit(f"{name}: the PDF contains links or bookmarks")
        fonts = {font for page in paper for font in page.get_fonts()}
        for font in fonts:
            if font[2] in {"Type0", "Type3"} or not paper.extract_font(font[0])[3]:
                raise SystemExit(f"{name}: unsupported or unembedded font {font[3]}")


def build(work: Path) -> None:
    preamble, title, names = front_matter()
    supplement = supplement_body(title, names)
    write_document(work, SUPPLEMENT, preamble, supplement)
    latex(work, SUPPLEMENT, bibliography=False)
    supplemental_labels = labels(work, SUPPLEMENT)
    body = flatten(SRC / "signmuon_body.tex")
    # The main paper owns Theorem 4; the supplement restates it.
    main_keys = set(re.findall(r"\\label\{([^{}]+)\}", "\n".join(map(code_of, body.splitlines()))))
    body = external_refs(body, {key: value for key, value in supplemental_labels.items()
                                if key not in main_keys})
    ack = BACKMATTER.read_text(encoding="utf-8").split(r"\section*{Acknowledgments}", 1)[1]
    ack = ack.split(r"\section*{Author Contributions}", 1)[0].strip()
    body += (
        f"\n\\label{{{END_LABEL}}}\n"
        f"\\section*{{Acknowledgments}}\n{ack}\n\n"
        "\\cx{We used AI tools to assist with writing code, formalizing theorems in Lean, "
        "and constructing explicit divergence counterexamples.}\n"
        "\\bibliography{references}\n"
    )
    # The algorithm-width macros are used only in the separate supplement.
    main_preamble = re.sub(r"(?ms)^% Pseudocode measure\..*?(?=^% Theorem-like environments)",
                           "", preamble, count=1)
    main_images = write_document(work, MAIN, main_preamble, body)
    latex(work, MAIN)
    verify_log(work, MAIN)
    verify_paper(work, MAIN)
    main_labels = labels(work, MAIN)
    print(f"{MAIN}: {main_labels[END_LABEL][1]} pages to the end of technical content")
    write_document(work, SUPPLEMENT, preamble,
                   external_refs(supplement, {key: value for key, value in main_labels.items()
                                               if key not in supplemental_labels}))
    latex(work, SUPPLEMENT)
    verify_log(work, SUPPLEMENT)
    write_document(work, REVIEW, set_codex_colour(main_preamble, "teal"), body)
    latex(work, REVIEW)
    verify_log(work, REVIEW)
    verify_paper(work, REVIEW)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    # The archive is the proceedings paper. The supplement is a separate PDF.
    with zipfile.ZipFile(OUTPUT / f"{MAIN}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        files = [f"{MAIN}.{suffix}" for suffix in ("tex", "aux", "bbl", "pdf")]
        files.extend(["references.bib", "aaai2027.sty", "aaai2027.bst"])
        for path in files + main_images:
            archive.write(work / path, path)
    for name in (MAIN, REVIEW, SUPPLEMENT):
        shutil.copy2(work / f"{name}.pdf", OUTPUT / f"{name}.pdf")
    print(OUTPUT)


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aaai-final-", dir=OUTPUT.parent) as tmp:
        build(Path(tmp))
