"""Compile TikZ/LaTeX diagram sources in graphics/ to PDF.

Run from any working directory:
    python graphics/generation_scripts/compile_tex_diagrams.py

By default, all .tex files directly under graphics/ are compiled. Pass filenames
or paths to compile only selected diagrams.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GRAPHICS = ROOT / "graphics"
EXTRA_AUX_EXTENSIONS = (
    ".aux",
    ".log",
    ".out",
    ".synctex.gz",
)


def find_engine_path(name):
    executable = shutil.which(name)
    if executable:
        return executable

    if sys.platform == "win32":
        executable_name = name + ".exe"
        install_roots = []
        local_app_data = os.environ.get("LOCALAPPDATA")
        program_files = os.environ.get("ProgramFiles")
        if local_app_data:
            install_roots.append(Path(local_app_data) / "Programs" / "MiKTeX")
        if program_files:
            install_roots.append(Path(program_files) / "MiKTeX")
        for root in install_roots:
            candidate = root / "miktex" / "bin" / "x64" / executable_name
            if candidate.is_file():
                return str(candidate)
    return None


def find_engine():
    for name in ("pdflatex", "xelatex", "lualatex", "tectonic", "latexmk"):
        executable = find_engine_path(name)
        if executable:
            return name, executable
    return None, None


def compile_source(
    source: Path, engine: str, engine_path: str, keep_aux: bool
) -> None:
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"TeX source not found: {source}")

    if engine == "tectonic":
        command = [
            engine_path,
            "-o",
            str(GRAPHICS),
            str(source),
        ]
    elif engine == "latexmk":
        command = [
            engine_path,
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory=" + str(GRAPHICS),
            str(source),
        ]
    else:
        command = [
            engine_path,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory=" + str(GRAPHICS),
            str(source),
        ]

    print(f"Compiling {source.relative_to(ROOT)} with {engine}...")
    subprocess.run(command, cwd=source.parent, check=True)

    if not keep_aux:
        job_base = GRAPHICS / source.stem
        for extension in EXTRA_AUX_EXTENSIONS:
            auxiliary = job_base.with_suffix(extension)
            auxiliary.unlink(missing_ok=True)


def parse_paths(values):
    if not values:
        return sorted(GRAPHICS.glob("*.tex"))

    paths = []
    for value in values:
        path = Path(value)
        if not path.is_absolute():
            path = Path.cwd() / path
        paths.append(path.resolve())
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="*",
        help="TeX files to compile; defaults to every graphics/*.tex file",
    )
    parser.add_argument(
        "--keep-aux",
        action="store_true",
        help="retain auxiliary LaTeX files",
    )
    parser.add_argument(
        "--engine",
        choices=("latexmk", "tectonic", "pdflatex", "xelatex", "lualatex"),
        help="explicit TeX engine; by default, the first available engine is used",
    )
    args = parser.parse_args()

    engine = args.engine
    if engine:
        engine_path = find_engine_path(engine)
        if not engine_path:
            print(f"Error: requested engine '{engine}' was not found.", file=sys.stderr)
            return 1
    else:
        engine, engine_path = find_engine()
        if not engine:
            print(
                "Error: no TeX engine found. Install MiKTeX/TeX Live, Tectonic, "
                "or latexmk and add it to PATH.",
                file=sys.stderr,
            )
            return 1

    sources = parse_paths(args.sources)
    if not sources:
        print("No TeX diagram sources found.", file=sys.stderr)
        return 1

    try:
        for source in sources:
            compile_source(source, engine, engine_path, args.keep_aux)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print("Compiled diagrams:")
    for source in sources:
        pdf = GRAPHICS / f"{source.stem}.pdf"
        print(f"  {pdf.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
