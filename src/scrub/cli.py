"""Command-line entry point for scrub. Everything runs locally, no network."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

import re

from . import __version__, config, recognizers, vision
from .detect import (
    ACCURATE_MODEL,
    DEFAULT_MODEL,
    DetectError,
    build_analyzer,
    detect_pii,
    looks_like_id,
    resolve_types,
    select_models,
)
from .fields import field_redactions
from .ingest import (
    PDF_RENDER_DPI,
    IngestError,
    collect_images,
    is_pdf,
    load_pages,
    output_path,
)
from .metadata import list_metadata_fields, strip_metadata
from .ocr import (
    OcrUnavailableError,
    check_tesseract,
    extract_text,
    has_visual_content,
)
from .redact import apply_redactions, redact_regions
from .report import (
    LOW_TEXT_WARNING,
    PageReport,
    ScrubReport,
    format_detections,
    format_report,
)

# Below this many readable characters a page with visible content is treated
# as a low-text (silent-failure) risk rather than a clean page.
MIN_READABLE_CHARS = 12


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scrub",
        description=(
            "Make an image or PDF safer to share: strip EXIF/GPS metadata and "
            "draw solid black boxes over PII found in the text. "
            "Runs entirely on this machine. No network calls, ever."
        ),
    )
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        help="an image or PDF file, or a folder of them (non-recursive)",
    )
    parser.add_argument(
        "--learn",
        metavar="LABEL",
        help="teach scrub a new ID format from examples and exit, e.g. "
        "--learn 'UAE Labour Card' --examples 12345678,87654321",
    )
    parser.add_argument(
        "--examples",
        metavar="LIST",
        help="comma-separated example IDs for --learn (omit to type them in)",
    )
    parser.add_argument(
        "--context",
        metavar="LIST",
        help="comma-separated label words near the ID for --learn, e.g. "
        "'labour card,card no' (improves precision)",
    )
    parser.add_argument(
        "--list-recognizers",
        action="store_true",
        help="list every built-in and learned ID recognizer, then exit",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="open the local browser UI to choose what to redact",
    )
    parser.add_argument(
        "--types",
        metavar="LIST",
        help=(
            "comma-separated PII types to redact, e.g. email,phone,person "
            "(default: email, phone, person, credit_card, and ID types)"
        ),
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="show detections and ask for confirmation before writing each file",
    )
    parser.add_argument(
        "--no-faces",
        action="store_true",
        help="do not black out faces/portraits (needs the 'vision' extra)",
    )
    parser.add_argument(
        "--no-codes",
        action="store_true",
        help="do not black out QR codes and barcodes",
    )
    parser.add_argument(
        "--no-fields",
        action="store_true",
        help="do not black out values next to ID field labels "
        "(Name, Address, D.O.B, ...)",
    )
    parser.add_argument(
        "--no-deskew",
        action="store_true",
        help="do not auto-straighten tilted or sideways scans before reading",
    )
    parser.add_argument(
        "--accurate",
        action="store_true",
        help=f"use the larger, slower spaCy model ({ACCURATE_MODEL}) "
        f"instead of {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--thorough",
        action="store_true",
        help="ensemble every installed model for maximum name recall "
        "(recommended for ID documents; pair with --review)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.4,
        metavar="N",
        help="minimum detection confidence, 0.0-1.0 (default: 0.4)",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    return parser


def _save_image(image: Image.Image, dest: Path) -> None:
    """Write a single cleaned image. No exif/metadata kwargs are passed, so
    none is written."""
    save_kwargs: dict = {}
    if dest.suffix.lower() in (".jpg", ".jpeg"):
        if image.mode != "RGB":
            image = image.convert("RGB")
        save_kwargs["quality"] = 95
    image.save(dest, **save_kwargs)


def _save_pdf(images: list[Image.Image], dest: Path) -> None:
    """Reassemble redacted page images into a single flat PDF.

    The output is pixels only; the original selectable text layer was burned
    away during rasterization, so redacted regions can't be recovered from it.
    """
    pages = [img.convert("RGB") for img in images]
    pages[0].save(
        dest,
        save_all=True,
        append_images=pages[1:],
        resolution=float(PDF_RENDER_DPI),
    )


def scrub_one(
    path: Path,
    types: list[str] | None,
    models: list[str],
    min_score: float,
    review: bool,
    redact_faces: bool = True,
    redact_codes: bool = True,
    redact_fields: bool = True,
    deskew: bool = True,
    auto_ensemble: bool = False,
    disabled_entities: set[str] | None = None,
    field_categories: set[str] | None = None,
) -> ScrubReport:
    pages, doc_metadata = load_pages(path)
    report = ScrubReport(
        source=path, output=None, doc_metadata_removed=doc_metadata
    )

    redacted_images: list[Image.Image] = []
    for page in pages:
        metadata_removed = list_metadata_fields(page.image)
        clean = strip_metadata(page.image)

        # Straighten a tilted or sideways scan before reading it; the whole
        # page (and the output) is then in this corrected orientation.
        if deskew and vision.available():
            clean = vision.deskew(clean)

        ocr = extract_text(clean)
        detections = detect_pii(
            ocr.text,
            types=types,
            model_name=models,
            min_score=min_score,
            auto_ensemble=auto_ensemble,
            disabled=disabled_entities,
        )
        redacted, redactions = apply_redactions(clean, detections, ocr.words)

        # On ID documents, black out the value next to each known field label
        # (Name, Address, D.O.B, ...) even if the model missed it.
        if redact_fields and looks_like_id(ocr.text):
            for category, boxes in field_redactions(ocr.words):
                if field_categories is None or category in field_categories:
                    redactions.append(redact_regions(redacted, category, boxes))

        if redact_faces:
            faces = vision.detect_faces(clean)
            if faces:
                redactions.append(redact_regions(redacted, "FACE", faces))
        if redact_codes:
            codes = vision.detect_codes(clean)
            if codes:
                redactions.append(redact_regions(redacted, "QR_BARCODE", codes))

        low_text = (
            len(ocr.text) < MIN_READABLE_CHARS and has_visual_content(clean)
        )
        report.pages.append(
            PageReport(
                index=page.index,
                metadata_removed=metadata_removed,
                redactions=redactions,
                ocr_text_length=len(ocr.text),
                low_text=low_text,
            )
        )
        redacted_images.append(redacted)

    if review:
        print(f"\n{path.name}: proposed redactions")
        print(format_detections(report))
        answer = input(f"Write {output_path(path).name}? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            return report

    dest = output_path(path)
    if is_pdf(path):
        _save_pdf(redacted_images, dest)
    else:
        _save_image(redacted_images[0], dest)
    report.output = dest
    return report


def _do_learn(label: str, examples_arg: str | None, context_arg: str | None) -> int:
    examples = (
        [e for e in examples_arg.split(",") if e.strip()] if examples_arg else []
    )
    if not examples:
        print(
            f"Teach scrub the '{label}' format. "
            "Paste example IDs one per line, blank line to finish."
        )
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                break
            examples.append(line)
    if not examples:
        print("scrub: error: no examples given", file=sys.stderr)
        return 1

    context = [c for c in (context_arg or "").split(",") if c.strip()]
    try:
        spec = recognizers.learn_spec(label, examples, context)
    except ValueError as exc:
        print(f"scrub: error: {exc}", file=sys.stderr)
        return 1

    # A loose format (a bare run of digits) would match unrelated numbers, so
    # it needs a label word to anchor it. Refuse to save without one.
    if spec.require_context and not context:
        print(
            f"scrub: error: '{label}' is a loose format (just digits), which "
            "would match any number that length.\n"
            "Give a label that appears next to it, e.g. "
            f"--context '{label.lower()},card no'.",
            file=sys.stderr,
        )
        return 1

    pattern = spec.patterns[0]
    matched = sum(1 for e in examples if re.search(pattern, e))
    path = recognizers.save_user_spec(spec)
    build_analyzer.cache_clear()  # so a same-process analyzer picks it up

    print(f"learned '{label}' as {spec.entity}")
    print(f"  pattern: {pattern}")
    print(f"  matches {matched}/{len(examples)} of your examples")
    if spec.require_context:
        print(f"  fires only next to a label: {', '.join(context)}")
    else:
        print("  fires on its shape alone (distinctive format)")
        if context:
            print(f"  context words (help detection): {', '.join(context)}")
    print(f"  saved: {path}")
    if matched < len(examples):
        print(
            "  note: not every example matched; add more similar examples "
            "to refine it.",
            file=sys.stderr,
        )
    print("It will be redacted by default from now on.")
    return 0


def _do_list() -> int:
    for spec in recognizers.all_specs():
        origin = "built-in" if spec in recognizers.BUILTIN_SPECS else "learned"
        print(f"  {spec.name:18} {spec.entity:22} {origin}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.ui:
        from .ui import main as ui_main

        return ui_main()
    if args.learn:
        return _do_learn(args.learn, args.examples, args.context)
    if args.list_recognizers:
        return _do_list()
    if args.path is None:
        print("scrub: error: a file or folder is required", file=sys.stderr)
        return 1

    types: list[str] | None = None
    if args.types:
        types = [t for t in args.types.split(",") if t.strip()]

    # A scrub.config next to the input chooses which categories to redact.
    policy, policy_warnings = config.load_policy(args.path)
    for warning in policy_warnings:
        print(f"scrub: config: {warning}", file=sys.stderr)
    if policy.kept():
        print(
            f"scrub: keeping (not redacting): {', '.join(policy.kept())}",
            file=sys.stderr,
        )

    models = select_models(accurate=args.accurate, thorough=args.thorough)
    # Default mode ensembles models only on ID-like pages; --thorough/--accurate
    # are explicit and so fixed.
    auto_ensemble = not (args.accurate or args.thorough)

    redact_faces = not args.no_faces and policy.redact_faces
    redact_codes = not args.no_codes and policy.redact_codes
    if (redact_faces or redact_codes) and not vision.available():
        print(
            "scrub: note: face and QR/barcode redaction is off because the "
            "'vision' extra is not installed (pip install scrub-image[vision]). "
            "Photos and codes in your files are NOT covered.",
            file=sys.stderr,
        )
        redact_faces = redact_codes = False

    try:
        if types:
            resolve_types(types)  # fail fast on typos, before any model load
        check_tesseract()
        images = collect_images(args.path)
        for model in models:
            build_analyzer(model)  # load models once, before the image loop
    except (DetectError, OcrUnavailableError, IngestError) as exc:
        print(f"scrub: error: {exc}", file=sys.stderr)
        return 1

    failures = 0
    for image_path in images:
        try:
            report = scrub_one(
                image_path,
                types=types,
                models=models,
                min_score=args.min_score,
                review=args.review,
                redact_faces=redact_faces,
                redact_codes=redact_codes,
                redact_fields=not args.no_fields,
                deskew=not args.no_deskew,
                auto_ensemble=auto_ensemble,
                disabled_entities=policy.disabled_entities(),
                field_categories=policy.enabled_field_categories(),
            )
        except (IngestError, DetectError) as exc:
            print(f"scrub: error: {image_path}: {exc}", file=sys.stderr)
            failures += 1
            continue
        print(format_report(report))
        print()
        if report.has_low_text:
            print(f"scrub: {image_path.name}: {LOW_TEXT_WARNING}", file=sys.stderr)

    print(CAVEAT, file=sys.stderr)
    return 1 if failures else 0


# scrub redacts machine-readable English text only. It cannot see what it
# cannot OCR or what isn't text, so it must never claim a file is "safe".
CAVEAT = (
    "note: scrub redacts machine-readable English text, strips metadata, and "
    "(with the vision extra) blacks out frontal faces and QR/barcodes. It can "
    "still miss tilted or partial faces, handwriting/signatures, and text in "
    "non-Latin scripts (e.g. Arabic, Chinese). Places need --types location. "
    "Always eyeball the *_safe file (every page) before sharing; for IDs use "
    "--review."
)


if __name__ == "__main__":
    sys.exit(main())
