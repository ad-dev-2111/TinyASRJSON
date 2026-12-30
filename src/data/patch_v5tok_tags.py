"""Idempotent helper to protect UNIVERSAL_TAGS from v5tok.py's _QMARK '/' rewrite
and generate the Zipformer TDT NER training recipe JSON (tokenizer_size=1048).

Background:
Upstream tinyasr_work/train/support/v5tok.py defines:
    _QMARK = re.compile('[«»"%$&+/№€£]')
and rewrites every match to '"' before calling SentencePiece. That corrupts closing
tag tokens such as [/PER] into ["PER], preventing atomic USER_DEFINED tag matching.

This module patches v5tok.py idempotently so _QMARK substitution skips spans matching
any of the 24 UNIVERSAL_TAGS while leaving all non-tag text (e.g. 50%, $10, «hi»)
unchanged.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
from pathlib import Path
from typing import Any

from src.common.tags import UNIVERSAL_TAG_NAMES, UNIVERSAL_TAGS

PATCH_MARKER = "# [TinyASRJSON NER tag protection]"

_OLD_ENCODE_BLOCK = '''    def encode(self, text, lang):
        # « » and the symbols are encoded as '"' (a user-defined symbol of every SentencePiece model, so spacing comes out
        # right), then each '"' id takes, in order, the mark it stands for: « -> 13, » -> 14, % -> 15 ..., '"' -> 12 (<eou>)
        marks = _QMARK.findall(text)
        if any(m != '"' for m in marks):
            ids = self._encode(_QMARK.sub('"', text), lang)
            if ids.count(SPECIAL.index('"')) == len(marks):
                it = iter(SYM.get(m, EOU) for m in marks)
                return [next(it) if i == SPECIAL.index('"') else i for i in ids]
            return [i for i in ids if i != SPECIAL.index('"')] + ([EOU] if text.rstrip().endswith('"') else [])
        return self._encode(text, lang)'''

_TAG_GROUP = "|".join(re.escape(name) for name in UNIVERSAL_TAG_NAMES)

_NEW_ENCODE_BLOCK = f'''    def encode(self, text, lang):
        {PATCH_MARKER}
        # Protect closing NER tags (e.g. [/PER]) so '/' inside tags is not rewritten by _QMARK.
        # « » and the symbols outside NER tags are encoded as '"', then mapped back in order.
        tag_spans = [m.span() for m in _NER_TAG_RE.finditer(text)]
        if not tag_spans:
            marks = _QMARK.findall(text)
            if any(m != '"' for m in marks):
                ids = self._encode(_QMARK.sub('"', text), lang)
                if ids.count(SPECIAL.index('"')) == len(marks):
                    it = iter(SYM.get(m, EOU) for m in marks)
                    return [next(it) if i == SPECIAL.index('"') else i for i in ids]
                return [i for i in ids if i != SPECIAL.index('"')] + ([EOU] if text.rstrip().endswith('"') else [])
            return self._encode(text, lang)
        marks = []
        out_parts = []
        pos = 0
        for s, e in tag_spans:
            seg = text[pos:s]
            marks.extend(_QMARK.findall(seg))
            out_parts.append(_QMARK.sub('"', seg))
            out_parts.append(text[s:e])
            pos = e
        tail = text[pos:]
        marks.extend(_QMARK.findall(tail))
        out_parts.append(_QMARK.sub('"', tail))
        if any(m != '"' for m in marks):
            ids = self._encode("".join(out_parts), lang)
            if ids.count(SPECIAL.index('"')) == len(marks):
                it = iter(SYM.get(m, EOU) for m in marks)
                return [next(it) if i == SPECIAL.index('"') else i for i in ids]
            return [i for i in ids if i != SPECIAL.index('"')] + ([EOU] if text.rstrip().endswith('"') else [])
        return self._encode(text, lang)'''


def protect_qmark_text(text: str) -> tuple[str, list[str]]:
    """Pure helper mirroring the patched _QMARK behavior for tests."""
    tag_re = re.compile(rf"\[/?(?:{_TAG_GROUP})\]")
    qmark_re = re.compile('[«»"%$&+/№€£]')
    marks: list[str] = []
    parts: list[str] = []
    pos = 0
    for match in tag_re.finditer(text):
        seg = text[pos : match.start()]
        marks.extend(qmark_re.findall(seg))
        parts.append(qmark_re.sub('"', seg))
        parts.append(match.group(0))
        pos = match.end()
    tail = text[pos:]
    marks.extend(qmark_re.findall(tail))
    parts.append(qmark_re.sub('"', tail))
    return "".join(parts), marks


def create_ner_recipe(
    train_dir: Path,
    tokenizer_size: int = 1048,
    out_name: str = "zipformer_tdt_ner.json",
) -> Path:
    """Create or update train/recipes/zipformer_tdt_ner.json from zipformer_tdt.json."""
    recipes_dir = train_dir / "recipes"
    base_path = recipes_dir / "zipformer_tdt.json"
    if not base_path.exists():
        raise FileNotFoundError(f"Base recipe not found: {base_path}")

    recipe = json.loads(base_path.read_text(encoding="utf-8"))
    recipe["tokenizer_size"] = int(tokenizer_size)
    recipe["note"] = (
        f"Zipformer TDT fine-tuning recipe with {len(UNIVERSAL_TAGS)} USER_DEFINED "
        f"universal NER tags appended to the 'en' block (SHARED=32, lang_size={tokenizer_size})."
    )
    out_path = recipes_dir / out_name
    rendered = json.dumps(recipe, indent=2) + "\n"
    if not out_path.exists() or out_path.read_text(encoding="utf-8") != rendered:
        out_path.write_text(rendered, encoding="utf-8")
    return out_path


def patch_v5tok(v5tok_path: Path, dry_run: bool = False) -> dict[str, Any]:
    """Idempotently patch v5tok.py to protect UNIVERSAL_TAGS from _QMARK rewriting."""
    if not v5tok_path.exists():
        raise FileNotFoundError(f"v5tok.py not found: {v5tok_path}")

    src = v5tok_path.read_text(encoding="utf-8")
    if PATCH_MARKER in src:
        return {"path": str(v5tok_path), "status": "already_patched", "modified": False}

    anchor = '_QMARK = re.compile(\'[«»"%$&+/№€£]\')'
    if anchor not in src:
        raise ValueError(f"Expected _QMARK definition not found in {v5tok_path}")
    if _OLD_ENCODE_BLOCK not in src:
        raise ValueError(f"Expected Tokenizer.encode block not found in {v5tok_path}")

    ner_def = f'{anchor}\n_NER_TAG_RE = re.compile(r"\\[/?(?:{_TAG_GROUP})\\]")'
    patched = src.replace(anchor, ner_def, 1).replace(_OLD_ENCODE_BLOCK, _NEW_ENCODE_BLOCK, 1)

    if not dry_run:
        v5tok_path.write_text(patched, encoding="utf-8")

    return {
        "path": str(v5tok_path),
        "status": "would_patch" if dry_run else "patched",
        "modified": not dry_run,
    }


def _load_v5tok_module(v5tok_path: Path, tok_size: int, langs: str = "en,ru,uk") -> Any:
    """Dynamically load v5tok.py with specified V5_TOK_SIZE and V5_LANGS."""
    prev_size = os.environ.get("V5_TOK_SIZE")
    prev_langs = os.environ.get("V5_LANGS")
    os.environ["V5_TOK_SIZE"] = str(tok_size)
    os.environ["V5_LANGS"] = langs
    try:
        spec = importlib.util.spec_from_file_location("_tinyasr_v5tok_verify", str(v5tok_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load module spec from {v5tok_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if prev_size is None:
            os.environ.pop("V5_TOK_SIZE", None)
        else:
            os.environ["V5_TOK_SIZE"] = prev_size
        if prev_langs is None:
            os.environ.pop("V5_LANGS", None)
        else:
            os.environ["V5_LANGS"] = prev_langs


def verify_tag_encoding(
    tok_dir: Path,
    v5tok_path: Path,
    tokenizer_size: int = 1048,
    langs: str = "en,ru,uk",
) -> dict[str, Any]:
    """Verify atomic encoding of UNIVERSAL_TAGS via SentencePiece and v5tok.py."""
    import sentencepiece as spm

    en_model = tok_dir / "en" / "tokenizer.model"
    sp = spm.SentencePieceProcessor(model_file=str(en_model))
    sp_samples = {}
    for text in (
        "[PER] Rahul [/PER]",
        "Transfer [MONEY] 5000 rupees [/MONEY] to [PER] Rahul [/PER].",
        "Discount 50% off [MONEY] $10 [/MONEY] at [ORG] Acme [/ORG].",
    ):
        sp_samples[text] = sp.encode(text, out_type=str)

    # Verify every single tag encodes to a single atomic piece (ignoring leading ▁ if emitted).
    atomic_ok = True
    bad_tags: dict[str, list[str]] = {}
    for tag in UNIVERSAL_TAGS:
        pieces = [p for p in sp.encode(tag, out_type=str) if p != "▁"]
        if pieces != [tag]:
            atomic_ok = False
            bad_tags[tag] = sp.encode(tag, out_type=str)

    mod = _load_v5tok_module(v5tok_path, tok_size=tokenizer_size, langs=langs)
    tok = mod.Tokenizer(str(tok_dir))
    v5_samples = {}
    for text in sp_samples:
        ids = tok.encode(text, "en")
        v5_samples[text] = {
            "ids": ids,
            "pieces": [tok.pieces[i] for i in ids],
            "decoded": tok.decode(ids),
        }

    # Check that closing tags appear literally as pieces in v5tok output.
    v5_tags_preserved = all(
        "[/PER]" in v5_samples["[PER] Rahul [/PER]"]["pieces"]
        and "[PER]" in v5_samples["[PER] Rahul [/PER]"]["pieces"]
        and "[/MONEY]" in v5_samples["Transfer [MONEY] 5000 rupees [/MONEY] to [PER] Rahul [/PER]."]["pieces"]
        and "%" in v5_samples["Discount 50% off [MONEY] $10 [/MONEY] at [ORG] Acme [/ORG]."]["pieces"]
        and "$" in v5_samples["Discount 50% off [MONEY] $10 [/MONEY] at [ORG] Acme [/ORG]."]["pieces"]
        for _ in (0,)
    )

    return {
        "en_piece_size": sp.get_piece_size(),
        "v5_vocab_size": tok.vocab_size,
        "all_24_tags_atomic_sp": atomic_ok,
        "bad_tags": bad_tags,
        "v5_tags_and_symbols_preserved": v5_tags_preserved,
        "sp_samples": sp_samples,
        "v5_samples": v5_samples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("tinyasr_work/train"))
    parser.add_argument("--tok-dir", type=Path, default=Path("tinyasr_work/ner_init/tokenizer"))
    parser.add_argument("--tokenizer-size", type=int, default=1048)
    parser.add_argument("--langs", default="en,ru,uk")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    v5tok_path = args.train_dir / "support" / "v5tok.py"
    result: dict[str, Any] = {}

    if not args.verify_only:
        recipe_path = create_ner_recipe(
            train_dir=args.train_dir,
            tokenizer_size=args.tokenizer_size,
        )
        result["recipe"] = str(recipe_path)
        result["patch"] = patch_v5tok(v5tok_path, dry_run=args.dry_run)

    if args.tok_dir.exists() and (args.tok_dir / "en" / "tokenizer.model").exists():
        result["verify"] = verify_tag_encoding(
            tok_dir=args.tok_dir,
            v5tok_path=v5tok_path,
            tokenizer_size=args.tokenizer_size,
            langs=args.langs,
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
