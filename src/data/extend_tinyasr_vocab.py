"""Surgically expand a TZF3 multilingual Zipformer checkpoint with 24 USER_DEFINED NER tags.

Implements Option A for upstream TelegramMessenger/TinyASR TZF3 packs (e.g. en-ru-uk):
- Keeps SHARED unchanged (32 for en-ru-uk) so unmodified v5tok.py, zipformer_v9a/train.py,
  and export_tzf2.py work without changing hardcoded SHARED constants.
- Expands per-language SentencePiece block size from lang_size to lang_size + len(tags)
  (1024 -> 1048 for en-ru-uk; total vocab 3104 -> 3176 across 3 languages).
- Appends the 24 UNIVERSAL_TAGS as USER_DEFINED pieces (score=0.0) to the shared/target
  language tokenizer ('en' if present, else lang.0) so they sit at a single canonical
  global ID range (1056..1079 for en-ru-uk), which zipformer_v9a unmasks for all langs.
- Appends matching placeholder USER_DEFINED pieces (<unused_tag_00>..<unused_tag_23>) to
  every other language tokenizer so all models satisfy v5tok's equal piece_size assertion.
- Resizes all 7 vocab-sized tensors in model.safetensors while preserving pretrained
  weights verbatim and deterministically initializing the newly appended rows.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from src.common.tags import UNIVERSAL_TAGS

EXPECTED_VOCAB_KEYS: tuple[str, ...] = (
    "decoder.embedding.weight",
    "joiner.output_linear.weight",
    "joiner.output_linear.bias",
    "simple_am_proj.weight",
    "simple_am_proj.bias",
    "simple_lm_proj.weight",
    "simple_lm_proj.bias",
)


def _read_ordered_langs(config: dict[str, Any], n_langs: int) -> list[str]:
    """Read lang.0 .. lang.(n_langs-1) from TZF3 config.json text_config."""
    text_cfg = config.get("text_config", {})
    langs: list[str] = []
    for idx in range(n_langs):
        key = f"lang.{idx}"
        if key not in text_cfg:
            raise ValueError(f"Missing {key!r} in config.json text_config")
        langs.append(str(text_cfg[key]))
    return langs


def _write_sp_vocab(model_proto: Any, out_path: Path) -> None:
    """Write a SentencePiece .vocab file matching a ModelProto."""
    lines = [f"{piece.piece}\t{piece.score}\n" for piece in model_proto.pieces]
    out_path.write_text("".join(lines), encoding="utf-8")


def expand_sentencepiece_model(
    src_model: Path,
    dst_model: Path,
    pieces_to_add: list[str],
    expected_old_size: int,
) -> list[str]:
    """Append USER_DEFINED pieces (score=0.0) to a SentencePiece model file.

    Returns the full ordered list of pieces in the expanded model.
    """
    from sentencepiece import sentencepiece_model_pb2 as sp_pb2

    model_proto_cls: Any = sp_pb2.ModelProto  # type: ignore[attr-defined]
    model_proto = model_proto_cls()
    model_proto.ParseFromString(src_model.read_bytes())

    old_size = len(model_proto.pieces)
    if old_size != expected_old_size:
        raise ValueError(
            f"{src_model}: expected piece count {expected_old_size}, got {old_size}"
        )

    existing = {p.piece for p in model_proto.pieces}
    overlap = [tok for tok in pieces_to_add if tok in existing]
    if overlap:
        raise ValueError(
            f"{src_model}: pieces already exist (refusing double expansion): {overlap}"
        )

    user_defined_type = model_proto_cls.SentencePiece.USER_DEFINED
    for token in pieces_to_add:
        sp_piece = model_proto.pieces.add()
        sp_piece.piece = token
        sp_piece.score = 0.0
        sp_piece.type = user_defined_type

    dst_model.parent.mkdir(parents=True, exist_ok=True)
    dst_model.write_bytes(model_proto.SerializeToString())
    _write_sp_vocab(model_proto, dst_model.with_suffix(".vocab"))
    return [p.piece for p in model_proto.pieces]


def _resize_vocab_tensor(
    tensor: Any,
    shared: int,
    lang_size: int,
    n_langs: int,
    n_add: int,
    generator: Any,
) -> Any:
    """Shift language blocks to insert n_add new rows at the end of each block."""
    import torch

    old_vocab = shared + n_langs * lang_size
    new_lang_size = lang_size + n_add
    new_vocab = shared + n_langs * new_lang_size

    if tensor.shape[0] != old_vocab:
        raise ValueError(f"Expected dim 0 == {old_vocab}, got {tuple(tensor.shape)}")
    if tensor.ndim not in (1, 2):
        raise ValueError(
            f"Unsupported rank for vocab tensor: shape={tuple(tensor.shape)}"
        )

    new_shape = (new_vocab,) + tuple(tensor.shape[1:])
    out = torch.empty(new_shape, dtype=tensor.dtype)

    # Shared block stays verbatim.
    out[:shared].copy_(tensor[:shared])

    # Precompute 2D init scale from the full original matrix std (0.5 * std).
    if tensor.ndim == 2:
        std = float(tensor.float().std(unbiased=False).item()) * 0.5
    else:
        std = 0.0

    for i in range(n_langs):
        old_start = shared + i * lang_size
        old_end = old_start + lang_size
        new_start = shared + i * new_lang_size
        new_mid = new_start + lang_size
        new_end = new_start + new_lang_size

        out[new_start:new_mid].copy_(tensor[old_start:old_end])
        if tensor.ndim == 2:
            if std > 0.0:
                init_rows = torch.randn(
                    (n_add, tensor.shape[1]),
                    generator=generator,
                    dtype=torch.float32,
                ).mul_(std).to(dtype=tensor.dtype)
            else:
                init_rows = torch.zeros(
                    (n_add, tensor.shape[1]),
                    dtype=tensor.dtype,
                )
            out[new_mid:new_end].copy_(init_rows)
        else:
            out[new_mid:new_end].zero_()

    return out


def _build_tokens_json(
    old_tokens: list[str],
    shared: int,
    lang_size: int,
    langs: list[str],
    tag_lang: str,
    tags: list[str],
    placeholders: list[str],
) -> list[str]:
    """Build updated tokens.json preserving existing shared and <dup:*> entries."""
    n_langs = len(langs)
    expected_old = shared + n_langs * lang_size
    if len(old_tokens) != expected_old:
        raise ValueError(
            f"tokens.json length mismatch: expected {expected_old}, got {len(old_tokens)}"
        )

    new_tokens: list[str] = list(old_tokens[:shared])
    for i, lang in enumerate(langs):
        start = shared + i * lang_size
        new_tokens.extend(old_tokens[start : start + lang_size])
        new_tokens.extend(tags if lang == tag_lang else placeholders)
    return new_tokens


def extend_tinyasr_vocab(
    src_dir: Path,
    dst_dir: Path,
    seed: int = 42,
    tags: list[str] | None = None,
    expected_vocab_keys: tuple[str, ...] = EXPECTED_VOCAB_KEYS,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Expand a TZF3 float32 checkpoint directory with USER_DEFINED tag tokens."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    tags_list = list(UNIVERSAL_TAGS if tags is None else tags)
    n_add = len(tags_list)
    if n_add == 0:
        raise ValueError("tags list must be non-empty")

    if dst_dir.exists() and any(dst_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Destination directory is not empty: {dst_dir} (pass --overwrite to replace)"
            )
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    config_path = src_dir / "config.json"
    tokens_path = src_dir / "tokens.json"
    model_path = src_dir / "model.safetensors"
    tok_src_dir = src_dir / "tokenizer"

    for required in (config_path, tokens_path, model_path, tok_src_dir):
        if not required.exists():
            raise FileNotFoundError(f"Missing required checkpoint path: {required}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("format") != "TZF3":
        raise ValueError(f"Expected TZF3 checkpoint, got format={config.get('format')!r}")

    runtime_cfg = config["runtime_config"]
    shared = int(runtime_cfg["shared"])
    lang_size = int(runtime_cfg["lang_size"])
    n_langs = int(runtime_cfg["n_langs"])
    old_vocab = int(runtime_cfg["vocab"])

    if shared + n_langs * lang_size != old_vocab:
        raise ValueError(
            f"Inconsistent runtime_config: shared({shared}) + n_langs({n_langs}) * "
            f"lang_size({lang_size}) != vocab({old_vocab})"
        )

    langs = _read_ordered_langs(config, n_langs)
    tag_lang = "en" if "en" in langs else langs[0]
    placeholders = [f"<unused_tag_{idx:02d}>" for idx in range(n_add)]

    # 1. Expand SentencePiece models for every language.
    tok_dst_dir = dst_dir / "tokenizer"
    tok_dst_dir.mkdir(parents=True, exist_ok=True)
    for meta_name in ("own.json", "extra.json"):
        meta_src = tok_src_dir / meta_name
        if meta_src.exists():
            shutil.copy2(meta_src, tok_dst_dir / meta_name)

    for lang in langs:
        pieces_to_add = tags_list if lang == tag_lang else placeholders
        expand_sentencepiece_model(
            src_model=tok_src_dir / lang / "tokenizer.model",
            dst_model=tok_dst_dir / lang / "tokenizer.model",
            pieces_to_add=pieces_to_add,
            expected_old_size=lang_size,
        )

    # 2. Write updated tokens.json and tokens.txt.
    old_tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    new_tokens = _build_tokens_json(
        old_tokens=old_tokens,
        shared=shared,
        lang_size=lang_size,
        langs=langs,
        tag_lang=tag_lang,
        tags=tags_list,
        placeholders=placeholders,
    )
    new_lang_size = lang_size + n_add
    new_vocab = shared + n_langs * new_lang_size

    (dst_dir / "tokens.json").write_text(
        json.dumps(new_tokens, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (dst_dir / "tokens.txt").write_text(
        "".join(f"{piece} {idx}\n" for idx, piece in enumerate(new_tokens)),
        encoding="utf-8",
    )

    # 3. Resize vocab tensors in model.safetensors (single-pass load).
    expected_set = set(expected_vocab_keys)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    resized_keys: list[str] = []
    out_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(model_path), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        all_keys = list(f.keys())

        # Detect unexpected tensors referencing old_vocab before resizing.
        vocab_dim_keys = []
        for k in all_keys:
            shape = tuple(f.get_slice(k).get_shape())
            if old_vocab in shape:
                vocab_dim_keys.append((k, shape))
                if k not in expected_set:
                    raise ValueError(
                        f"Unexpected tensor with vocab dim {old_vocab}: {k} shape={shape}"
                    )
                if shape[0] != old_vocab:
                    raise ValueError(
                        f"Vocab tensor {k} does not have vocab on dim 0: shape={shape}"
                    )

        missing_expected = sorted(expected_set - {k for k, _ in vocab_dim_keys})
        if missing_expected:
            raise ValueError(f"Missing expected vocab tensors: {missing_expected}")

        for k in all_keys:
            tensor = f.get_tensor(k)
            if k in expected_set:
                out_tensors[k] = _resize_vocab_tensor(
                    tensor=tensor,
                    shared=shared,
                    lang_size=lang_size,
                    n_langs=n_langs,
                    n_add=n_add,
                    generator=generator,
                )
                resized_keys.append(k)
            else:
                out_tensors[k] = tensor

    metadata["ner_tag_count"] = str(n_add)
    metadata["ner_tag_lang"] = tag_lang
    metadata["ner_vocab_seed"] = str(seed)
    save_file(out_tensors, str(dst_dir / "model.safetensors"), metadata=metadata)
    del out_tensors

    # 4. Copy auxiliary EOU head if present.
    eou_src = src_dir / "eou_head.dequantized.safetensors"
    if eou_src.exists():
        shutil.copy2(eou_src, dst_dir / "eou_head.dequantized.safetensors")

    # 5. Write updated config.json.
    new_config = json.loads(json.dumps(config))
    new_config["runtime_config"]["lang_size"] = new_lang_size
    new_config["runtime_config"]["vocab"] = new_vocab
    (dst_dir / "config.json").write_text(
        json.dumps(new_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    tag_lang_idx = langs.index(tag_lang)
    tag_global_start = shared + tag_lang_idx * new_lang_size + lang_size
    tag_global_end = tag_global_start + n_add - 1

    return {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "format": config["format"],
        "shared": shared,
        "langs": langs,
        "tag_lang": tag_lang,
        "lang_size_old": lang_size,
        "lang_size_new": new_lang_size,
        "vocab_old": old_vocab,
        "vocab_new": new_vocab,
        "n_tags_added": n_add,
        "tag_local_range": [lang_size, lang_size + n_add - 1],
        "tag_global_range": [tag_global_start, tag_global_end],
        "resized_keys": sorted(resized_keys),
        "seed": seed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("tinyasr_work/checkpoints/float32/en-ru-uk"),
        help="Source TZF3 float32 checkpoint directory",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("tinyasr_work/ner_init"),
        help="Destination expanded checkpoint directory",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for new rows")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace destination directory if non-empty",
    )
    args = parser.parse_args(argv)

    summary = extend_tinyasr_vocab(
        src_dir=args.src,
        dst_dir=args.dst,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
