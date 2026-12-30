"""Unit and integration tests for TZF3 vocabulary expansion and v5tok tag protection."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import sentencepiece as spm
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from src.common.tags import UNIVERSAL_TAGS
from src.data.extend_tinyasr_vocab import EXPECTED_VOCAB_KEYS, extend_tinyasr_vocab
from src.data.patch_v5tok_tags import (
    PATCH_MARKER,
    create_ner_recipe,
    patch_v5tok,
    protect_qmark_text,
    verify_tag_encoding,
)


def _train_tiny_sp(out_dir: Path, corpus_lines: list[str], vocab_size: int = 40) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "corpus.txt"
    corpus_path.write_text("\n".join(corpus_lines) + "\n", encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(out_dir / "tokenizer"),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        user_defined_symbols=[",", ".", "?", "!", ":", "…", "—", "-", '"'],
        normalization_rule_name="identity",
        byte_fallback=False,
        split_digits=True,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
    )
    corpus_path.unlink()


def _make_synthetic_tzf3(root: Path, shared: int = 32, lang_size: int = 40) -> tuple[Path, dict[str, torch.Tensor]]:
    langs = ["en", "ru", "uk"]
    n_langs = len(langs)
    vocab = shared + n_langs * lang_size

    corpora = {
        "en": [
            "Hello world, Rahul called today.",
            "Transfer 5000 rupees to Acme Bank.",
            "Meeting tomorrow at 5 pm!",
        ],
        "ru": [
            "Привет мир, сегодня встреча.",
            "Переведи 500 рублей Анне!",
        ],
        "uk": [
            "Привіт світ, зустріч завтра.",
            "Перекажи 500 гривень Івану!",
        ],
    }

    tok_dir = root / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "own.json").write_text(json.dumps({"ru": "ыэ", "uk": "їґ"}), encoding="utf-8")

    special = ["<blk>", "<sos/eos>", "<unk>", "▁", ",", ".", "?", "!", ":", "…", "—", "-", '"']
    tokens = list(special) + [f"<reserved{i}>" for i in range(len(special), shared)]
    sym = {"«": 13, "»": 14, "%": 15, "$": 16, "&": 17, "+": 18, "/": 19, "№": 20, "€": 21, "£": 22}
    for ch, gid in sym.items():
        tokens[gid] = ch
    shared_set = set(special)

    for lang in langs:
        _train_tiny_sp(tok_dir / lang, corpora[lang], vocab_size=lang_size)
        sp = spm.SentencePieceProcessor(model_file=str(tok_dir / lang / "tokenizer.model"))
        for i in range(lang_size):
            piece = sp.id_to_piece(i)
            tokens.append(piece if piece not in shared_set else f"<dup:{lang}:{piece}>")

    assert len(tokens) == vocab
    (root / "tokens.json").write_text(json.dumps(tokens, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    config = {
        "format": "TZF3",
        "architecture": "zipformer",
        "runtime_config": {
            "shared": shared,
            "lang_size": lang_size,
            "n_langs": n_langs,
            "vocab": vocab,
            "decoder_dim": 16,
            "joiner_dim": 16,
        },
        "text_config": {"lang.0": "en", "lang.1": "ru", "lang.2": "uk"},
    }
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    gen = torch.Generator().manual_seed(123)
    tensors: dict[str, torch.Tensor] = {}
    for key in EXPECTED_VOCAB_KEYS:
        if key.endswith(".bias"):
            tensors[key] = torch.randn(vocab, generator=gen)
        else:
            tensors[key] = torch.randn((vocab, 16), generator=gen) * 2.5
    tensors["lang_embed.weight"] = torch.randn((16, 8), generator=gen)
    tensors["encoder.dummy.weight"] = torch.randn((8, 8), generator=gen)

    save_file(tensors, str(root / "model.safetensors"), metadata={"format": "pt", "precision": "float32"})
    return root, tensors


class TestExtendTinyASRVocab(unittest.TestCase):
    def test_synthetic_tzf3_expansion_and_weight_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, orig_tensors = _make_synthetic_tzf3(tmp_path / "src", shared=32, lang_size=40)
            dst1 = tmp_path / "dst1"
            dst2 = tmp_path / "dst2"

            summary = extend_tinyasr_vocab(src, dst1, seed=42)
            extend_tinyasr_vocab(src, dst2, seed=42)

            self.assertEqual(summary["lang_size_old"], 40)
            self.assertEqual(summary["lang_size_new"], 64)
            self.assertEqual(summary["vocab_old"], 152)
            self.assertEqual(summary["vocab_new"], 224)
            self.assertEqual(summary["tag_local_range"], [40, 63])
            self.assertEqual(summary["tag_global_range"], [72, 95])
            self.assertEqual(len(summary["resized_keys"]), 7)

            # Non-tag tokenization unchanged.
            sp_old = spm.SentencePieceProcessor(model_file=str(src / "tokenizer/en/tokenizer.model"))
            sp_new = spm.SentencePieceProcessor(model_file=str(dst1 / "tokenizer/en/tokenizer.model"))
            self.assertEqual(sp_new.get_piece_size(), 64)
            for sample in ("Hello world, Rahul called today.", "Transfer 5000 rupees."):
                self.assertEqual(sp_new.encode(sample, out_type=str), sp_old.encode(sample, out_type=str))
                self.assertEqual(sp_new.encode(sample, out_type=int), sp_old.encode(sample, out_type=int))

            # Every single one of the 24 tags encodes atomically in en/tokenizer.model.
            for idx, tag in enumerate(UNIVERSAL_TAGS):
                pieces = [p for p in sp_new.encode(tag, out_type=str) if p != "▁"]
                self.assertEqual(pieces, [tag], f"Tag {tag} split into {pieces}")
                self.assertEqual(sp_new.piece_to_id(tag), 40 + idx)

            # Placeholder counts match for ru and uk.
            for lang in ("ru", "uk"):
                sp_l = spm.SentencePieceProcessor(model_file=str(dst1 / f"tokenizer/{lang}/tokenizer.model"))
                self.assertEqual(sp_l.get_piece_size(), 64)
                vocab_lines = (dst1 / f"tokenizer/{lang}/tokenizer.vocab").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(vocab_lines), 64)

            # config.json, tokens.json, tokens.txt consistency.
            cfg = json.loads((dst1 / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["runtime_config"]["shared"], 32)
            self.assertEqual(cfg["runtime_config"]["lang_size"], 64)
            self.assertEqual(cfg["runtime_config"]["vocab"], 224)

            tokens = json.loads((dst1 / "tokens.json").read_text(encoding="utf-8"))
            self.assertEqual(len(tokens), 224)
            self.assertEqual(tokens[72:96], UNIVERSAL_TAGS)

            tokens_txt = (dst1 / "tokens.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(tokens_txt), 224)
            self.assertEqual(tokens_txt[72], f"{UNIVERSAL_TAGS[0]} 72")
            self.assertEqual(tokens_txt[95], f"{UNIVERSAL_TAGS[-1]} 95")

            # Verify exact row-by-row weight preservation and init statistics.
            with safe_open(str(dst1 / "model.safetensors"), framework="pt", device="cpu") as f1, \
                 safe_open(str(dst2 / "model.safetensors"), framework="pt", device="cpu") as f2:
                self.assertEqual(f1.metadata()["ner_tag_count"], "24")
                self.assertTrue(torch.equal(f1.get_tensor("lang_embed.weight"), orig_tensors["lang_embed.weight"]))
                self.assertTrue(torch.equal(f1.get_tensor("encoder.dummy.weight"), orig_tensors["encoder.dummy.weight"]))

                for key in EXPECTED_VOCAB_KEYS:
                    w_old = orig_tensors[key]
                    w_new = f1.get_tensor(key)
                    w_new2 = f2.get_tensor(key)
                    self.assertEqual(w_new.shape[0], 224)
                    # Deterministic across runs with same seed.
                    self.assertTrue(torch.equal(w_new, w_new2))
                    # Shared block verbatim.
                    self.assertTrue(torch.equal(w_new[:32], w_old[:32]))
                    # en, ru, uk original blocks shifted accurately.
                    self.assertTrue(torch.equal(w_new[32:72], w_old[32:72]))
                    self.assertTrue(torch.equal(w_new[96:136], w_old[72:112]))
                    self.assertTrue(torch.equal(w_new[160:200], w_old[112:152]))

                    new_rows = torch.cat([w_new[72:96], w_new[136:160], w_new[200:224]], dim=0)
                    if key.endswith(".bias"):
                        self.assertTrue(torch.equal(new_rows, torch.zeros_like(new_rows)))
                    else:
                        expected_std = float(w_old.float().std(unbiased=False).item()) * 0.5
                        actual_std = float(new_rows.float().std(unbiased=False).item())
                        self.assertAlmostEqual(actual_std, expected_std, delta=expected_std * 0.25)

    def test_refuses_double_expansion_and_unexpected_vocab_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, orig_tensors = _make_synthetic_tzf3(tmp_path / "src", shared=32, lang_size=40)
            dst = tmp_path / "dst"
            extend_tinyasr_vocab(src, dst, seed=7)

            with self.assertRaises(ValueError):
                extend_tinyasr_vocab(dst, tmp_path / "dst_twice", seed=7)

            # Add unexpected vocab-sized tensor.
            bad_src = tmp_path / "bad_src"
            shutil.copytree(src, bad_src)
            orig_tensors["surprise_head.weight"] = torch.zeros((152, 4))
            save_file(orig_tensors, str(bad_src / "model.safetensors"))
            with self.assertRaises(ValueError):
                extend_tinyasr_vocab(bad_src, tmp_path / "bad_dst", seed=7)


class TestPatchV5TokTags(unittest.TestCase):
    def test_protect_qmark_preserves_closing_tags_and_masks_outside(self) -> None:
        text = "Transfer [MONEY] 5000 rupees [/MONEY] (50% off) to [PER] Rahul [/PER]!"
        masked, marks = protect_qmark_text(text)
        self.assertIn("[/MONEY]", masked)
        self.assertIn("[/PER]", masked)
        self.assertIn('(50" off)', masked)
        self.assertEqual(marks, ["%"])

    def test_patch_and_recipe_are_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "recipes").mkdir(parents=True)
            (tmp_path / "recipes" / "zipformer_tdt.json").write_text(
                json.dumps({"recipe": "zipformer_v9a", "tokenizer_size": 1024, "args": {}}),
                encoding="utf-8",
            )
            recipe_path = create_ner_recipe(tmp_path, tokenizer_size=1048)
            recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
            self.assertEqual(recipe["tokenizer_size"], 1048)

            v5_src = Path("tinyasr_work/train/support/v5tok.py")
            if v5_src.exists():
                v5_copy = tmp_path / "v5tok.py"
                text = v5_src.read_text(encoding="utf-8")
                if PATCH_MARKER not in text:
                    v5_copy.write_text(text, encoding="utf-8")
                    res1 = patch_v5tok(v5_copy)
                    res2 = patch_v5tok(v5_copy)
                    self.assertTrue(res1["modified"])
                    self.assertEqual(res2["status"], "already_patched")
                    self.assertFalse(res2["modified"])
                    self.assertIn(PATCH_MARKER, v5_copy.read_text(encoding="utf-8"))


class TestRealNerInitIntegration(unittest.TestCase):
    def test_real_ner_init_checkpoint(self) -> None:
        ner_dir = Path("tinyasr_work/ner_init")
        v5tok_path = Path("tinyasr_work/train/support/v5tok.py")
        if not ner_dir.exists() or not (ner_dir / "model.safetensors").exists():
            self.skipTest("tinyasr_work/ner_init not present")

        cfg = json.loads((ner_dir / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["runtime_config"]["shared"], 32)
        self.assertEqual(cfg["runtime_config"]["lang_size"], 1048)
        self.assertEqual(cfg["runtime_config"]["vocab"], 3176)

        tokens = json.loads((ner_dir / "tokens.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tokens), 3176)
        self.assertEqual(tokens[1056:1080], UNIVERSAL_TAGS)

        sp_en = spm.SentencePieceProcessor(model_file=str(ner_dir / "tokenizer/en/tokenizer.model"))
        self.assertEqual(sp_en.get_piece_size(), 1048)
        self.assertIn("[PER]", sp_en.encode("[PER] Rahul [/PER]", out_type=str))
        self.assertIn("[/PER]", sp_en.encode("[PER] Rahul [/PER]", out_type=str))

        with safe_open(str(ner_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            self.assertEqual(len(list(f.keys())), 798)
            for key in EXPECTED_VOCAB_KEYS:
                self.assertEqual(f.get_slice(key).get_shape()[0], 3176)

        if v5tok_path.exists():
            report = verify_tag_encoding(ner_dir / "tokenizer", v5tok_path, tokenizer_size=1048)
            self.assertTrue(report["all_24_tags_atomic_sp"])
            self.assertTrue(report["v5_tags_and_symbols_preserved"])


if __name__ == "__main__":
    unittest.main()
