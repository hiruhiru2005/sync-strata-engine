"""The script guard (serve/script_guard.py): character classes, the token table, a request's decision, the engine key and
the server's wiring.  The table is also built from real vocabularies when STRATA_TEST_TOKENIZER_DIRS names their folders
(os.pathsep between them: vocab.json, merges.txt, token_type.json, tokenizer.json) - the Qwen4 (Melc) and the
Flash-Next (Sync) tokenizers on the PC that has them; without the variable that case is skipped."""
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve import script_guard as G
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, script_guard_args
from serve.frontend import ChatTemplate

JA, HANS, HANT, KO = 1, 2, 4, 8

HIRAGANA_NO = "の"            # kana
KONNICHIWA = "こんにちは"
ZHE_S = "这"                  # simplified only
ZHE_T = "這"                  # traditional (cp932 and euc_kr write it too)
GUO_S = "国"                  # cp932 and gb2312
NI = "你"                     # gb2312 and big5, not cp932
HAN_KO = "한"                 # hangul
BOPOMOFO = "ㄅ"
TOKYO = "東京"            # written by several classes alike


class FakeTokenizer:
    """tokens as bytes, as strata_tokenizer's token_bytes gives them (a piece of a character is not UTF-8 alone)."""

    def __init__(self, pieces):
        self.tokens = list(pieces)

    def token_bytes(self, i):
        return self.tokens[i]


def fake_vocab():
    whole = [b"hello", b" the", b"<|im_start|>", b"1234", KONNICHIWA.encode(), HIRAGANA_NO.encode(), ZHE_S.encode(), ZHE_T.encode(),
             GUO_S.encode(), (NI + "好").encode(), HAN_KO.encode(), BOPOMOFO.encode(), (HIRAGANA_NO + HAN_KO).encode(),
             ("a" + ZHE_S + "b").encode(), TOKYO.encode(), "ー".encode(), "\U0001f600".encode()]
    return FakeTokenizer(whole + [ZHE_S.encode()[:2], ZHE_S.encode()[2:]])   # the last two: a character cut in two


class Characters(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(G.char_class(HIRAGANA_NO), JA)
        self.assertEqual(G.char_class("カ"), JA)                 # katakana
        self.assertEqual(G.char_class("ｶ"), JA)                 # half-width katakana
        self.assertEqual(G.char_class(HAN_KO), KO)
        self.assertEqual(G.char_class(BOPOMOFO), HANT)
        self.assertEqual(G.char_class(ZHE_S), HANS)
        self.assertEqual(G.char_class(ZHE_T), JA | HANT | KO)
        self.assertEqual(G.char_class(GUO_S), JA | HANS)
        self.assertEqual(G.char_class(NI), HANS | HANT)
        for ch in ["a", "1", " ", ".", "、", "・", "ー", "゠", "\U0001f600", "é"]:
            self.assertEqual(G.char_class(ch), G.NONE, ascii(ch))
        self.assertEqual(G.char_class("剝"), G.ALL)              # the yardstick's own exceptions: every class may write them
        self.assertEqual(G.char_class("\U00020b9f"), G.ALL)

    def test_text(self):
        self.assertEqual(G.text_class("hello"), G.NONE)
        self.assertEqual(G.text_class(KONNICHIWA), JA)
        self.assertEqual(G.text_class("a" + ZHE_S + "b"), HANS)
        self.assertEqual(G.text_class(GUO_S + ZHE_T), JA)           # (ja|hans) & (ja|hant|ko)
        self.assertEqual(G.text_class(HIRAGANA_NO + HAN_KO), 0)     # no class writes both: lowered by every guard
        self.assertEqual(G.text_class(""), G.NONE)


class Table(unittest.TestCase):
    def test_fake_vocabulary(self):
        tok = fake_vocab()
        table = G.token_classes(tok)
        self.assertEqual(len(table), len(tok.tokens))
        self.assertEqual(list(table), [G.NONE, G.NONE, G.NONE, G.NONE, JA, JA, HANS, JA | HANT | KO, JA | HANS, HANS | HANT, KO, HANT, 0,
                                       HANS, G.text_class(TOKYO), G.NONE, G.NONE, G.NONE, G.NONE])
        counts = G.table_counts(table)
        self.assertEqual(counts["tokens"], len(tok.tokens))
        self.assertEqual(counts["classed"], 11)
        # what a guard that keeps the reply in ja lowers: the engine's rule, (cls & need) == 0 and (cls & spare) == 0
        lowered = [i for i, c in enumerate(table) if c != G.NONE and not c & JA]
        self.assertEqual(lowered, [6, 9, 10, 11, 12, 13])
        self.assertEqual(counts["not_ja"], len(lowered))
        spared = [i for i, c in enumerate(table) if c != G.NONE and not c & JA and not c & HANS]
        self.assertEqual(spared, [10, 11, 12])                       # with hans spared, the simplified tokens stay

    def test_a_token_the_tokenizer_cannot_give(self):
        class Broken(FakeTokenizer):
            def token_bytes(self, i):
                if i == 1:
                    raise KeyError(i)
                return super().token_bytes(i)
        self.assertEqual(list(G.token_classes(Broken([ZHE_S.encode(), b"x", HAN_KO.encode()]))), [HANS, G.NONE, KO])

    def test_file(self):
        tok = fake_vocab()
        with tempfile.TemporaryDirectory() as d:
            path = G.write_token_classes(tok, d)
            self.assertEqual(path.read_bytes(), G.token_classes(tok))
            self.assertEqual(path.stat().st_size, len(tok.tokens))   # exactly one byte per token id: the engine checks the size
            stamp = path.stat().st_mtime_ns
            self.assertEqual(G.write_token_classes(tok, d), path)    # the same table again: nothing is written
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            self.assertEqual([p.name for p in Path(d).iterdir()], [path.name])
            self.assertIsNone(G.write_token_classes(FakeTokenizer([b"a", b"b", TOKYO.encode()[:1]]), d))   # nothing to guard

    def test_the_table_is_built_once_for_a_tokenizer(self):
        # (12/07, the review's C4) a server that starts its engine a second time - the split's fallback - asks for the table
        # again: the pass over the vocabulary is not made again, and the file it finds is not written again
        class Counting(FakeTokenizer):
            asked = 0

            def token_bytes(self, i):
                self.asked += 1
                return super().token_bytes(i)
        tok = Counting(fake_vocab().tokens)
        with tempfile.TemporaryDirectory() as d:
            path = G.write_token_classes(tok, d)
            self.assertEqual(tok.asked, len(tok.tokens))
            self.assertEqual(G.write_token_classes(tok, d), path)
            self.assertEqual(tok.asked, len(tok.tokens))             # the second start: no token asked for again
            self.assertEqual(path.read_bytes(), G.token_classes(FakeTokenizer(tok.tokens)))
            other = Counting(tok.tokens[:-1])                        # another tokenizer: its own table
            self.assertEqual(G.write_token_classes(other, d).stat().st_size, len(other.tokens))
            self.assertEqual(other.asked, len(other.tokens))
            self.assertEqual(G.write_token_classes(tok, d), path)    # ... and the first one's is built again, right
            self.assertEqual(path.read_bytes(), G.token_classes(FakeTokenizer(tok.tokens)))

    @unittest.skipUnless(os.environ.get("STRATA_TEST_TOKENIZER_DIRS"), "STRATA_TEST_TOKENIZER_DIRS names no tokenizer folder")
    def test_real_vocabularies(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import strata_tokenizer as ST
        for folder in os.environ["STRATA_TEST_TOKENIZER_DIRS"].split(os.pathsep):
            with self.subTest(folder=folder):
                vocab = json.loads(Path(folder, "vocab.json").read_text(encoding="utf-8"))
                tokens = [None] * len(vocab)
                for text, i in vocab.items():
                    tokens[i] = text
                cfg = json.loads(Path(folder, "tokenizer.json").read_text(encoding="utf-8"))
                tok = ST.Tokenizer(tokens, Path(folder, "merges.txt").read_text(encoding="utf-8").split("\n"),
                                   json.loads(Path(folder, "token_type.json").read_text()), cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)
                table = G.token_classes(tok)
                self.assertEqual(len(table), len(tokens))
                counts = G.table_counts(table)
                self.assertGreater(counts["not_ja"], 1000)
                self.assertGreater(counts["not_hans"], 1000)
                self.assertGreater(counts["not_ko"], 1000)
                for text, want in [(KONNICHIWA, JA), (ZHE_S, HANS), (HAN_KO, KO), ("hello", None)]:
                    for i in tok.encode(text):
                        if want is None:
                            self.assertEqual(table[i], G.NONE)
                        elif table[i] != G.NONE:                     # (a piece of a character says nothing)
                            self.assertEqual(table[i] & want, want, (ascii(text), i))
                # a token of simplified-only characters is outside ja; kana is outside hans
                self.assertTrue(any(table[i] != G.NONE and not table[i] & JA for i in tok.encode(ZHE_S + "是什么")))
                self.assertTrue(any(table[i] != G.NONE and not table[i] & HANS for i in tok.encode(KONNICHIWA)))
                with tempfile.TemporaryDirectory() as d:
                    self.assertEqual(G.write_token_classes(tok, d).stat().st_size, len(tokens))


GA = "가"                     # EA B0 80: every character EA B0 can still become is hangul


def pieces_entries(table):
    """A pieces table's (id, lead, tail) entries and its class bytes."""
    n, ne = struct.unpack_from("<II", table, 4)
    return [struct.unpack_from("<III", table, 12 + 12 * e) for e in range(ne)], table[12 + 12 * ne:]


class Pieces(unittest.TestCase):
    """(12/07) a character written in pieces: 你 as [E4 BD] + [A0], each saying nothing by itself"""

    def test_split_and_shape(self):
        b = bytes
        self.assertEqual(G.piece_split(b([0xE4, 0xBD])), (b"", b"", b([0xE4, 0xBD])))
        self.assertEqual(G.piece_split(b([0xA0])), (b([0xA0]), b"", b""))
        self.assertEqual(G.piece_split(b([0xA0, 0xE5])), (b([0xA0]), b"", b([0xE5])))
        self.assertEqual(G.piece_split(b"a" + b([0xE4])), (b"", b"a", b([0xE4])))
        self.assertEqual(G.piece_split(NI.encode()), (b"", NI.encode(), b""))
        self.assertEqual(G.piece_split("\U0001f600".encode()), (b"", "\U0001f600".encode(), b""))
        self.assertEqual(G.piece_split("\U0001f600".encode()[:3]), (b"", b"", "\U0001f600".encode()[:3]))
        self.assertEqual(G.piece_split(b([0x80] * 5)), (b([0x80] * 5), b"", b""))
        self.assertEqual(G.piece_split(b([0xC0])), (b"", b([0xC0]), b""))                 # begins nothing: not UTF-8 at all
        self.assertEqual(G.piece_split(NI.encode() + b([0x80])), (b"", NI.encode() + b([0x80]), b""))   # a stray byte after 你
        # the engine's shapes (logit_bias.hpp: kPieceCount 7, kPieceRest 8)
        self.assertEqual(G.piece_shape(b([0xE4, 0xBD])), (0, 2 | 0xE4 << 8 | 0xBD << 16))
        self.assertEqual(G.piece_shape(b([0xA0])), (1 | 0xA0 << 8, 0))
        self.assertEqual(G.piece_shape(b([0xA0, 0xE5])), (1 | 8 | 0xA0 << 8, 1 | 0xE5 << 8))
        self.assertEqual(G.piece_shape(b([0xBD, 0xA0])), (2 | 0xBD << 8 | 0xA0 << 16, 0))
        self.assertEqual(G.piece_shape(b([0x80, 0x81, 0x82, 0x83])), (4 | 0x80 << 8 | 0x81 << 16 | 0x82 << 24, 0))
        self.assertEqual(G.piece_shape("\U0001f600".encode()[:3]), (0, 3 | 0xF0 << 8 | 0x9F << 16 | 0x98 << 24))
        for whole in [b"hello", NI.encode(), b([0xC0]), b""]:
            self.assertEqual(G.piece_shape(whole), (0, 0), whole)

    def test_end_class(self):
        b = bytes
        self.assertEqual(G.end_class(GA.encode()[:2]), KO)              # EA B0: hangul alone follows (a dead start for ja)
        self.assertEqual(G.end_class(b([0xE3, 0x81])), JA)               # U+3040..U+307F: hiragana alone
        self.assertEqual(G.end_class(b([0xE3, 0x82])), G.NONE)           # U+3080..U+30BF holds the double hyphen, which says nothing
        self.assertEqual(G.end_class(b([0xE4, 0xBD])), G.NONE)           # 你 何 使 - and ideographs in none of the four sets
        for start in [[0xE4], [0xEA], [0xC3], [0xF0], [0xF0, 0xA0], [0xE0, 0x80], [0xED, 0xA0], [0xF4, 0x90]]:
            self.assertEqual(G.end_class(b(start)), G.NONE, start)       # (an overlong start, a surrogate, past U+10FFFF: nothing finishes them)

    def test_table(self):
        b = bytes
        ga = GA.encode()
        tok = FakeTokenizer([ga[:2], b"a" + ga[:2], b([0xE3, 0x81]), b([0xE4, 0xBD]), b([0xA0]), b([0xBD, 0xA0]) + NI.encode(),
                             b([0xE0, 0x80]), b([0xC0]), b([0xA0]) + GUO_S.encode() + ga[:2]])
        # the dead starts take the class of what they can become; a token's whole characters count after the bytes it begins
        # with; a start every guard keeps something of, and a byte that is no UTF-8, say nothing; 国 then a hangul start: no class
        self.assertEqual(list(G.token_classes(tok)), [KO, KO, JA, G.NONE, G.NONE, HANS | HANT, G.NONE, G.NONE, 0])

    def test_pieces_table(self):
        ga = GA.encode()
        tok = FakeTokenizer([b"hello", NI.encode()[:2], NI.encode()[2:], ga[:2], bytes([0xA0, 0xE5]), NI.encode()])
        table = G.token_pieces(tok)
        self.assertEqual(table[:4], b"SGP1")
        self.assertEqual(struct.unpack_from("<II", table, 4), (6, 4))
        self.assertEqual(len(table), 12 + 12 * 4 + 65536)
        entries, cls = pieces_entries(table)
        self.assertEqual(entries, [(1, 0, 2 | 0xE4 << 8 | 0xBD << 16), (2, 1 | 0xA0 << 8, 0), (3, 0, 2 | 0xEA << 8 | 0xB0 << 16),
                                   (4, 1 | 8 | 0xA0 << 8, 1 | 0xE5 << 8)])
        for ch in [NI, GUO_S, ZHE_S, HAN_KO, GA, HIRAGANA_NO, "a", "ー", BOPOMOFO, "é", "剝"]:
            self.assertEqual(cls[ord(ch)], G.char_class(ch), ascii(ch))
        self.assertEqual(cls[0xD800], G.NONE)

    def test_file(self):
        tok = FakeTokenizer([b"hello", NI.encode()[:2], NI.encode()[2:]])
        saved = G._pieces_memo
        try:
            with tempfile.TemporaryDirectory() as d:
                path = G.write_token_pieces(tok, d)
                self.assertTrue(path.name.startswith("strata-token-pieces-"))
                self.assertEqual(path.read_bytes(), G.token_pieces(tok))
                stamp = path.stat().st_mtime_ns
                self.assertEqual(G.write_token_pieces(tok, d), path)    # the same table again: nothing is written
                self.assertEqual(path.stat().st_mtime_ns, stamp)
                self.assertEqual([p.name for p in Path(d).iterdir()], [path.name])
                self.assertIsNone(G.write_token_pieces(FakeTokenizer([b"a", NI.encode()]), d))   # no piece in this vocabulary
        finally:
            G._pieces_memo = saved

    def test_engine_args(self):
        tok = fake_vocab()                                               # (这 cut in two: it has pieces)
        with tempfile.TemporaryDirectory() as d:
            classes = Path(d, "classes.bin")
            saved, saved_memo, saved_marks = tempfile.tempdir, G._pieces_memo, G._marks_memo
            tempfile.tempdir = d
            try:
                st = G.Settings("auto", 3.0, 32, 3)
                args = G.engine_args(classes, tok, st, lambda text: text == b"--token-pieces")
                self.assertEqual(args[:3], ["--token-classes", str(classes), "--token-pieces"])
                self.assertEqual(Path(args[3]).read_bytes(), G.token_pieces(tok))
                self.assertEqual(G.engine_args(classes, tok, st, lambda text: False), ["--token-classes", str(classes)])   # an older engine
                self.assertEqual(G.engine_args(classes, FakeTokenizer([b"a", NI.encode()]), st, lambda text: True),
                                 ["--token-classes", str(classes)])     # no piece in this vocabulary: nothing to do
                st3 = G.Settings("auto", 3.0, 32, 3, 3.0)                # with the word guard: both tables
                both = G.engine_args(classes, word_vocab_with_pieces(), st3, lambda text: True)
                self.assertEqual([a for a in both if a.startswith("--")], ["--token-classes", "--token-pieces", "--token-marks"])
            finally:
                tempfile.tempdir, G._pieces_memo, G._marks_memo = saved, saved_memo, saved_marks

    @unittest.skipUnless(os.environ.get("STRATA_TEST_TOKENIZER_DIRS"), "STRATA_TEST_TOKENIZER_DIRS names no tokenizer folder")
    def test_real_vocabularies(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import strata_tokenizer as ST
        for folder in os.environ["STRATA_TEST_TOKENIZER_DIRS"].split(os.pathsep):
            with self.subTest(folder=folder):
                vocab = json.loads(Path(folder, "vocab.json").read_text(encoding="utf-8"))
                tokens = [None] * len(vocab)
                for text, i in vocab.items():
                    tokens[i] = text
                cfg = json.loads(Path(folder, "tokenizer.json").read_text(encoding="utf-8"))
                tok = ST.Tokenizer(tokens, Path(folder, "merges.txt").read_text(encoding="utf-8").split("\n"),
                                   json.loads(Path(folder, "token_type.json").read_text()), cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)
                table = G.token_pieces(tok)
                self.assertEqual(struct.unpack_from("<I", table, 4)[0], len(tokens))
                entries, cls = pieces_entries(table)
                self.assertGreater(len(entries), 100)
                for i, lead, tail in entries:                            # each entry is the token's own shape
                    self.assertEqual((lead, tail), G.piece_shape(bytes(tok.token_bytes(i))), i)
                self.assertEqual(cls[ord(NI)], HANS | HANT)
                classes = G.token_classes(tok)
                dead = [i for i, lead, tail in entries if tail and G.end_class(G.piece_split(bytes(tok.token_bytes(i)))[2]) == KO]
                self.assertGreater(len(dead), 100)                       # the starts only hangul can follow: lowered under ja
                self.assertTrue(all(classes[i] != G.NONE and not classes[i] & JA for i in dead))


def word_vocab_with_pieces():
    """Word tokens and CJK ends (the word guard's table has something to do) and 你 cut in two (the pieces table too)."""
    class WithPieces(FakeWordTokenizer):
        def __init__(self, pieces):
            FakeTokenizer.__init__(self, pieces)
            self.ids = {}
            for i, p in enumerate(self.tokens):
                try:
                    self.ids[p.decode("utf-8")] = i
                except UnicodeDecodeError:                               # a piece: no text of its own to encode
                    pass
    return WithPieces([b"git", b" git", b"foo", HIRAGANA_NO.encode(), "と".encode(), b" ", b"(", b"\n", NI.encode()[:2], NI.encode()[2:]])


def user(text):
    return {"role": "user", "content": text}


class Decision(unittest.TestCase):
    def test_decide(self):
        ja = KONNICHIWA + "。今日の天気は？"
        self.assertEqual(G.decide(G.messages_evidence([user(ja)])), (JA, 0))
        self.assertEqual(G.decide(G.messages_evidence([user(ZHE_S + "是什么？")])), (HANS, 0))
        self.assertEqual(G.decide(G.messages_evidence([user("안녕하세요")])), (KO, 0))
        self.assertIsNone(G.decide(G.messages_evidence([user("hello there")])))
        self.assertIsNone(G.decide(G.messages_evidence([user(TOKYO)])))     # several classes write it alike: no decision
        self.assertIsNone(G.decide({}))
        # a text handed over inside a Japanese request: its classes are left alone
        need, spare = G.decide(G.messages_evidence([user("次の文を訳して：" + ZHE_S + "是什么")]))
        self.assertEqual(need, JA)
        self.assertTrue(spare & HANS)
        need, spare = G.decide(G.messages_evidence([user(ja + " " + HAN_KO)]))
        self.assertEqual((need, spare), (JA, KO))

    def test_roles_and_parts(self):
        # the assistant's own replies and tool results are not counted: a mix-in that got through frees nothing
        msgs = [{"role": "system", "content": "日本語で答えてください"},
                {"role": "assistant", "content": ZHE_S * 50}, {"role": "tool", "content": HAN_KO * 50},
                {"role": "user", "content": [{"type": "text", "text": "ありがとう"}, {"type": "image", "source": "x"},
                                             {"type": "tool_result", "content": ZHE_S * 50}]}]
        self.assertEqual(G.decide(G.messages_evidence(msgs)), (JA, 0))
        self.assertEqual(G.messages_evidence([{"role": "user"}, {"role": "user", "content": None}, "x", None]), {})
        self.assertEqual(G.messages_evidence(None), {})

    def test_long_texts_are_counted_once(self):
        text = KONNICHIWA * 100
        first = G.text_evidence(text)
        self.assertEqual(first, {JA: 500})
        self.assertIs(G.text_evidence(KONNICHIWA * 100), first)       # an equal text of a later request
        self.assertEqual(G.text_evidence("x" * 1000), {})

    def test_the_memo_does_not_keep_the_texts(self):
        # (12/07, the review's C1) the memo's keys are a text's SHA-1 and length - 512 long documents are not kept as keys
        a, b = KONNICHIWA * 60 + ZHE_S * 300, KONNICHIWA * 60 + HAN_KO * 300   # the same length, other characters
        self.assertEqual(len(a), len(b))
        ea, eb = G.text_evidence(a), G.text_evidence(b)
        self.assertEqual(ea, {JA: 300, HANS: 300})
        self.assertEqual(eb, {JA: 300, KO: 300})
        self.assertIs(G.text_evidence(a), ea)
        self.assertIs(G.text_evidence(b), eb)
        for key in G._text_memo:
            self.assertIsInstance(key, tuple)
            self.assertEqual((type(key[0]), len(key[0]), type(key[1])), (bytes, 20, int))
        # a text JSON may carry that is not UTF-8 by itself (a lone surrogate) is counted, not raised
        self.assertEqual(G.text_evidence("\ud83d" + KONNICHIWA * 100), {JA: 500})
        for _ in range(3):                                           # the memo stays bounded
            for k in range(G._TEXT_MAX + 8):
                G.text_evidence(f"{k:05d}" + KONNICHIWA * 60)
        self.assertLessEqual(len(G._text_memo), G._TEXT_MAX)

    def test_request(self):
        st = G.settings({}, environ={})
        self.assertEqual(st, G.Settings("auto", 3.0, 32, 3))
        msgs = [user(KONNICHIWA)]
        self.assertEqual(G.request_guard({}, st, msgs), (JA, 0, 3.0, 32, 3))
        self.assertEqual(G.request_guard({"strata_script_guard": True}, st, msgs), (JA, 0, 3.0, 32, 3))
        self.assertEqual(G.request_guard({"strata_script_guard": 6}, st, msgs), (JA, 0, 6.0, 32, 3))
        self.assertIsNone(G.request_guard({"strata_script_guard": False}, st, msgs))
        self.assertIsNone(G.request_guard({}, st, [user("hello")]))
        self.assertIsNone(G.request_guard({}, G.settings({"script_guard": "off"}, environ={}), msgs))
        for bad in [0, -1, 101, "3", [3], float("nan"), float("inf")]:
            with self.subTest(bad=str(bad)), self.assertRaises(ValueError):
                G.request_guard({"strata_script_guard": bad}, st, msgs)
            with self.assertRaises(ValueError):                      # ... also when the guard is off: a bad value is a 400 either way
                G.request_guard({"strata_script_guard": bad}, G.settings({"script_guard": "off"}, environ={}), msgs)

    def test_a_bias_the_engine_would_read_as_zero(self):
        # (12/07, the review's C3) the engine reads the key's bias as a float and refuses 0: 1e-50 passed "above 0" here and
        # failed the request there (ERR guard).  The least bias is MIN_BIAS, for a request, the config and the key alike.
        st = G.settings({}, environ={})
        msgs = [user(KONNICHIWA)]
        self.assertEqual(G.MIN_BIAS, 1e-6)
        for bad in [1e-50, 1e-7, 9.9e-7, 5e-324]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    G.request_guard({"strata_script_guard": bad}, st, msgs)
                with self.assertRaises(ValueError):
                    G.settings({"script_guard_bias": bad}, environ={})
                self.assertEqual(G.engine_key((JA, 0, bad, 32, 3)), "")
        self.assertEqual(G.request_guard({"strata_script_guard": 1e-6}, st, msgs), (JA, 0, 1e-6, 32, 3))
        self.assertEqual(G.settings({"script_guard_bias": 1e-6}, environ={}).bias, 1e-6)
        key = G.engine_key((JA, 0, 1e-6, 32, 3))
        self.assertEqual(key, " guard=1:0:1e-06:32:3")
        self.assertGreater(float(key.split(":")[2]), 0.0)            # what the engine's strtof reads: above 0
        self.assertEqual(G.request_guard({"strata_script_guard": 100}, st, msgs), (JA, 0, 100.0, 32, 3))

    def test_apply(self):
        st = G.settings({}, environ={})
        msgs = [user(KONNICHIWA)]
        req = {}
        G.apply(req, st, {"guard": 1}, msgs)
        self.assertEqual(req[G.GUARD_KEY], (JA, 0, 3.0, 32, 3))
        for info in [{}, {"guard": 0}, {"logit_bias": 1}, None]:     # an engine that does not say guard=1 gets no key
            req = {G.GUARD_KEY: (JA, 0, 3.0, 32, 3)}
            G.apply(req, st, info, msgs)
            self.assertNotIn(G.GUARD_KEY, req)
        req = {G.GUARD_KEY: [8, 0, 100, 0, 0]}                        # a client's own value never stays
        G.apply(req, st, {"guard": 1}, [user("hello")])
        self.assertNotIn(G.GUARD_KEY, req)

    def test_apply_reads_no_message_for_an_engine_without_the_guard(self):
        # (12/07, the review's C2) Metal, an older engine, no table: the messages are not read at all
        class Unread:
            def __iter__(self):
                raise AssertionError("the messages were read")

            def __bool__(self):
                return True
        st = G.settings({}, environ={})
        for info in [{}, {"guard": 0}, None, "guard=1"]:
            req = {G.GUARD_KEY: (JA, 0, 3.0, 32, 3)}
            G.apply(req, st, info, Unread())
            self.assertNotIn(G.GUARD_KEY, req)
        with self.assertRaises(AssertionError):                      # (an engine with the guard does read them)
            G.apply({}, st, {"guard": 1}, Unread())
        G.apply({"strata_script_guard": False}, st, {"guard": 1}, Unread())   # ... unless the request asked for none
        for info in [{}, {"guard": 1}]:                              # a bad value is a 400 whatever the engine is
            with self.assertRaises(ValueError):
                G.apply({"strata_script_guard": "strong"}, st, info, [user(KONNICHIWA)])
            with self.assertRaises(ValueError):
                G.apply({"strata_script_guard": 1e-50}, st, info, [user(KONNICHIWA)])


class Settings(unittest.TestCase):
    def test_values(self):
        self.assertEqual(G.settings(None, environ={}), G.Settings("auto", 3.0, 32, 3))
        self.assertEqual(G.settings({"script_guard": "off"}, environ={}).mode, "off")
        self.assertEqual(G.settings({"script_guard": False}, environ={}).mode, "off")
        self.assertEqual(G.settings({"script_guard": True}, environ={}).mode, "auto")
        self.assertEqual(G.settings({"script_guard_bias": 6, "script_guard_window": 64, "script_guard_release": 0}, environ={}),
                         G.Settings("auto", 6.0, 64, 0))
        self.assertEqual(G.settings({}, environ={"STRATA_SCRIPT_GUARD": "0"}).mode, "off")
        self.assertEqual(G.settings({}, environ={"STRATA_SCRIPT_GUARD": "1"}).mode, "auto")
        for key, bad in [("script_guard", "on"), ("script_guard", 1), ("script_guard", None), ("script_guard_bias", 0), ("script_guard_bias", -3),
                         ("script_guard_bias", 101), ("script_guard_bias", "3"), ("script_guard_bias", True), ("script_guard_window", -1),
                         ("script_guard_window", 4097), ("script_guard_window", 1.5), ("script_guard_window", True),
                         ("script_guard_release", -1), ("script_guard_release", 4097), ("script_guard_release", "3")]:
            with self.subTest(key=key, bad=str(bad)), self.assertRaises(ValueError):
                G.settings({key: bad}, environ={})


class Wire(unittest.TestCase):
    def test_engine_key(self):
        self.assertEqual(G.engine_key((1, 0, 3.0, 32, 3)), " guard=1:0:3:32:3")
        self.assertEqual(G.engine_key((1, 6, 0.5, 0, 0)), " guard=1:6:0.5:0:0")
        self.assertEqual(G.engine_key((8, 15, 100, 4096, 4096)), " guard=8:15:100:4096:4096")
        for bad in [None, [1, 0, 3.0, 32, 3], (1, 0, 3.0, 32), (0, 0, 3.0, 32, 3), (256, 0, 3.0, 32, 3), (1, 256, 3.0, 32, 3), (1, 0, 0, 32, 3),
                    (1, 0, 101, 32, 3), (1, 0, 3.0, 4097, 3), (1, 0, 3.0, 32, -1), (True, 0, 3.0, 32, 3), (1.0, 0, 3.0, 32, 3),
                    (1, 0, "3", 32, 3), "1:0:3:32:3", {"need": 1}]:
            self.assertEqual(G.engine_key(bad), "", str(bad))

    def test_sampling_keys(self):
        self.assertEqual(StrataEngine.sampling_keys({G.GUARD_KEY: (1, 0, 3.0, 32, 3)}), " guard=1:0:3:32:3")
        self.assertEqual(StrataEngine.sampling_keys({"temperature": 0.7, G.GUARD_KEY: (1, 0, 3.0, 32, 3), "logit_bias": {"7": -100}}),
                         " temperature=0.7 logit_bias=7:-100 guard=1:0:3:32:3")
        self.assertEqual(StrataEngine.sampling_keys({G.GUARD_KEY: [1, 0, 3.0, 32, 3]}), "")   # JSON's list: a client cannot set it
        self.assertEqual(StrataEngine.sampling_keys({"strata_script_guard": 6}), "")           # the request field alone sends nothing
        self.assertNotIn("guard", StrataEngine.sampling_keys({G.GUARD_KEY: (1, 0, 3.0, 32, 3)}, hy4=True))
        self.assertNotIn("guard", StrataEngine.sampling_keys({G.GUARD_KEY: (1, 0, 3.0, 32, 3)}, inkling=True))

    def test_prepare_sets_the_request_key(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=4096)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertEqual(svc.script_guard.mode, "auto")
        msgs = [user(KONNICHIWA)]
        req = {}
        svc.prepare([dict(m) for m in msgs], None, {}, req=req)
        self.assertNotIn(G.GUARD_KEY, req)                            # the mock engine does not say guard=1
        engine.info = {**(getattr(engine, "info", None) or {}), "guard": 1}
        req = {G.GUARD_KEY: "client"}
        svc.prepare([dict(m) for m in msgs], None, {}, req=req)
        self.assertEqual(req[G.GUARD_KEY], (JA, 0, 3.0, 32, 3))
        req = {"strata_script_guard": False}
        svc.prepare([dict(m) for m in msgs], None, {}, req=req)
        self.assertNotIn(G.GUARD_KEY, req)
        req = {}
        svc.prepare([user("hello there")], None, {}, req=req)
        self.assertNotIn(G.GUARD_KEY, req)
        with self.assertRaises(ValueError):
            svc.prepare([dict(m) for m in msgs], None, {}, req={"strata_script_guard": "strong"})
        svc.script_guard = G.settings({"script_guard": "off"}, environ={})
        req = {}
        svc.prepare([dict(m) for m in msgs], None, {}, req=req)
        self.assertNotIn(G.GUARD_KEY, req)
        svc.prepare([dict(m) for m in msgs], None, {})                # without a request object: nothing to set, nothing raised

    def test_engine_arguments(self):
        tok = fake_vocab()
        with tempfile.TemporaryDirectory() as d:
            new = Path(d, "strata-new.exe")
            new.write_bytes(b"\x00\x01 --mtp-draft-vocab \x00 --token-classes \x00")
            old = Path(d, "strata-old.exe")
            old.write_bytes(b"\x00\x01 --mtp-draft-vocab \x00")
            saved = tempfile.tempdir
            tempfile.tempdir = d
            try:
                args = script_guard_args({"args": []}, str(new), tok)
                self.assertEqual(args[0], "--token-classes")
                self.assertEqual(Path(args[1]).read_bytes(), G.token_classes(tok))
                self.assertEqual(script_guard_args({"args": [], "script_guard": "auto"}, str(new), tok), args)
                self.assertEqual(script_guard_args({"args": [], "script_guard": "off"}, str(new), tok), [])
                self.assertEqual(script_guard_args({"args": []}, str(old), tok), [])               # an engine without the option
                self.assertEqual(script_guard_args({"args": []}, str(Path(d, "missing.exe")), tok), [])
                self.assertEqual(script_guard_args({"args": []}, str(new), FakeTokenizer([b"a", b"b"])), [])   # nothing to guard
                self.assertEqual(script_guard_args({"args": []}, str(new), SimpleNamespace()), [])  # a tokenizer without tokens: said, not raised
                with self.assertRaises(ValueError):
                    script_guard_args({"args": [], "script_guard": "on"}, str(new), tok)
            finally:
                tempfile.tempdir = saved


class FakeWordTokenizer(FakeTokenizer):
    """FakeTokenizer with an encoder: the longest known piece first, a KeyError for a character it does not know."""

    def __init__(self, pieces):
        super().__init__(pieces)
        self.ids = {p.decode("utf-8"): i for i, p in enumerate(self.tokens)}

    def encode(self, text, parse_special=False):
        out, at = [], 0
        while at < len(text):
            for end in range(len(text), at, -1):
                if text[at:end] in self.ids:
                    out.append(self.ids[text[at:end]])
                    at = end
                    break
            else:
                raise KeyError(text[at])
        return out


def word_vocab():
    return FakeWordTokenizer([b"git", b" git", b"re", b" re", b"base", b"merge", b" merge", b"Merge", b" Merge", b"foo", b" foo",
                              HIRAGANA_NO.encode(), "と".encode(), " と".encode(), b" ", b"(", b"\n", "の\n".encode()])


class WordGuard(unittest.TestCase):
    """The word guard (12/07, off by default): the marks, the settings, the words a request keeps, the keys."""

    def test_marks(self):
        W, A, N = G.MARK_WORD, G.MARK_AFTER, G.MARK_NEUTRAL
        for text, want in [("various", W), (" various", W), ("-release", W), ("_one", W), (" -simple", W), ("ab", W),
                           ("a", 0), ("Rebase", 0), (" Rebase", 0), ("abc1", 0), ("-a", 0), ("__", 0), ("--", N),
                           (HIRAGANA_NO, A), ("です。", A), (HIRAGANA_NO + " (", A), ("、", A), ("（", A), (HAN_KO, A),
                           (" ", N), ("(", N), ("**", N), (": ", N),
                           ("\n", 0), (HIRAGANA_NO + "\n", 0), ("`", 0), (HIRAGANA_NO + "`", 0), ('"', 0), (HIRAGANA_NO + '"', 0),
                           ("'", 0), ('",', 0), ("3", 0), ("", 0)]:
            self.assertEqual(G.text_mark(text), want, repr(text))
        tok = word_vocab()
        table = G.token_marks(FakeTokenizer(tok.tokens + [ZHE_S.encode()[:2]]))   # a piece of a character: 0
        self.assertEqual(len(table), len(tok.tokens) + 1)
        self.assertEqual(table[-1], 0)
        self.assertEqual(G.marks_counts(table), {"tokens": len(table), "word": 9, "after": 3, "neutral": 2})

    def test_settings(self):
        self.assertEqual(G.settings({}, environ={}).words, 0.0)                                   # off by default
        self.assertEqual(G.settings({"script_guard_words": 3}, environ={}).words, 3.0)
        self.assertEqual(G.settings({"script_guard_words": True}, environ={}).words, G.DEFAULT_BIAS)
        self.assertEqual(G.settings({"script_guard_words": False}, environ={}).words, 0.0)
        self.assertEqual(G.settings({"script_guard_words": 0}, environ={}).words, 0.0)
        self.assertEqual(G.settings({}, environ={"STRATA_SCRIPT_GUARD_WORDS": "2.5"}).words, 2.5)
        self.assertEqual(G.settings({"script_guard_words": 3}, environ={"STRATA_SCRIPT_GUARD_WORDS": "0"}).words, 0.0)
        self.assertEqual(G.settings({"script_guard_words": 3}, environ={"STRATA_SCRIPT_GUARD_WORDS": ""}).words, 3.0)
        for bad in ["3", -1, 101, [3]]:
            with self.subTest(bad=str(bad)), self.assertRaises(ValueError):
                G.settings({"script_guard_words": bad}, environ={})
        with self.assertRaises(ValueError):
            G.settings({}, environ={"STRATA_SCRIPT_GUARD_WORDS": "strong"})
        st2 = G.Settings("auto", 3.0, 32, 3, 2.0)
        self.assertEqual(G.request_words({}, st2), 2.0)
        self.assertEqual(G.request_words(None, st2), 2.0)
        self.assertEqual(G.request_words({"strata_script_guard_words": False}, st2), 0.0)
        self.assertEqual(G.request_words({"strata_script_guard_words": 4}, G.Settings("auto", 3.0, 32, 3)), 4.0)
        self.assertEqual(G.request_words({"strata_script_guard_words": True}, G.Settings("auto", 3.0, 32, 3)), G.DEFAULT_BIAS)
        for bad in ["x", -1, 101]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                G.request_words({"strata_script_guard_words": bad}, st2)

    def memo(self):
        tok = word_vocab()
        return tok, (tok, len(tok.tokens), G.token_marks(tok))

    def test_keep_ids(self):
        tok, memo = self.memo()
        msgs = [{"role": "system", "content": HIRAGANA_NO + " foo"},
                user("git " + HIRAGANA_NO + " rebase と Merge zz"),                 # zz: the tokenizer cannot give it (nothing kept)
                user("Current runtime context: foo"),                               # an English note beside the prompt: no CJK text
                {"role": "assistant", "content": "foo " + HIRAGANA_NO},
                {"role": "tool", "content": HIRAGANA_NO + " foo"},
                {"role": "user", "content": [{"type": "text", "text": HIRAGANA_NO + " GIT merge"}, {"type": "image_url"}]}]
        want = tuple(tok.ids[t] for t in ("git", " git", "re", " re", "merge", " merge"))
        self.assertEqual(G.keep_ids(msgs, memo), want)                               # "rebase" keeps its first piece "re" / " re"
        self.assertEqual(G.keep_ids(msgs[2:5], memo), ())
        self.assertEqual(G.keep_ids([user(HIRAGANA_NO + " foo")], memo), (tok.ids["foo"], tok.ids[" foo"]))
        self.assertEqual(G.keep_ids(None, memo), ())
        saved = G._marks_memo
        try:
            G._marks_memo = None
            self.assertEqual(G.keep_ids(msgs), ())                                  # no table built: the word guard is off
        finally:
            G._marks_memo = saved
        saved = G.KEEP_MAX
        try:
            G.KEEP_MAX = 3
            self.assertEqual(G.keep_ids(msgs, memo), want[:3])
        finally:
            G.KEEP_MAX = saved

    def test_apply(self):
        tok, memo = self.memo()
        st = G.Settings("auto", 3.0, 32, 3, 3.0)
        info = {"guard": 1, "wguard": 1}
        msgs = [user("git " + HIRAGANA_NO + " rebase")]
        keep = tuple(tok.ids[t] for t in ("git", " git", "re", " re"))
        saved = G._marks_memo
        try:
            G._marks_memo = memo
            req = {}
            G.apply(req, st, info, msgs)
            self.assertEqual(req[G.GUARD_KEY], (JA, 0, 3.0, 32, 3, 3.0, keep))
            self.assertEqual(G.engine_key(req[G.GUARD_KEY]), " guard=1:0:3:32:3 wguard=3 wkeep=" + ",".join(str(i) for i in keep))
            req = {}
            G.apply(req, st, info, [user(KONNICHIWA)])
            self.assertEqual(req[G.GUARD_KEY], (JA, 0, 3.0, 32, 3, 3.0))           # no Latin word: no seventh item
            req = {}
            G.apply(req, st, {"guard": 1}, msgs)                                     # an engine that does not say wguard=1
            self.assertEqual(req[G.GUARD_KEY], (JA, 0, 3.0, 32, 3))
            req = {}
            G.apply(req, G.settings({}, environ={}), info, msgs)                     # off by default
            self.assertEqual(req[G.GUARD_KEY], (JA, 0, 3.0, 32, 3))
            req = {"strata_script_guard_words": False}
            G.apply(req, st, info, msgs)
            self.assertEqual(req[G.GUARD_KEY], (JA, 0, 3.0, 32, 3))
            req = {"strata_script_guard": False}
            G.apply(req, st, info, msgs)
            self.assertNotIn(G.GUARD_KEY, req)                                       # no script guard: no word guard
            req = {}
            G.apply(req, st, info, [user("hello there")])
            self.assertNotIn(G.GUARD_KEY, req)
            with self.assertRaises(ValueError):
                G.apply({"strata_script_guard_words": "x"}, st, info, msgs)
            with self.assertRaises(ValueError):
                G.apply({"strata_script_guard_words": "x"}, st, {}, msgs)           # a bad value is a 400 whatever the engine is
            G._marks_memo = None
            req = {}
            G.apply(req, st, info, msgs)
            self.assertEqual(req[G.GUARD_KEY], (JA, 0, 3.0, 32, 3, 3.0))           # no table here: nothing kept
        finally:
            G._marks_memo = saved

    def test_engine_key(self):
        self.assertEqual(G.engine_key((1, 0, 3.0, 32, 3, 3.0)), " guard=1:0:3:32:3 wguard=3")
        self.assertEqual(G.engine_key((1, 0, 3.0, 32, 3, 0.5, (5, 7))), " guard=1:0:3:32:3 wguard=0.5 wkeep=5,7")
        for bad in [(), [5], (True,), (-1,), (5.0,), ("5",), tuple(range(G.KEEP_MAX + 1))]:
            self.assertEqual(G.engine_key((1, 0, 3.0, 32, 3, 3.0, bad)), " guard=1:0:3:32:3 wguard=3", str(bad)[:40])
        for bad_words in [0, -1, 101, True, "3", None]:
            self.assertEqual(G.engine_key((1, 0, 3.0, 32, 3, bad_words, (5,))), " guard=1:0:3:32:3", str(bad_words))
        self.assertEqual(G.engine_key((1, 0, 3.0, 32, 3, 3.0, (5,), 1)), "")      # eight items: not a guard
        self.assertEqual(G.engine_key((0, 0, 3.0, 32, 3, 3.0, (5,))), "")         # a bad guard sends no word guard either
        self.assertEqual(StrataEngine.sampling_keys({G.GUARD_KEY: (1, 0, 3.0, 32, 3, 3.0, (5,))}), " guard=1:0:3:32:3 wguard=3 wkeep=5")

    def test_engine_args(self):
        tok = word_vocab()
        with tempfile.TemporaryDirectory() as d:
            classes = Path(d, "classes.bin")
            saved, saved_memo = tempfile.tempdir, G._marks_memo
            tempfile.tempdir = d
            try:
                st3 = G.Settings("auto", 3.0, 32, 3, 3.0)
                args = G.engine_args(classes, tok, st3, lambda text: text == b"--token-marks")
                self.assertEqual(args[:3], ["--token-classes", str(classes), "--token-marks"])
                self.assertEqual(Path(args[3]).read_bytes(), G.token_marks(tok))
                self.assertIs(G._marks_memo[0], tok)                                 # keep_ids reads this table
                self.assertEqual(G.engine_args(classes, tok, st3, lambda text: False), ["--token-classes", str(classes)])
                self.assertEqual(G.engine_args(classes, tok, G.Settings("auto", 3.0, 32, 3), lambda text: True),
                                 ["--token-classes", str(classes)])                 # off: no second table
                self.assertEqual(G.engine_args(None, tok, st3, lambda text: True), [])
                self.assertEqual(G.engine_args(classes, FakeTokenizer([b"git", b"foo"]), st3, lambda text: True),
                                 ["--token-classes", str(classes)])                 # no CJK end in this vocabulary: nothing to do
            finally:
                tempfile.tempdir, G._marks_memo = saved, saved_memo

    @unittest.skipUnless(os.environ.get("STRATA_TEST_TOKENIZER_DIRS"), "STRATA_TEST_TOKENIZER_DIRS names no tokenizer folder")
    def test_real_vocabularies(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import strata_tokenizer as ST
        for folder in os.environ["STRATA_TEST_TOKENIZER_DIRS"].split(os.pathsep):
            with self.subTest(folder=folder):
                vocab = json.loads(Path(folder, "vocab.json").read_text(encoding="utf-8"))
                tokens = [None] * len(vocab)
                for text, i in vocab.items():
                    tokens[i] = text
                cfg = json.loads(Path(folder, "tokenizer.json").read_text(encoding="utf-8"))
                tok = ST.Tokenizer(tokens, Path(folder, "merges.txt").read_text(encoding="utf-8").split("\n"),
                                   json.loads(Path(folder, "token_type.json").read_text()), cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)
                table = G.token_marks(tok)
                counts = G.marks_counts(table)
                self.assertGreater(counts["word"], 10000)
                self.assertGreater(counts["after"], 10000)
                self.assertGreater(counts["neutral"], 100)
                for text in [" various", "confirming", " rather"]:
                    self.assertEqual(table[tok.encode(text)[0]], G.MARK_WORD, text)
                for text in ["です", "洗剤"]:
                    self.assertEqual(table[tok.encode(text)[-1]], G.MARK_AFTER, text)
                keep = G.keep_ids([user("git " + HIRAGANA_NO + " rebase と merge " + HIRAGANA_NO + "違い")], (tok, len(tokens), table))
                self.assertGreaterEqual(len(keep), 5)
                self.assertTrue(all(table[i] == G.MARK_WORD for i in keep))
                self.assertIn(tok.encode(" merge")[0], keep)


if __name__ == "__main__":
    unittest.main()
