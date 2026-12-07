"""The script guard (QuantLab 12/06): keep a reply in the writing system its request is written in.

A model that mixes simplified Chinese characters into a Japanese answer is steered, softly, by a bias on the tokens
the request's writing system cannot write.  Nothing here knows a language or holds a word list: a character belongs to
the national character sets that can write it, and that is all.

  classes   bit 0 "ja" (cp932), bit 1 "hans" (gb2312), bit 2 "hant" (big5), bit 3 "ko" (euc_kr).  A CJK ideograph is in
            a class when that class's classic codec can write it; kana is ja only, hangul ko only, bopomofo hant only.
            Latin, digits, punctuation, emoji - and an ideograph in none of the four sets - say nothing.
  tokens    one byte per token id (token_classes): the classes that can write every character of the token that says
            anything, 0xFF when none does.  A token that is not UTF-8 by itself holds a piece of a character: its whole
            characters count as above, the continuation bytes it begins with (the end of the character before it) say
            nothing, and the unfinished character it ends with counts as the classes of what it can still become
            (piece_class, 12/07).  The engine reads the table once (--token-classes FILE) and says guard=1 in its INFO line.
  pieces    (12/07) a character the guard lowers can be written in pieces: 你 (E4 BD A0) as [E4 BD] + [A0], and the
            piece [A0] says nothing by itself.  A second table (token_pieces: every token's UTF-8 shape and the class of
            every code point of U+0000..U+FFFF; --token-pieces FILE, INFO gpieces=1) lets the engine lower, in a row that
            follows an unfinished character, the tokens that would finish it as a character the guard lowers.
  requests  the user's and the system's text decide (request_guard): the class that can write the most of their
            characters is the one the reply is kept in ("need"), when exactly one class can; characters of that text
            the class cannot write name the classes that are left alone ("spare": a text handed over to be translated).
            The assistant's earlier replies are not counted, so a mix-in that got through is no reason to let the next.
            The engine gets one short key, guard=NEED:SPARE:BIAS:WINDOW:RELEASE (engine_key).
  engine    subtracts BIAS from the logit of every token outside need and spare - a bias, not a ban - and lets go by
            itself while the last WINDOW reply tokens hold RELEASE or more of them (engine/include/strata/core/logit_bias.hpp).

Config: "script_guard": "auto" (the default) | "off", "script_guard_bias": 3.0, "script_guard_window": 32,
"script_guard_release": 3.  A request: "strata_script_guard": false (not for this request) or a number (its bias).
STRATA_SCRIPT_GUARD=0 turns it off for the server and the engine.  A greedy request without penalties is never
guarded: the engine applies the key only where its sampler runs anyway.

THE WORD GUARD (12/07, off by default): the Latin words a reply in a CJK script mixes in ("洗剤 various",
"confirmingしてから").  The script guard cannot see them (a Latin token says nothing), and lowering every Latin word
would reach the reasoning, code and commands.  So a second table marks, per token (token_marks): a lower-case Latin
word (MARK_WORD), a token that ends CJK text (MARK_AFTER), a token of ASCII punctuation alone (MARK_NEUTRAL).  The engine
(--token-marks FILE, INFO wguard=1, the key wguard=BIAS beside guard=) lowers the words in the rows right after CJK text
alone - a word after a Latin word, a line end, a backtick or a digit reads what it read.  The words the person wrote in
the request are kept (keep_ids, the key wkeep=ID,...): "git の rebase と merge" may be answered with "rebase".
Config: "script_guard_words": a bias (3.0 is the script guard's), true (3.0) or 0 / false (off, the default);
STRATA_SCRIPT_GUARD_WORDS=<bias> sets it from the environment (a number there; 0 is off).  The engine reads the table
at its start (--token-marks), so only a config or an environment that asks for it before the start turns it on; then
a request may say "strata_script_guard_words": false (not for this request) or a number (its bias).  With the word
guard off at the start, a request's value is checked (a bad one is a 400) and does nothing.  Only a request the script
guard guards can have it.
"""
import hashlib
import os
import re
import struct
import tempfile
import threading
from collections import Counter, OrderedDict, namedtuple
from pathlib import Path

GUARD_KEY = "_strata_script_guard"   # a request's guard, set by the server as a tuple: never a client's (JSON has no tuples)

CLASSES = ("ja", "hans", "hant", "ko")           # bit k of a class byte
CODECS = ("cp932", "gb2312", "big5", "euc_kr")   # an ideograph is in class k when CODECS[k] can write it
ALL = 0x0F
NONE = 0xFF                                      # says nothing

DEFAULT_BIAS = 3.0
DEFAULT_WINDOW = 32
DEFAULT_RELEASE = 3
# The least bias a config or a request may ask for (12/07, the review's C3).  The engine reads the key's bias as a float and
# refuses 0: a number such as 1e-50 passed "above 0" here, reached the engine as a 0 and failed the request there (ERR guard)
# instead of being a 400 here.
MIN_BIAS = 1e-6
MAX_BIAS = 100.0

Settings = namedtuple("Settings", "mode bias window release words", defaults=(0.0,))   # words: the word guard's bias, 0 = off

# the word guard's marks (12/07): bits of a mark byte (engine/include/strata/core/logit_bias.hpp, kMark...)
MARK_WORD = 1
MARK_AFTER = 2
MARK_NEUTRAL = 4
# (12/07, v3) with a hyphen or an underscore before it too: "-release", "_one", "-simple" are single tokens, and with v1 the
# guarded rows wrote them in place of the plain word ("緊張を-releaseさせる", "コンロ_oneつの")
_WORD = re.compile(r" ?[-_]?[a-z]{2,}")
# ASCII punctuation and the blank - without the backtick (code) and the underscore (an identifier's joint)
_NEUTRAL_CHARS = " !\"#$%&'()*+,-./:;<=>?@[\\]^{|}~"

# Ideographs every class may write although its codec cannot: the yardstick's own exceptions (count_ja.py's ALLOW list,
# 12/05 - forms a Japanese text writes that cp932 lacks).
_ALLOW = frozenset("剝頰塡噓\U00020b9f")
# kana that other scripts' texts use too (the middle dot, the long-vowel mark, the double hyphen): they say nothing
_SHARED_KANA = frozenset("・ー゠")

_char_memo: dict = {}


def char_class(ch: str) -> int:
    """The classes that can write the character, as bits; NONE when it says nothing."""
    got = _char_memo.get(ch)
    if got is not None:
        return got
    o = ord(ch)
    if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F:
        r = NONE if ch in _SHARED_KANA else 1
    elif 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
        r = 8
    elif 0x3100 <= o <= 0x312F:
        r = 4
    elif 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x3FFFF:
        if ch in _ALLOW:
            r = ALL
        else:
            r = 0
            for k, codec in enumerate(CODECS):
                try:
                    ch.encode(codec)
                except UnicodeEncodeError:
                    continue
                r |= 1 << k
            if r == 0:
                r = NONE                         # in none of the four sets: it says nothing
    else:
        r = NONE
    _char_memo[ch] = r
    return r


def text_class(text: str) -> int:
    """A token's class byte: the classes that can write every character of `text` that says anything (0 when its
    characters have no class in common), NONE when no character says anything."""
    acc = NONE
    for ch in text:
        acc &= char_class(ch)                    # (NONE is 0xFF: a character that says nothing changes nothing)
    return acc


# ---- the UTF-8 pieces (12/07) ----

def _seq_len(b: int) -> int:
    """The length of the UTF-8 sequence that byte `b` begins; 0 when it begins none (a continuation byte, C0, C1, F5..FF)."""
    return 2 if 0xC2 <= b <= 0xDF else 3 if 0xE0 <= b <= 0xEF else 4 if 0xF0 <= b <= 0xF4 else 0


def _is_cont(b: int) -> bool:
    return 0x80 <= b <= 0xBF


def piece_split(b: bytes) -> tuple:
    """A token's bytes as (lead, mid, tail): the continuation bytes it begins with, the bytes between, and the unfinished
    character it ends with - a byte that begins a sequence and fewer continuation bytes than the sequence needs (b"" when
    it ends in none)."""
    k = 0
    while k < len(b) and _is_cont(b[k]):
        k += 1
    t = 0
    while t < 3 and len(b) - t - 1 >= k and _is_cont(b[len(b) - t - 1]):
        t += 1
    j = len(b) - t - 1
    tail = b""
    if j >= k and t + 1 < _seq_len(b[j]):
        tail = b[j:]
    return b[:k], b[k:len(b) - len(tail)], tail


def piece_shape(b: bytes) -> tuple:
    """(lead, tail) as the engine reads them (engine/include/strata/core/logit_bias.hpp, kPieceCount / kPieceRest): lead =
    how many continuation bytes the token begins with (4 for four or more) | 8 when other bytes follow them | the first
    three of them in bits 8..31; tail = the unfinished character's length | its bytes in bits 8..31.  (0, 0): neither."""
    lead_b, _, tail_b = piece_split(b)
    lead = 0
    if lead_b:
        lead = min(len(lead_b), 4) | (8 if len(lead_b) < len(b) else 0)
        for k, x in enumerate(lead_b[:3]):
            lead |= x << (8 * (k + 1))
    tail = 0
    if tail_b:
        tail = len(tail_b)
        for k, x in enumerate(tail_b):
            tail |= x << (8 * (k + 1))
    return lead, tail


_end_memo: dict = {}


def end_class(tail: bytes) -> int:
    """The classes of the characters an unfinished character can still become, OR-ed: a class can write the token that
    ends in it only when one of them is that class's.  NONE when one of them says nothing (the token may lead to a
    character every guard keeps), and when no character can finish it (an overlong start, a surrogate: never lowered)."""
    got = _end_memo.get(tail)
    if got is not None:
        return got
    n = _seq_len(tail[0]) if tail else 0
    if not n or len(tail) >= n:
        return NONE
    need = n - len(tail)
    raw = tail[0] & (0x7F >> n)
    for x in tail[1:]:
        raw = raw << 6 | (x & 0x3F)
    lo = raw << (6 * need)
    hi = lo + (1 << (6 * need)) - 1
    lo, hi = max(lo, (0, 0, 0x80, 0x800, 0x10000)[n]), min(hi, (0, 0, 0x7FF, 0xFFFF, 0x10FFFF)[n])
    acc, finished = 0, False
    for cp in range(lo, hi + 1):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        finished = True
        acc |= char_class(chr(cp))
        if acc == NONE:
            break
    r = acc if finished else NONE
    _end_memo[tail] = r
    return r


def piece_class(b: bytes) -> int:
    """The class byte of a token that is not UTF-8 alone: the classes that can write every whole character of it and that
    the unfinished character it ends with can still become (end_class).  The continuation bytes it begins with finish the
    character before it and say nothing here.  NONE when the bytes between are not UTF-8."""
    _, mid, tail = piece_split(b)
    try:
        text = mid.decode("utf-8")
    except UnicodeDecodeError:
        return NONE
    c = text_class(text)
    return c & end_class(tail) if tail else c


def token_classes(tok, n: int | None = None) -> bytes:
    """The table the engine reads: one byte per token id.  `tok` is the server's tokenizer (token_bytes(i); `tokens`
    for the count).  A token whose bytes are not UTF-8 alone has piece_class's byte (12/07); one the tokenizer cannot
    give is NONE."""
    if n is None:
        n = len(tok.tokens)
    out = bytearray([NONE]) * n
    for i in range(n):
        try:
            b = tok.token_bytes(i)
        except Exception:                        # noqa: BLE001 - an id without bytes
            continue
        try:
            text = b.decode("utf-8")
        except UnicodeDecodeError:               # a piece of a character
            out[i] = piece_class(bytes(b))
            continue
        except Exception:                        # noqa: BLE001 - not bytes
            continue
        if not text.isascii():
            out[i] = text_class(text)
    return bytes(out)


def token_pieces(tok, n: int | None = None) -> bytes:
    """The engine's --token-pieces table: b"SGP1", the vocabulary's size and the number of entries, then per token that
    begins with continuation bytes or ends in an unfinished character (id, lead, tail) as piece_shape gives them, then the
    class byte of every code point of U+0000..U+FFFF (char_class; a surrogate says nothing).  uint32, little-endian."""
    if n is None:
        n = len(tok.tokens)
    entries = []
    for i in range(n):
        try:
            b = bytes(tok.token_bytes(i))
        except Exception:                        # noqa: BLE001 - an id without bytes
            continue
        if b.isascii():
            continue
        lead, tail = piece_shape(b)
        if lead or tail:
            entries.append(struct.pack("<III", i, lead, tail))
    cls = bytes(char_class(chr(cp)) for cp in range(0x10000))
    return b"SGP1" + struct.pack("<II", n, len(entries)) + b"".join(entries) + cls


def table_counts(table: bytes) -> dict:
    """What a table holds, for the start-up line and the tests: {"tokens", "classed", "not_<class>": tokens that class
    cannot write}."""
    hist = Counter(table)
    classed = sum(n for b, n in hist.items() if b != NONE)
    out = {"tokens": len(table), "classed": classed}
    for k, name in enumerate(CLASSES):
        out["not_" + name] = sum(n for b, n in hist.items() if b != NONE and not b >> k & 1)
    return out


_table_memo = None   # (tokenizer, its token count, its table): the table of the server's tokenizer, built once


def _table_of(tok) -> bytes:
    """token_classes(tok), built once for a tokenizer (12/07, the review's C4): a server that starts its engine a second
    time - the split's fallback - asks again, and the table is a pass over the whole vocabulary."""
    global _table_memo
    memo = _table_memo
    n = len(tok.tokens)
    if memo is not None and memo[0] is tok and memo[1] == n:
        return memo[2]
    table = token_classes(tok, n)
    _table_memo = (tok, n, table)
    return table


def write_token_classes(tok, directory=None):
    """Write the table where the engine can read it and return its path, or None when no token of this vocabulary is
    outside any class (nothing to guard).  The name carries the table's hash, so a second start writes nothing."""
    table = _table_of(tok)
    if all(b in (NONE, ALL) for b in set(table)):
        return None
    folder = Path(directory) if directory is not None else Path(tempfile.gettempdir())
    path = folder / ("strata-token-classes-" + hashlib.sha256(table).hexdigest()[:16] + ".bin")
    try:
        if path.is_file() and path.read_bytes() == table:
            return path
    except OSError:
        pass
    tmp = folder / (path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(table)
    os.replace(tmp, path)
    return path


_pieces_memo = None   # (tokenizer, its token count, its pieces table): built once, as _table_memo


def write_token_pieces(tok, directory=None):
    """Write the pieces table (token_pieces) where the engine can read it and return its path, or None when no token of
    this vocabulary holds a piece of a character (nothing to do).  The name carries the table's hash."""
    global _pieces_memo
    memo = _pieces_memo
    n = len(tok.tokens)
    if memo is not None and memo[0] is tok and memo[1] == n:
        table = memo[2]
    else:
        table = token_pieces(tok, n)
        _pieces_memo = (tok, n, table)
    if struct.unpack_from("<I", table, 8)[0] == 0:
        return None
    folder = Path(directory) if directory is not None else Path(tempfile.gettempdir())
    path = folder / ("strata-token-pieces-" + hashlib.sha256(table).hexdigest()[:16] + ".bin")
    try:
        if path.is_file() and path.read_bytes() == table:
            return path
    except OSError:
        pass
    tmp = folder / (path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(table)
    os.replace(tmp, path)
    return path


# ---- the word guard's table (12/07) ----

def _cjk_side(ch: str) -> bool:
    """A character of a CJK script or of its punctuation: kana, an ideograph, hangul, bopomofo, 、。「」（）！ and the like."""
    o = ord(ch)
    return (0x3000 <= o <= 0x30FF or 0x3100 <= o <= 0x318F or 0x31F0 <= o <= 0x31FF or 0x3400 <= o <= 0x4DBF
            or 0x4E00 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0xF900 <= o <= 0xFAFF
            or 0xFF00 <= o <= 0xFFEF or 0x20000 <= o <= 0x3FFFF)


def text_mark(text: str) -> int:
    """A token's mark byte: MARK_WORD for a lower-case Latin word (a blank before it or not), MARK_AFTER when the token
    ends CJK text (its last character, ASCII punctuation and blanks after it aside, is of a CJK script or its
    punctuation), MARK_NEUTRAL when it is ASCII punctuation and blanks alone; 0 otherwise - and for every token with a
    line end or a backtick (a new line and code are no place after CJK text), or (12/07, v2) with a straight quote:
    a Japanese string in JSON or in code ends in one, and the key or the argument after it ("options", end=) is not
    prose (the measured answers: none of the 131 stray words the guard reached followed a quote)."""
    if not text:
        return 0
    if _WORD.fullmatch(text):
        return MARK_WORD
    if "\n" in text or "\r" in text or "`" in text or '"' in text or "'" in text:
        return 0
    core = text.rstrip(_NEUTRAL_CHARS)
    if not core:
        return MARK_NEUTRAL
    return MARK_AFTER if _cjk_side(core[-1]) else 0


def token_marks(tok, n: int | None = None) -> bytes:
    """The word guard's table: one mark byte per token id (token_classes' shape).  A token whose bytes are not UTF-8
    alone, or that the tokenizer cannot give, is 0."""
    if n is None:
        n = len(tok.tokens)
    out = bytearray(n)
    for i in range(n):
        try:
            text = tok.token_bytes(i).decode("utf-8")
        except Exception:                        # noqa: BLE001 - a piece of a character, or an id without bytes
            continue
        out[i] = text_mark(text)
    return bytes(out)


def marks_counts(table: bytes) -> dict:
    """What a marks table holds: {"tokens", "word", "after", "neutral"}."""
    hist = Counter(table)
    return {"tokens": len(table), "word": sum(n for b, n in hist.items() if b & MARK_WORD),
            "after": sum(n for b, n in hist.items() if b & MARK_AFTER), "neutral": sum(n for b, n in hist.items() if b & MARK_NEUTRAL)}


_marks_memo = None   # (tokenizer, its token count, its marks): built once, as _table_memo


def write_token_marks(tok, directory=None):
    """Write the word guard's table where the engine can read it and return its path, or None when this vocabulary has
    no Latin word token or no token that ends CJK text (nothing to do).  The name carries the table's hash."""
    global _marks_memo
    memo = _marks_memo
    n = len(tok.tokens)
    if memo is not None and memo[0] is tok and memo[1] == n:
        table = memo[2]
    else:
        table = token_marks(tok, n)
        _marks_memo = (tok, n, table)
    counts = marks_counts(table)
    if counts["word"] == 0 or counts["after"] == 0:
        return None
    folder = Path(directory) if directory is not None else Path(tempfile.gettempdir())
    path = folder / ("strata-token-marks-" + hashlib.sha256(table).hexdigest()[:16] + ".bin")
    try:
        if path.is_file() and path.read_bytes() == table:
            return path
    except OSError:
        pass
    tmp = folder / (path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(table)
    os.replace(tmp, path)
    return path


# the words a request keeps (12/07): Latin words of two letters or more in the person's own text
_KEEP_WORD = re.compile(r"[A-Za-z]{2,}")
KEEP_MAX = 4096          # the most ids a request's wkeep= names (the engine's kWordKeepMax)
_KEEP_WORDS_MAX = 2048   # the most different words of one request looked at (each is two short encodings, remembered)
_keep_lock = threading.Lock()
_keep_memo: "OrderedDict[tuple, tuple]" = OrderedDict()   # (id of the tokenizer, word) -> (the tokenizer, its kept ids)
_KEEP_MEMO_MAX = 20000


def _word_firsts(tok, n: int, table: bytes, word: str) -> tuple:
    """The first token of `word` and of " " + `word`, each when it is a word token (MARK_WORD) - the token the reply's
    first piece of that word would be ("rebase" begins with "re" in both forms; a short first piece keeps the words it
    begins in this request too)."""
    key = (id(tok), word)
    with _keep_lock:
        got = _keep_memo.get(key)
        if got is not None and got[0] is tok:     # (the tokenizer itself is kept with it: an id is reused after one is gone)
            _keep_memo.move_to_end(key)
            return got[1]
    out = []
    for form in (word, " " + word):
        try:
            try:
                ids = tok.encode(form, parse_special=False)
            except TypeError:                     # a tokenizer without the keyword
                ids = tok.encode(form)
        except Exception:                         # noqa: BLE001 - a word the tokenizer cannot give: nothing kept
            continue
        if ids and isinstance(ids[0], int) and 0 <= ids[0] < n and table[ids[0]] & MARK_WORD and ids[0] not in out:
            out.append(ids[0])
    got = tuple(out)
    with _keep_lock:
        _keep_memo[key] = (tok, got)
        while len(_keep_memo) > _KEEP_MEMO_MAX:
            _keep_memo.popitem(last=False)
    return got


def keep_ids(messages, memo=None) -> tuple:
    """The word tokens a request keeps (the engine's key wkeep=): for each Latin word the person wrote, lower-cased, the
    first token of its two forms "word" and " word" (_word_firsts).  The person's text is a user message with CJK text in
    it: a client's English note sent as a user message beside the prompt (a runtime snapshot, a skills list) has none, and
    the system's text, the assistant's replies and tool results are not read.  () when the word guard's table was not
    built (`memo`: _marks_memo's (tokenizer, size, table), for a test)."""
    memo = _marks_memo if memo is None else memo
    if memo is None:
        return ()
    tok, n, table = memo
    ids, got, seen = [], set(), set()
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        for text in _texts(message.get("content")):
            if text.isascii() or not any(_cjk_side(ch) for ch in text):
                continue
            for word in _KEEP_WORD.findall(text):
                word = word.lower()
                if word in seen:
                    continue
                seen.add(word)
                if len(seen) > _KEEP_WORDS_MAX:
                    return tuple(ids)
                for i in _word_firsts(tok, n, table, word):
                    if i not in got:
                        got.add(i)
                        ids.append(i)
                        if len(ids) >= KEEP_MAX:
                            return tuple(ids)
    return tuple(ids)


def engine_args(classes_path, tok, st: "Settings", engine_has) -> list:
    """The engine's arguments for the guard: ["--token-classes", FILE]; ["--token-pieces", FILE3] when the engine knows
    the option (`engine_has(b"--token-pieces")`, 12/07) and the vocabulary has pieces of characters; and, when the config
    asks for the word guard and the engine knows the option (`engine_has(b"--token-marks")`), ["--token-marks", FILE2].
    [] without the classes' table.  A pieces or marks table that cannot be written is said and left out: a start never
    fails because of the guard."""
    if classes_path is None:
        return []
    args = ["--token-classes", str(classes_path)]
    try:
        if engine_has(b"--token-pieces"):
            pieces = write_token_pieces(tok)
            if pieces is not None:
                args += ["--token-pieces", str(pieces)]
        else:
            print("[strata] script guard: this engine does not know --token-pieces (a character written in pieces is not "
                  "lowered); starting without it", flush=True)
    except Exception as e:                       # noqa: BLE001
        print(f"[strata] script guard: its pieces table could not be written ({type(e).__name__}: {e}); starting without it", flush=True)
    if st.words > 0:
        try:
            if engine_has(b"--token-marks"):
                marks = write_token_marks(tok)
                if marks is not None:
                    args += ["--token-marks", str(marks)]
            else:
                print("[strata] word guard: this engine does not know --token-marks; starting without it", flush=True)
        except Exception as e:                   # noqa: BLE001
            print(f"[strata] word guard: its token table could not be written ({type(e).__name__}: {e}); starting without it", flush=True)
    return args


def _words_value(v, what: str) -> float:
    """A word-guard bias from a config / an environment / a request value: 0 for off (0, false, None), DEFAULT_BIAS for
    true, the number itself otherwise.  ValueError for anything else."""
    if v is None or v is False:
        return 0.0
    if v is True:
        return DEFAULT_BIAS
    if isinstance(v, (int, float)) and (v == 0 or MIN_BIAS <= float(v) <= MAX_BIAS):
        return float(v)
    raise ValueError(f"{what} must be false, 0 or a number from {MIN_BIAS:g} to {MAX_BIAS:g}, not {v!r}")


def settings(cfg: dict | None, environ=None) -> Settings:
    """The run config's script guard.  ValueError for a value that is not one of the documented ones."""
    cfg = cfg or {}
    environ = os.environ if environ is None else environ
    mode = cfg.get("script_guard", "auto")
    if mode is True:
        mode = "auto"
    elif mode is False:
        mode = "off"
    if mode not in ("auto", "off"):
        raise ValueError(f'"script_guard" must be "auto" (the default) or "off", not {mode!r}')
    bias = cfg.get("script_guard_bias", DEFAULT_BIAS)
    if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not MIN_BIAS <= float(bias) <= MAX_BIAS:
        raise ValueError(f'"script_guard_bias" must be a number from {MIN_BIAS:g} to {MAX_BIAS:g}, not {bias!r}')
    window = cfg.get("script_guard_window", DEFAULT_WINDOW)
    if isinstance(window, bool) or not isinstance(window, int) or not 0 <= window <= 4096:
        raise ValueError(f'"script_guard_window" must be a whole number from 0 to 4096, not {window!r}')
    release = cfg.get("script_guard_release", DEFAULT_RELEASE)
    if isinstance(release, bool) or not isinstance(release, int) or not 0 <= release <= 4096:
        raise ValueError(f'"script_guard_release" must be a whole number from 0 to 4096 (0 = never let go), not {release!r}')
    if environ.get("STRATA_SCRIPT_GUARD") == "0":
        mode = "off"
    words = _words_value(cfg.get("script_guard_words"), '"script_guard_words"')   # the word guard (12/07): off by default
    env_words = environ.get("STRATA_SCRIPT_GUARD_WORDS")
    if env_words not in (None, ""):
        try:
            words = _words_value(float(env_words), "STRATA_SCRIPT_GUARD_WORDS")
        except ValueError:
            raise ValueError(f"STRATA_SCRIPT_GUARD_WORDS must be 0 or a number from {MIN_BIAS:g} to {MAX_BIAS:g}, not {env_words!r}") from None
    return Settings(mode, float(bias), window, release, words)


# ---- a request's decision ----

# the characters that can say anything (char_class's ranges): everything else is skipped at C speed
_EVIDENCE = re.compile("[ᄀ-ᇿ぀-㆏ㇰ-ㇿ㐀-䶿一-鿿가-힯豈-﫿"
                       "ｦ-ﾟ\U00020000-\U0003ffff]")

# A conversation sends its history again with every turn: a long text's evidence is counted once.  The memo is keyed by
# the text's SHA-1 and length, not by the text (12/07, the review's C1: 512 long documents, pasted again and again, stayed
# in memory as keys - tens of MB; a key is now 28 bytes).
_TEXT_MIN = 256
_TEXT_MAX = 512
_text_memo: OrderedDict = OrderedDict()
_text_lock = threading.Lock()


def _text_key(text: str):
    return hashlib.sha1(text.encode("utf-8", "surrogatepass"), usedforsecurity=False).digest(), len(text)


def _count(text: str) -> dict:
    out: dict = {}
    for ch, n in Counter(_EVIDENCE.findall(text)).items():
        c = char_class(ch)
        if c != NONE:
            out[c] = out.get(c, 0) + n
    return out


def text_evidence(text: str) -> dict:
    """{class bits: characters} of a text: how many of its characters each set of classes can write."""
    if not isinstance(text, str) or not text or text.isascii():
        return {}
    if len(text) < _TEXT_MIN:
        return _count(text)
    key = _text_key(text)
    with _text_lock:
        got = _text_memo.get(key)
        if got is not None:
            _text_memo.move_to_end(key)
            return got
    got = _count(text)
    with _text_lock:
        _text_memo[key] = got
        while len(_text_memo) > _TEXT_MAX:
            _text_memo.popitem(last=False)
    return got


def _texts(content):
    """The text of a message's content: a string, or the text parts of a list."""
    if isinstance(content, str):
        yield content
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                yield part
            elif isinstance(part, dict) and part.get("type") in (None, "text", "input_text") and isinstance(part.get("text"), str):
                yield part["text"]


def messages_evidence(messages) -> dict:
    """The evidence of the user's and the system's text.  The assistant's replies and tool results are not counted."""
    total: dict = {}
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") not in ("user", "system", "developer"):
            continue
        for text in _texts(message.get("content")):
            for c, n in text_evidence(text).items():
                total[c] = total.get(c, 0) + n
    return total


def decide(evidence: dict):
    """(need, spare) from a text's evidence, or None: nothing says anything, or no single class writes the most of it."""
    per = [sum(n for c, n in evidence.items() if c >> k & 1) for k in range(len(CLASSES))]
    top = max(per) if per else 0
    if top <= 0 or per.count(top) != 1:
        return None
    need = 1 << per.index(top)
    spare = 0
    for c, n in evidence.items():
        if n > 0 and not c & need:
            spare |= c
    return need, spare


def request_bias(req: dict | None, st: Settings):
    """The bias of this request, or None when it asked for none.  ValueError for a bad "strata_script_guard"."""
    v = (req or {}).get("strata_script_guard")
    if v is None or v is True:
        return st.bias
    if v is False:
        return None
    if not isinstance(v, bool) and isinstance(v, (int, float)) and MIN_BIAS <= float(v) <= MAX_BIAS:
        return float(v)
    raise ValueError(f"strata_script_guard: expected true, false or a number from {MIN_BIAS:g} to {MAX_BIAS:g}")


def request_guard(req: dict | None, st: Settings, messages):
    """A request's guard, (need, spare, bias, window, release), or None."""
    bias = request_bias(req, st)                 # (checked even when the guard is off: a bad value is a 400 either way)
    if st.mode != "auto" or bias is None:
        return None
    picked = decide(messages_evidence(messages))
    if picked is None:
        return None
    return (picked[0], picked[1], bias, st.window, st.release)


def apply(req: dict, st: Settings, info, messages) -> None:
    """Put the request's guard into `req` (GUARD_KEY) for an engine that says guard=1; a client's own value never
    stays.  ValueError for a bad "strata_script_guard"."""
    req.pop(GUARD_KEY, None)
    words = request_words(req, st)               # (checked whatever the engine is: a bad value is a 400 either way)
    if not (isinstance(info, dict) and info.get("guard") == 1):
        # (12/07, the review's C2) an engine that does not say guard=1 - Metal, an older one, no table: the messages are
        # not read at all.  The request's own value is still checked: a bad one is a 400 whatever the engine is.
        request_bias(req, st)
        return
    guard = request_guard(req, st, messages)
    if guard is not None:
        # the word guard (12/07): a sixth number, only beside a guard and only for an engine that says wguard=1, and a
        # seventh item, the word tokens the request keeps (keep_ids; none: no seventh)
        if words > 0 and info.get("wguard") == 1:
            keep = keep_ids(messages)
            guard = guard + (words,) + ((keep,) if keep else ())
        req[GUARD_KEY] = guard


def request_words(req: dict | None, st: Settings) -> float:
    """The word guard's bias of this request (0: none).  ValueError for a bad "strata_script_guard_words"."""
    v = (req or {}).get("strata_script_guard_words")
    if v is None:
        return st.words
    return _words_value(v, "strata_script_guard_words")


def engine_key(value) -> str:
    """The GEN line's key for a request's guard (GUARD_KEY's tuple), "" for anything else.  A sixth number is the word
    guard's bias (12/07): " wguard=BIAS" after the guard's key; a seventh item, the token ids the request keeps:
    " wkeep=ID,ID,..." after that (an engine before it skips the key, as it skips every key it does not know)."""
    if not isinstance(value, tuple) or len(value) not in (5, 6, 7):
        return ""
    need, spare, bias, window, release = value[:5]
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (need, spare, window, release)):
        return ""
    if isinstance(bias, bool) or not isinstance(bias, (int, float)):
        return ""
    if not (1 <= need <= 255 and 0 <= spare <= 255 and MIN_BIAS <= float(bias) <= MAX_BIAS and 0 <= window <= 4096 and 0 <= release <= 4096):
        return ""
    key = f" guard={need}:{spare}:{float(bias):.6g}:{window}:{release}"
    if len(value) >= 6:
        words = value[5]
        if isinstance(words, bool) or not isinstance(words, (int, float)) or not MIN_BIAS <= float(words) <= MAX_BIAS:
            return key
        key += f" wguard={float(words):.6g}"
        if len(value) == 7:
            keep = value[6]
            if (isinstance(keep, tuple) and 0 < len(keep) <= KEEP_MAX
                    and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in keep)):
                key += " wkeep=" + ",".join(str(i) for i in keep)
    return key
