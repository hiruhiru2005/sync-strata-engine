"""The script guard (QuantLab 12/06): keep a reply in the writing system its request is written in.

A model that mixes simplified Chinese characters into a Japanese answer is steered, softly, by a bias on the tokens
the request's writing system cannot write.  Nothing here knows a language or holds a word list: a character belongs to
the national character sets that can write it, and that is all.

  classes   bit 0 "ja" (cp932), bit 1 "hans" (gb2312), bit 2 "hant" (big5), bit 3 "ko" (euc_kr).  A CJK ideograph is in
            a class when that class's classic codec can write it; kana is ja only, hangul ko only, bopomofo hant only.
            Latin, digits, punctuation, emoji - and an ideograph in none of the four sets - say nothing.
  tokens    one byte per token id (token_classes): the classes that can write every character of the token that says
            anything, 0xFF when none does.  A token that is not UTF-8 by itself (a piece of a character) is 0xFF.  The
            engine reads the table once (--token-classes FILE) and says guard=1 in its INFO line.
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
"""
import hashlib
import os
import re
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

Settings = namedtuple("Settings", "mode bias window release")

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


def token_classes(tok, n: int | None = None) -> bytes:
    """The table the engine reads: one byte per token id.  `tok` is the server's tokenizer (token_bytes(i); `tokens`
    for the count).  A token whose bytes are not UTF-8 alone, or that the tokenizer cannot give, is NONE."""
    if n is None:
        n = len(tok.tokens)
    out = bytearray([NONE]) * n
    for i in range(n):
        try:
            text = tok.token_bytes(i).decode("utf-8")
        except Exception:                        # noqa: BLE001 - a piece of a character, or an id without bytes
            continue
        if not text.isascii():
            out[i] = text_class(text)
    return bytes(out)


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
    return Settings(mode, float(bias), window, release)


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
    if not (isinstance(info, dict) and info.get("guard") == 1):
        # (12/07, the review's C2) an engine that does not say guard=1 - Metal, an older one, no table: the messages are
        # not read at all.  The request's own value is still checked: a bad one is a 400 whatever the engine is.
        request_bias(req, st)
        return
    guard = request_guard(req, st, messages)
    if guard is not None:
        req[GUARD_KEY] = guard


def engine_key(value) -> str:
    """The GEN line's key for a request's guard (GUARD_KEY's tuple), "" for anything else."""
    if not isinstance(value, tuple) or len(value) != 5:
        return ""
    need, spare, bias, window, release = value
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (need, spare, window, release)):
        return ""
    if isinstance(bias, bool) or not isinstance(bias, (int, float)):
        return ""
    if not (1 <= need <= 255 and 0 <= spare <= 255 and MIN_BIAS <= float(bias) <= MAX_BIAS and 0 <= window <= 4096 and 0 <= release <= 4096):
        return ""
    return f" guard={need}:{spare}:{float(bias):.6g}:{window}:{release}"
