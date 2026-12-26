"""Tokenisation and BM25.

Zero dependencies is a constraint, not an accident. Every library added before a
number exists is a variable that can mask a result.

The Chinese path is where this diverges from an English-first design. English
splits on whitespace; Chinese does not, and every "split on non-word characters"
default silently reduces a Chinese query to one token. The fallback here is
character bigrams: no dictionary, no model, but it never returns zero tokens for
Han text, which is exactly the failure this project exists to avoid.

Two tokenisations, for two different jobs:

- ``tokenize`` -- bigrams, used for *matching*. They never miss an unknown word:
  ``覆巢演出`` becomes 覆巢/巢演/演出 and any of them can hit.
- ``word_tokens`` -- whole words, used for *explaining* what is missing.
  ``数据库`` sliced into 数据 + 据库 loses the signal, because 数据 appears
  elsewhere in the corpus.

They are deliberately not merged. Using bigrams to explain produces reports full
of 州测 / 址和 / 么数, which no caller can act on; using words to match loses
every proper noun a dictionary has not seen.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence

# Scripts that are written without spaces between words, and therefore need
# character bigrams rather than whitespace splitting. The list is longer than
# "Han" on purpose; each range below was silently dropping text before it was
# added (see tests/test_cjk.py).
#
#   \u3040-\u30ff    Hiragana + Katakana
#   \u3400-\u4dbf    CJK Unified Ideographs Extension A
#   \u4e00-\u9fff    CJK Unified Ideographs
#   \uf900-\ufaff    CJK Compatibility Ideographs
#   \uac00-\ud7af    Hangul Syllables
#   \uff66-\uff9f    Halfwidth Katakana (normalised to fullwidth by NFKC, listed
#                    so a lone one never falls into the Latin word class)
#   \U00020000-\U0002ffff  CJK Extensions B-F, supplementary plane
#   \U00030000-\U0003134f  CJK Extension G
_CJK_CLASS = (
    r"\u3040-\u30ff"
    r"\u3400-\u4dbf"
    r"\u4e00-\u9fff"
    r"\uf900-\ufaff"
    r"\uac00-\ud7af"
    r"\uff66-\uff9f"
    r"\U00020000-\U0002ffff"
    r"\U00030000-\U0003134f"
)
_CJK = re.compile(f"[{_CJK_CLASS}]")
_WORD = re.compile(r"[a-z0-9_]+")

# Function characters. Used only to decide whether a bigram carries signal; never
# used to split a run. 会 belongs to 社会/会议/会计, 用 to 用户, 问 to 问题 --
# cutting at these destroys the word instead of separating filler from it.
_CJK_STOP = frozenset("的了是在和与就都而及或吧呢吗啊呀哦嗯我你他她它这那一个们")

# Interrogatives. A question asks with them; an answer rarely answers with them.
# They occur in many questions and in the corpus by coincidence, so they match a
# lot of documents without separating any of them. Measured on the Chinese
# benchmark with everything else held constant: removing them from the query
# side moved hit@1 0.9250 -> 0.9500, hit@5 0.9750 -> 1.0000 and MRR
# 0.9404 -> 0.9600 (bench/zh/tuning_probe.py).
#
# This is narrower than dropping every single-character word, which measured
# worse (hit@1 0.9000, D-019): 和/先/做 carry signal on this corpus, 哪个 does not.
INTERROGATIVES = frozenset(
    {
        "什么",
        "怎么",
        "怎样",
        "哪个",
        "哪些",
        "哪里",
        "多少",
        "几次",
        "多久",
        "为什么",
        "是否",
        "有没有",
        "如何",
    }
)

_CJK_RUN = re.compile(f"[{_CJK_CLASS}]+|[^{_CJK_CLASS}]+")

# English query-side stopwords. The same argument as INTERROGATIVES, one language
# over: a question is built out of words an answer rarely repeats. Measured on
# LoCoMo (272 sessions, 1540 questions, session-level index): dropping them moved
# hit@1 0.6310 -> 0.6532 and MRR 0.7402 -> 0.7552, with hit@10 down 0.006 -- see
# docs/decisions.md D-041. They stay in the *index*: a memory that happens to
# contain "the" is not improved by hiding it, and dropping them from both sides
# would only shorten documents.
#
# Chinese has its own, much smaller list above. Applying this one to Chinese text
# is a no-op: jieba never emits these tokens for Han input.
EN_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "would",
        "could",
        "should",
        "can",
        "will",
        "shall",
        "may",
        "might",
        "must",
        # Interrogatives, which the Chinese side filters separately above.
        "what",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "which",
        "why",
        "how",
        # Pronouns.
        "i",
        "you",
        "he",
        "she",
        "it",
        "we",
        "they",
        "me",
        "him",
        "her",
        "us",
        "them",
        "my",
        "your",
        "his",
        "its",
        "our",
        "their",
        # Demonstratives and connectives that ask rather than answer.
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "then",
        "than",
        "so",
        "such",
        "not",
        "no",
        "nor",
        "too",
        "very",
        "about",
        "into",
        "over",
        "under",
        "again",
        "further",
        "once",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "only",
        "own",
        "same",
        "up",
        "down",
        "out",
        "off",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
    ]
)


def stem_term(term: str) -> str:
    """Fold English inflection so a question and a memory share one stem.

    Not a linguist's stemmer: a handful of suffix rules that make the shapes a
    question actually takes -- ``camped``/``camping``/``camps``, ``stories``/
    ``story``, ``class``/``classes`` -- collapse onto one token. Correction is
    not the goal; consistency is. Both sides run this, so a crude stem that is
    wrong in the same way on both sides still matches.

    Guards that matter: ASCII letters only (Han, kana and Hangul pass through
    untouched), and four letters or more, so 'is', 'was', 'his' and 'bus' are
    not rewritten. Measured on LoCoMo as part of the query-side change in D-041:
    hit@1 0.6310 -> 0.6525 alone, 0.6702 combined with stopword filtering
    (bench/locomo/tuning_probe.py).

    Idempotent by construction, which the query path relies on: a shipped query
    is already stemmed, and the index applies this to the stored tokens a second
    time. ``camp`` -> ``camp``, ``class`` -> ``class``, ``story`` -> ``story``.
    """
    if len(term) < 4 or not term.isascii() or not term.isalpha():
        return term
    if term.endswith("ies") and len(term) > 5:
        return term[:-3] + "y"
    if term.endswith(("sses", "shes", "ches")):
        return term[:-2]
    if term.endswith("ing") and len(term) > 6:
        stem = term[:-3]
        if len(stem) > 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if term.endswith("ed") and len(term) > 5:
        return term[:-2]
    if term.endswith("s") and not term.endswith("ss") and len(term) > 4:
        return term[:-1]
    return term


# Latin letters that decompose to a base plus combining marks, built once at
# import. `str.translate` walks this in C; the equivalent per-character loop was
# 2.3x slower on Chinese text.
#
# The ranges are the three blocks that actually carry precomposed Latin letters:
# Latin-1 Supplement (à-ÿ), Latin Extended-A and -B (Ā-ɏ), and Latin Extended
# Additional (Ạ-ỹ, which is where Vietnamese lives -- U+1EA5 ấ is well past
# U+0250 and was missed on the first attempt).
_LATIN_RANGES = ((0x00C0, 0x0250), (0x1E00, 0x1F00))


def _latin_fold_table() -> dict[int, str]:
    table: dict[int, str] = {}
    for lo, hi in _LATIN_RANGES:
        for cp in range(lo, hi):
            base = unicodedata.normalize("NFD", chr(cp))
            if len(base) > 1 and all(unicodedata.combining(c) for c in base[1:]):
                table[cp] = base[0]
    return table


_HIRAGANA = re.compile(r"[\u3041-\u3096]")
_NEEDS_LATIN_FOLD = re.compile(r"[\u00c0-\u024f\u1e00-\u1eff]")
_LATIN_FOLD = _latin_fold_table()


def _fold(text: str) -> str:
    """Normalise compatibility forms and drop diacritics from Latin letters.

    Three different problems, one pass, and the order matters:

    - NFKC folds halfwidth katakana (ｷｰﾜｰﾄﾞ) to fullwidth (キーワード). Without
      it those characters matched neither `_CJK` nor `_WORD` and vanished from
      the index entirely.
    - NFKC leaves a halfwidth voiced mark as `ト` + U+309B rather than the single
      `ド`, so `_merge_kana_marks` puts the two back together afterwards.
    - Accented Latin letters are folded to their unaccented base, so `vấn`
      becomes `van` instead of `v` + `n`. This is a lookup table rather than a
      per-character NFD loop: the loop form was 2.3x slower on Chinese text
      (0.21 -> 0.47 ms per tokenize), and this is on the query path.

    Folding only Latin is deliberate. Applying NFD to a voiced kana decomposes
    ド into ト + U+3099, which is a combining mark too, so a blanket
    "drop the marks" pass turned every ガ行 into its unvoiced pair silently.
    Hangul has the same shape of hazard: 키 decomposes to two Jamo letters.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _merge_kana_marks(text)
    # Most text -- anything written in Han, kana or Hangul -- has no precomposed
    # Latin letter at all, and translate() on a 200-character string is ~39 us.
    if not _NEEDS_LATIN_FOLD.search(text):
        return text
    return text.translate(_LATIN_FOLD)


# Halfwidth katakana followed by the (already NFKC-folded) voiced or semi-voiced
# mark. NFKC does not compose these, so ﾄﾞ arrives as ト ゛ instead of ド.
_KANA_VOICED = {
    "ウ": "ヴ",
    "カ": "ガ",
    "キ": "ギ",
    "ク": "グ",
    "ケ": "ゲ",
    "コ": "ゴ",
    "サ": "ザ",
    "シ": "ジ",
    "ス": "ズ",
    "セ": "ゼ",
    "ソ": "ゾ",
    "タ": "ダ",
    "チ": "ヂ",
    "ツ": "ヅ",
    "テ": "デ",
    "ト": "ド",
    "ハ": "バ",
    "ヒ": "ビ",
    "フ": "ブ",
    "ヘ": "ベ",
    "ホ": "ボ",
}
_KANA_SEMI = {
    "ハ": "パ",
    "ヒ": "ピ",
    "フ": "プ",
    "ヘ": "ペ",
    "ホ": "ポ",
}
_HIRAGANA_TO_KATAKANA = str.maketrans(
    "ぁあぃいぅうぇえぉおかがきぎくぐけげこごさざしじすずせぜそぞ"
    "ただちぢっつづてでとどなにぬねのはばぱひびぴふぶぷへべぺほぼぽまみむめも"
    "ゃやゅゆょよらりるれろゎわゐゑをんゔ",
    "ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾ"
    "タダチヂッツヅテデトドナニヌネノハバパヒビピフブプヘベペホボポマミムメモ"
    "ャヤュユョヨラリルレロヮワヰヱヲンヴ",
)


def _merge_kana_marks(text: str) -> str:
    """Recompose voice marks NFKC left detached, then fold hiragana to katakana.

    Katakana and hiragana are the same sounds written two ways, and a memory
    written in one should be found by a query in the other. Folding them means
    キーワード and きーわーど share bigrams instead of being disjoint vocabularies.

    Fast path first: Chinese and Korean contain neither a stray voice mark nor
    hiragana, and the character loop below was the single largest cost in
    tokenisation (111 of 422 microseconds) when it ran unconditionally.
    """
    if "゛" not in text and "゜" not in text:
        if not _HIRAGANA.search(text):
            return text
        return text.translate(_HIRAGANA_TO_KATAKANA)

    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if i + 1 < len(text) and text[i + 1] in ("゛", "゜"):
            table = _KANA_VOICED if text[i + 1] == "゛" else _KANA_SEMI
            if ch in table:
                out.append(table[ch])
                i += 2
                continue
            i += 1  # drop the orphaned mark
            continue
        out.append(ch)
        i += 1
    return "".join(out).translate(_HIRAGANA_TO_KATAKANA)


def tokenize(text: str) -> list[str]:
    """Index terms: Latin words plus CJK character bigrams."""
    text = _fold(text).lower()
    tokens: list[str] = []

    for chunk in re.split(r"(\s+)", text):
        if not chunk or chunk.isspace():
            continue
        if not _CJK.search(chunk):
            tokens.extend(_WORD.findall(chunk))
            continue
        for part in _CJK_RUN.findall(chunk):
            if not part:
                continue
            if _CJK.search(part):
                tokens.extend(_cjk_bigrams(part))
            else:
                tokens.extend(_WORD.findall(part))
    return tokens


def _cjk_bigrams(run: str) -> list[str]:
    """Bigram a Han run, dropping grams made entirely of filler.

    The fallback is narrow on purpose: it exists so a run containing real content
    is never reduced to nothing, not so that 的了 becomes a search term.
    """
    if len(run) == 1:
        return [] if run in _CJK_STOP else [run]

    grams = [run[i : i + 2] for i in range(len(run) - 1)]
    kept = [g for g in grams if not all(ch in _CJK_STOP for ch in g)]
    if kept:
        return kept
    if any(ch not in _CJK_STOP for ch in run):
        return grams
    return []


def load_jieba():
    """Import jieba once, with its startup banner silenced.

    The banner goes to stderr and is a full sentence of noise for a CLI user who
    asked one question. Cached so the import is attempted once per process and
    the log level is set once.
    """
    try:
        import jieba
    except ImportError:
        return None
    import logging

    jieba.setLogLevel(logging.ERROR)
    return jieba


def word_tokens(text: str) -> list[str]:
    """Whole words, for reporting rather than matching.

    Uses jieba when it happens to be installed -- a ~20 MB dictionary, no
    inference, no accelerator. Falls back to bigrams, which is noisier in a
    report but never wrong about presence.
    """
    jieba = load_jieba()
    if jieba is None:
        return tokenize(text)

    out = [w.strip().lower() for w in jieba.lcut(text)]
    return [w for w in out if w and not w.isspace()]


def jieba_tokens(text: str) -> list[str]:
    """Dictionary segmentation. Falls back to bigrams without jieba."""
    jieba = load_jieba()
    if jieba is None:
        return tokenize(text)
    return [w.strip().lower() for w in jieba.lcut(text) if w.strip()]


def query_tokens(text: str) -> list[str]:
    """The query-side tokeniser: dictionary words, noise dropped, stems folded.

    The read side is where noise costs ranking; the write side is where dropping
    a clue costs recall. Question words are pure query-side noise: 哪个 matches
    S29's "什么时候用哪个" and every other question, and separates none of them.
    English stopwords are the same shape of noise and are measured in D-041.

    Terms are stemmed here as well as in the index. Doing it on the query side
    only would leave ``camped`` unmatched against ``camp``; the index applies
    ``stem_term`` to its stored tokens at load time, so the two sides agree
    without rewriting anything already in the database.
    """
    return [
        stem_term(t)
        for t in jieba_tokens(text)
        if t not in INTERROGATIVES and t not in EN_STOPWORDS
    ]


# jieba degrades super-linearly on one long unpunctuated run. Measured: 10k
# identical characters 585 ms, 20k 2.4 s, 100k 85 s, while 50k characters of
# natural text takes 600 ms.
#
# The first attempt at this capped the length and fell back to bigrams past the
# cap. That was worse than the slowness: the index then held no words for long
# memories while queries still used words, so a 12k-character memory containing
# 数据库 a thousand times could not be found by searching 数据库 -- and
# corpus_missing was empty, because the raw text does contain it. A stored
# memory that cannot be recalled and reports no reason is the exact failure this
# project exists to prevent.
#
# Chunking keeps the words and fixes the cost: 100k characters in 2k chunks
# indexes in ~0.4 s (repetitive) to ~1.1 s (natural), against 85 s unchunked.
JIEBA_CHUNK_CHARS = 2_000


def both_tokens(text: str) -> list[str]:
    """Union of bigrams and dictionary words -- the index-side tokeniser.

    Measured, not assumed (bench/zh/indexing_probe.py): indexing with both and
    querying with words moved hit@1 from 0.825 to 0.925 and MRR from 0.891 to
    0.940, while every symmetric pairing stayed at or below 0.875. The wide side
    is the writing side; the precise side is the asking side.

    Duplicate terms inflate tf slightly where a bigram and a word coincide. That
    is a bias in favour of terms both tokenisers agree on, which is not the same
    as a bug, and the measured result already includes it.
    """
    out = tokenize(text)
    if len(text) <= JIEBA_CHUNK_CHARS:
        out.extend(jieba_tokens(text))
        return out
    # Segment in chunks: words survive, so a query for a 3+ character term still
    # matches, and the super-linear cost stays on short runs where it belongs.
    for i in range(0, len(text), JIEBA_CHUNK_CHARS):
        out.extend(jieba_tokens(text[i : i + JIEBA_CHUNK_CHARS]))
    return out


def _within_one_edit(a: str, b: str) -> bool:
    """True when a and b differ by at most one edit.

    One substitution, one insertion/deletion, or one adjacent transposition --
    the shapes a typed word actually takes. ``typsecript`` is a transposition of
    ``typescript``; ``typscript`` has one missing letter; ``mongod`` is one
    letter short of ``mongodb``.
    """
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        return (
            len(diffs) == 2
            and diffs[1] == diffs[0] + 1
            and a[diffs[0]] == b[diffs[1]]
            and a[diffs[1]] == b[diffs[0]]
        )
    short, long = (a, b) if la < lb else (b, a)
    i = 0
    while i < len(short) and short[i] == long[i]:
        i += 1
    return short[i:] == long[i + 1 :]


def _phrasable(term: str) -> bool:
    """Whether a term can take part in an ASCII phrase.

    The phrase bonus exists for English, where a two-word name ("pottery
    class", "mental health") is one idea and BM25 throws the adjacency away.
    Chinese does not need it: character bigrams already index every adjacent
    pair, so 中文查询 is partly in the index as 中文/文查/查询. Restricting the
    path to ASCII alphabetic tokens keeps the pair index small and keeps the
    Chinese benchmark untouched -- measured, not assumed (D-041).
    """
    return len(term) >= 2 and term.isascii() and term.isalpha()


def window_proximity(
    terms: Sequence[str],
    tokens: Sequence[str],
    window: int = 40,
) -> float:
    """Fraction of distinct query terms that share one window-token span.

    The difference from coverage is *where*, not *whether*. A long conversation
    that mentions Caroline in every turn and a conversation actually about
    Caroline's conference have identical coverage and different answers; only
    the second keeps the question's nouns in one passage. Measured on LoCoMo:
    full-document coverage is flat or worse (D-041), this is worth +0.023 hit@1
    (D-042).

    Callers pass only ASCII words. A fixed window does not transfer between
    scripts -- a Chinese session indexes roughly two tokens per character, so 40
    tokens is a third of the document and the signal degrades into full-document
    coverage -- and it does not need to: Chinese already indexes every adjacent
    character pair as a bigram, so adjacency is in the index rather than in a
    bonus. Same scope rule as the phrase index (D-041), and measured on the
    Chinese benchmark (D-042).

    Sliding window over occurrence positions, O(occurrences). The naive version
    -- every left edge against every occurrence of every term -- took minutes
    over 1540 questions and bought nothing extra.

    Returns 0.0 when no term occurs at all, so a document that matched only
    through the fuzzy path is neither rewarded nor penalised.
    """
    want = list(dict.fromkeys(terms))
    if not want or window < 1:
        return 0.0
    wanted = set(want)
    counts: dict[str, int] = {}
    best = 0
    left = 0
    # Positions only, not (index, term) tuples: the term is recoverable from
    # the token, and a list of ints is four times smaller at this corpus size.
    positions = [i for i, t in enumerate(tokens) if t in wanted]
    for pos in positions:
        term = tokens[pos]
        counts[term] = counts.get(term, 0) + 1
        while pos - positions[left] >= window:
            old = tokens[positions[left]]
            counts[old] -= 1
            if not counts[old]:
                del counts[old]
            left += 1
        if len(counts) > best:
            best = len(counts)
    return best / len(want)


# Upper bound on the token positions cached across documents for the proximity
# shortcut below (D-076). A cached document holds one int per token plus its
# term -> positions buckets; at 500,000 tokens that is tens of megabytes, not a
# second copy of the store. LoCoMo's 272 sessions total 327,428 tokens, so the
# whole benchmark fits. When the next document would exceed the budget the cache
# is emptied and rebuilt lazily by whichever documents are scanned again.
POSITION_CACHE_MAX_TOKENS = 500_000


def _window_proximity_from_positions(
    positions: dict[str, list[int]],
    terms: Sequence[str],
    window: int = 40,
) -> float:
    """``window_proximity`` over a document's term -> sorted positions table.

    Same answer bit for bit, without walking the document's non-query tokens.
    ``positions`` is the table ``BM25`` caches lazily in ``_positions_of``: only
    documents the proximity path has already scanned once are indexed, and only
    positions of query terms are visited (D-076).
    """
    want = list(dict.fromkeys(terms))
    n = len(want)
    if not n or window < 1:
        return 0.0
    occ: list[tuple[int, int]] = []
    for tid, term in enumerate(want):
        for pos in positions.get(term, ()):
            occ.append((pos, tid))
    occ.sort()
    counts = [0] * n
    distinct = 0
    best = 0
    left = 0
    for pos, tid in occ:
        if counts[tid] == 0:
            distinct += 1
        counts[tid] += 1
        while pos - occ[left][0] >= window:
            old = occ[left][1]
            counts[old] -= 1
            if counts[old] == 0:
                distinct -= 1
            left += 1
        if distinct > best:
            best = distinct
            if best == n:
                # n / n is exactly 1.0; no later window can beat every term.
                return 1.0
    return best / n


class BM25:
    """Okapi BM25 over a fixed corpus.

    Deliberately the classic formulation: the point of a baseline is that nobody
    has to trust it.

    ``index_fn`` and ``query_fn`` are separate because they are genuinely
    different jobs. Written memories want every clue kept; a question wants its
    noise dropped. Sharing one tokeniser forces a choice that loses on one side.

    ``fuzzy`` adds one optional matching path: an English word the corpus has
    never contained is also matched against a corpus word one edit away (typo,
    transposition, a missing or extra letter). It is off by default because it
    trades exactness for recall and every published benchmark number was measured
    without it.

    ``normalize`` folds a term on both sides before it is counted or looked up.
    The store passes ``stem_term`` here so an inflection in a question matches
    the same inflection in a memory. Applied at index time rather than baked into
    the persisted token column, so changing the rule never leaves a stored index
    speaking a vocabulary the query side no longer uses.

    ``phrase_bonus`` rewards adjacency: a document containing two adjacent query
    terms in the same order earns ``phrase_bonus * (idf(a) + idf(b))``. Off by
    default, because it costs an extra pair index and only earns its keep where
    names are multi-word. Measured on LoCoMo (D-041): hit@1 0.6702 -> 0.6826 and
    MRR 0.7712 -> 0.7784 at 0.3, with hit@10 one question lower.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        index_fn: Callable[[str], list[str]] | None = None,
        query_fn: Callable[[str], list[str]] | None = None,
        fuzzy: bool = False,
        normalize: Callable[[str], str] | None = None,
        phrase_bonus: float = 0.0,
        proximity_bonus: float = 0.0,
        proximity_window: int = 40,
        proximity_min_terms: int = 5,
        proximity_min_doc_tokens: int = 0,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.index_fn = index_fn or tokenize
        self.query_fn = query_fn or tokenize
        self.fuzzy = fuzzy
        self.normalize = normalize or (lambda term: term)
        self.phrase_bonus = phrase_bonus
        self.proximity_bonus = proximity_bonus
        self.proximity_window = proximity_window
        self.proximity_min_terms = proximity_min_terms
        # 0 means "three windows", which is the shipped rule. It is a parameter
        # rather than a literal so the guard can be switched off in a measurement
        # -- the cost of the floor is a number, and a number needs a knob.
        self.proximity_min_doc_tokens = proximity_min_doc_tokens
        self._ids: list[str] = []
        self._docs: list[Counter[str]] = []
        self._lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0
        self._n: int = 0
        self._order: dict[str, int] = {}
        # term -> [(doc index, term frequency)]. The point of an inverted index
        # here is not elegance: without it, every query walks all documents and
        # the cost grows linearly with the corpus. Measured before adding it:
        # 20k documents took 144 ms per query and rising.
        self._postings: dict[str, list[tuple[int, int]]] = {}
        # Adjacent ASCII word pairs -> documents containing that bigram, in
        # order. One entry per document per pair: a session repeating a phrase
        # ten times is not ten times more about it, and counting repeats would
        # make the bonus a length signal in disguise.
        self._pair_postings: dict[str, list[int]] = {}
        # Precomputed because idf depends only on df and n, and both are fixed
        # once indexing finishes. Recomputing it per (query, document, term) was
        # three logarithms per pair.
        self._idf: dict[str, float] = {}
        # Token sequences, kept only when the proximity path is on. Positions are
        # what the phrase index cannot give: proximity asks about the distance
        # between terms that are not adjacent. A list of the existing normalised
        # strings, not a copy -- the sequence would otherwise be built and thrown
        # away, and a dict of term -> positions costs more memory than it saves
        # at this corpus size.
        #
        # Empty when the bonus is off at index time; `search` checks the length
        # against `_n` before using it, so turning the bonus on afterwards
        # degrades to plain BM25 instead of raising.
        self._seqs: list[list[str]] = []
        # Term -> sorted token positions for documents the proximity scan has
        # already paid for once (D-076). A second scan builds the table and
        # later scans read it; documents scanned only once never allocate one.
        # Keyed by document index, so index_tokens/set_document clear it and
        # add_document needs no edit: existing table positions do not move.
        self._pos: dict[int, dict[str, list[int]]] = {}
        self._pos_tokens = 0
        # 0 -> never scanned, 1 -> scanned once (build a table on the next scan).
        # Parallel to the documents; reset with the index, appended on add.
        self._pos_scanned = bytearray()
        # Initialised here as well as in ``index_tokens``: ``add_document`` can
        # be the first thing an empty index does, and ``search`` reads it only
        # through ``_expand``. ``None`` means not built; see ``_fuzzy_candidates``.
        self._fuzzy_vocab: dict[str, int] | None = None
        # Set when a document was appended but the corpus-wide tables (``_idf``,
        # ``_avgdl``, the fuzzy vocabulary) have not caught up yet. Every one of
        # those depends on the total document count, so an append invalidates
        # all of them at once and nothing can be patched locally -- but the work
        # can be deferred to the next query instead of paid per write. Inside a
        # batch that is the difference between a logarithm per vocabulary entry
        # per row and one pass at the end: measured on a 2,930-row corpus, 50
        # writes inside a batch cost 38.9 ms either way, so what the flag buys is
        # the query after them -- 393.0 ms falling to 16.7 ms, of which 11.3 ms
        # is the one full stats pass (25,715 terms, 9.9 ms of it the idf map).
        self._stats_stale: bool = False

    def __len__(self) -> int:
        return self._n

    def index(self, items: list[tuple[str, str]]) -> None:
        """Index raw text, tokenising with ``index_fn``."""
        self.index_tokens([(i, self.index_fn(t)) for i, t in items])

    def index_tokens(self, items: list[tuple[str, list[str]]]) -> None:
        """Index pre-tokenised documents.

        Lets a store persist its tokens and skip re-segmenting the corpus on
        every rebuild, which is the difference between a 3 ms rebuild and a
        30 ms one at a hundred turns.
        """
        self._ids = [i for i, _ in items]
        # Insertion order, used to break score ties. Ties are not a corner case
        # here: an entity-swapped hard negative scores within a hair of its
        # original, and breaking the tie by identifier made the winner depend on
        # whether the id happened to be a UUID. Same query, different answer,
        # run to run.
        self._order = {i: pos for pos, (i, _) in enumerate(items)}
        self._docs = []
        self._lens = []
        self._df = Counter()
        self._postings = {}
        self._pair_postings = {}
        self._seqs = []
        self._pos = {}
        self._pos_tokens = 0

        for idx, (_, toks) in enumerate(items):
            seq = [self.normalize(t) for t in toks]
            counts = Counter(seq)
            self._docs.append(counts)
            if self.proximity_bonus > 0.0:
                self._seqs.append(seq)
            self._lens.append(sum(counts.values()))
            for term, tf in counts.items():
                self._df[term] += 1
                self._postings.setdefault(term, []).append((idx, tf))
            if self.phrase_bonus > 0.0:
                pairs = dict.fromkeys(
                    f"{a} {b}"
                    for a, b in zip(seq, seq[1:], strict=False)
                    if _phrasable(a) and _phrasable(b)
                )
                for pair in pairs:
                    self._pair_postings.setdefault(pair, []).append(idx)

        self._n = len(items)
        self._pos_scanned = bytearray(self._n)
        self._avgdl = (sum(self._lens) / self._n) if self._n else 0.0
        # Deliberately empty. idf is a function of ``_n`` and one term's df, so
        # it is computed for the terms a query asks about rather than for the
        # whole vocabulary -- see ``_idf_of``. Building all 31k entries here
        # was 11.45 ms that the next append would discard anyway.
        self._idf = {}
        # Candidates for the fuzzy path. Built once per index, ASCII letters only.
        # Five is deliberate: English inflection (errors -> error) is one edit and
        # is a legitimate match -- raising this to six cost LoCoMo one case, and
        # skipping plural forms cost five. The reviewer flagged the inflection as
        # a defect; the measurement says it helps.
        #
        # ``None`` means "not built yet", not "empty": a full rebuild can defer
        # the comprehension to the first ``_expand`` that needs it. The lazy path
        # exists because a Chinese query never reaches that walk -- every term it
        # names is non-ASCII and skipped by ``_expand``'s guard -- so 2.08 ms of
        # a 2,979-row store's post-write first query was being spent building a
        # table no Chinese query reads (D-053).
        self._fuzzy_vocab: dict[str, int] | None = None
        # A full rebuild leaves nothing stale: every table was just derived from
        # the rows in hand.
        self._stats_stale = False

    def _fuzzy_candidates(self) -> dict[str, int]:
        """The fuzzy table, built on first use and reused until a write clears it.

        Separate from ``_fuzzy_vocab`` so an empty corpus is distinguishable from
        a table nobody has asked for yet: ``_expand`` must not mistake "not built"
        for "no candidates" and silently drop the whole correction path.
        """
        vocab = self._fuzzy_vocab
        if vocab is None:
            vocab = {
                term: df
                for term, df in self._df.items()
                if len(term) >= 5 and term.isascii() and term.isalpha()
            }
            self._fuzzy_vocab = vocab
        return vocab

    def add_document(self, doc_id: str, tokens: list[str]) -> bool:
        """Insert one document into an existing index, in place.

        Returns False when the id is already indexed. The index is keyed by
        position, so a second copy of one row would count its terms twice in
        ``_df`` and shift no position -- but it would make ``_ids`` longer than
        ``_docs``, and every later append would then land at the wrong offset.

        ``index_tokens`` is a full replacement: it walks every document to
        rebuild the postings. A store that writes one turn and then answers one
        question paid that walk on the query path. This appends exactly what
        the same loop body would append for the new document and marks the
        corpus-wide scoring tables stale; ``_touch_stats`` refreshes them before
        the next query. Deferring that refresh is what makes a batch cheap: the
        tables cost a logarithm per vocabulary entry, and recomputing them after
        every row of a batch paid it fifty times for one final value.
        """
        if doc_id in self._order:
            return False
        idx = self._n
        seq = [self.normalize(t) for t in tokens]
        counts = Counter(seq)
        self._ids.append(doc_id)
        self._order[doc_id] = idx
        self._docs.append(counts)
        if self.proximity_bonus > 0.0:
            # Length-checked at query time: a short ``_seqs`` silently degrades
            # proximity to plain BM25 instead of raising, so a missing append
            # would quietly remove a signal.
            self._seqs.append(seq)
        self._lens.append(sum(counts.values()))
        for term, tf in counts.items():
            self._df[term] += 1
            self._postings.setdefault(term, []).append((idx, tf))
        if self.phrase_bonus > 0.0:
            pairs = dict.fromkeys(
                f"{a} {b}"
                for a, b in zip(seq, seq[1:], strict=False)
                if _phrasable(a) and _phrasable(b)
            )
            for pair in pairs:
                self._pair_postings.setdefault(pair, []).append(idx)

        self._n += 1
        self._pos_scanned.append(0)
        # The scoring tables are left stale on purpose: they depend on ``_n``
        # and ``_df`` as a whole. ``_touch_stats`` catches them up once, before
        # the next query, so a batch of k writes pays for one refresh rather
        # than k. Policies cached against the old corpus size are dropped
        # right here so a stale flag and a populated cache never coexist --
        # ``_idf_of`` flushes the flag too, and a read that skipped both would
        # otherwise see values computed for one fewer document.
        self._stats_stale = True
        self._idf = {}
        # ``_fuzzy_vocab`` too: its df values moved with this append, so a table
        # built before it would expand a misspelling to a word whose document
        # count is now one short. ``None`` rather than a rebuild -- see D-053.
        self._fuzzy_vocab = None
        return True

    def set_document(self, doc_id: str, tokens: list[str]) -> bool:
        """Replace one indexed document's terms in place.

        Returns False when the id is not in the index. ``supersede`` rewrites a
        replacement row's token column when it inherits the replaced memory's
        words (D-027); carrying that into the index used to mean a full rebuild,
        which cost 368.8 ms on the next query (D-050). Only the terms that
        differ between the two versions are touched here.

        ``_df`` counts *documents containing a term*, not term occurrences, so it
        moves by one per term present in exactly one of the two versions -- not
        by the difference in tf. Getting that wrong leaves idf describing a
        corpus that never existed, which no `add_document` path can reveal.

        The postings list for a term records (position, tf). Order inside it is
        not load-bearing: ``search`` folds it into a candidate set, and ties are
        broken by ``_order``, not by posting position. An append here therefore
        does not re-sort it.
        """
        idx = self._order.get(doc_id)
        if idx is None:
            return False
        # The old token sequence is needed to retract its phrase entries, and
        # only ``_seqs`` holds it. An index built with the phrase bonus on but
        # the sequence cache off cannot be repaired in place, so the caller is
        # told to rebuild rather than left with a phrase posting that points at
        # this row without describing it.
        if self.phrase_bonus > 0.0 and len(self._seqs) != self._n:
            return False

        seq = [self.normalize(t) for t in tokens]
        counts = Counter(seq)
        old = self._docs[idx]

        for term in old:
            if term in counts:
                continue
            self._df[term] -= 1
            if not self._df[term]:
                del self._df[term]
            posting = self._postings.get(term)
            if posting is None:
                continue
            for pos, (doc, _) in enumerate(posting):
                if doc == idx:
                    posting.pop(pos)
                    break
            if not posting:
                del self._postings[term]

        for term, tf in counts.items():
            if term in old:
                posting = self._postings[term]
                for pos, (doc, _) in enumerate(posting):
                    if doc == idx:
                        posting[pos] = (idx, tf)
                        break
            else:
                self._df[term] += 1
                self._postings.setdefault(term, []).append((idx, tf))

        if self.phrase_bonus > 0.0:
            before = self._seqs[idx]
            old_pairs = {
                f"{a} {b}"
                for a, b in zip(before, before[1:], strict=False)
                if _phrasable(a) and _phrasable(b)
            }
            new_pairs = {
                f"{a} {b}"
                for a, b in zip(seq, seq[1:], strict=False)
                if _phrasable(a) and _phrasable(b)
            }
            for pair in old_pairs - new_pairs:
                docs = self._pair_postings.get(pair)
                if docs is None:
                    continue
                if idx in docs:
                    docs.remove(idx)
                if not docs:
                    del self._pair_postings[pair]
            for pair in new_pairs - old_pairs:
                self._pair_postings.setdefault(pair, []).append(idx)

        if self.proximity_bonus > 0.0 and len(self._seqs) == self._n:
            self._seqs[idx] = seq
            # The positions moved with the tokens. Dropping the whole table is
            # the cheap, obviously correct option: set_document is a rare,
            # single-row repair compared with the scans it would be protecting.
            self._pos.clear()
            self._pos_tokens = 0
            self._pos_scanned[idx] = 0
        self._docs[idx] = counts
        self._lens[idx] = sum(counts.values())
        # ``_idf`` and ``_avgdl`` both moved: df changed for some terms and the
        # document grew or shrank. ``_avgdl`` is reshaped from the stored
        # lengths on the next query (0.02 ms); the idf cache is emptied now,
        # because every entry contains the old ``_n``. Neither is patched term
        # by term: the query that follows names its own few terms and fills
        # those.
        self._stats_stale = True
        self._idf = {}
        # The df values the fuzzy table ranks candidates by moved here as well,
        # and unlike idf they are *read* outside the stale flag's reach:
        # ``_expand`` can run before anything calls ``_touch_stats``. Dropped,
        # not rebuilt, for the reason D-053 measured.
        self._fuzzy_vocab = None
        return True

    def _touch_stats(self) -> None:
        """Rebuild the corpus-wide scoring tables if an append invalidated them.

        ``_idf`` is *dropped*, not rebuilt, for a reason the cost makes plain.
        Every entry contains ``_n``, so one more document moves all of them --
        but a query names about ten terms out of a 31,133-term vocabulary, and
        recomputing every entry for that was 11.45 ms of the 12.66 ms a
        post-write query paid (measured on a 2,978-row copy of the real store).
        ``_idf_of`` fills in just the terms in hand, at 0.40 ms.

        ``_avgdl`` stays whole on purpose: it is one sum over the stored
        lengths (0.02 ms), and it is summed rather than updated with a running
        formula so the result stays bit-identical to a fresh ``index_tokens``
        over the same rows -- a float accumulated one document at a time drifts
        in the last bits and can flip a tie.
        """
        if not self._stats_stale:
            return
        self._avgdl = (sum(self._lens) / self._n) if self._n else 0.0
        # The cached values describe the corpus before the write, so they are
        # discarded. Nothing reads ``_df`` or ``_n`` lazily: both are patched
        # in place by ``add_document`` and ``set_document``.
        self._idf = {}
        if self.fuzzy:
            # Dropped rather than rebuilt: the comprehension over the whole
            # vocabulary costs 2.08 ms on a 2,979-row store, and a Chinese query
            # never reads the result. Rebuilt on first use by
            # ``_fuzzy_candidates``, which is the only reader (D-053).
            self._fuzzy_vocab = None
        self._stats_stale = False

    def _idf_of(self, term: str) -> float:
        """Return one term's idf, computing it on first ask.

        BM25's idf is ``log(1 + (N - df + 0.5) / (df + 0.5))``. It depends on
        two numbers -- the corpus size and one term's document frequency -- so
        only the terms a query names have to be computed. A real query names
        about ten out of a 31,133-term vocabulary; computing the other 31,123
        was 11.45 ms of the 12.66 ms paid on the first query after every write
        (2,978-row copy of the real store).

        The value is memoised in ``_idf``. Any write sets ``_stats_stale``,
        which invalidates the whole cache because ``_n`` moved, and
        ``_touch_stats`` drops it. This method flushes that flag itself so a
        caller that skipped ``search`` cannot read a value describing the
        corpus as it was before the write.

        Returns 0.0 for a term the corpus does not contain, matching the old
        ``_idf.get(term, 0.0)``: a query term with no documents cannot score.
        """
        if self._stats_stale:
            self._touch_stats()
        cached = self._idf.get(term)
        if cached is not None:
            return cached
        df = self._df.get(term)
        if not df:
            return 0.0
        value = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
        self._idf[term] = value
        return value

    def _expand(self, terms: list[str]) -> list[str]:
        """Add the corpus word an unknown English query word was probably meant to be.

        Only words the corpus has never contained are expanded, only ASCII words,
        and only from six letters up. Those three guards matter: ``test`` ->
        ``tests`` is a legitimate edit but not a misspelling, and expanding every
        short word would rewrite half of an English query.

        The closest word by document frequency wins, so between two candidates
        the more common one is chosen.
        """
        if not self.fuzzy:
            return terms
        out = list(terms)
        for term in set(terms):
            if term in self._df or len(term) < 6 or not term.isascii() or not term.isalpha():
                continue
            # Asked for only once a term actually reaches the walk, so a query
            # with no unknown ASCII word never builds the table at all.
            best: str | None = None
            best_df = -1
            for candidate, df in self._fuzzy_candidates().items():
                if abs(len(candidate) - len(term)) > 1:
                    continue
                if _within_one_edit(term, candidate) and df > best_df:
                    best, best_df = candidate, df
            if best is not None and best not in out:
                out.append(best)
        return out

    def _positions_of(self, idx: int) -> dict[str, list[int]]:
        """Term -> sorted token positions for one document, cached (D-076).

        Built only when the proximity path has already scanned this document
        once; a one-off scan uses ``window_proximity`` directly and allocates
        nothing. The table holds every token's position in exactly one list, and
        its total size in tokens is capped by ``POSITION_CACHE_MAX_TOKENS``.
        The cache is dropped when that budget would be exceeded, on a full
        index rebuild, and when ``set_document`` rewrites a document.
        """
        table = self._pos.get(idx)
        if table is not None:
            return table
        table = {}
        for pos, term in enumerate(self._seqs[idx]):
            bucket = table.get(term)
            if bucket is None:
                table[term] = [pos]
            else:
                bucket.append(pos)
        size = len(self._seqs[idx])
        if size and size <= POSITION_CACHE_MAX_TOKENS:
            if self._pos_tokens + size > POSITION_CACHE_MAX_TOKENS:
                self._pos.clear()
                self._pos_tokens = 0
            self._pos[idx] = table
            self._pos_tokens += size
        return table

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_filter: Callable[[str], bool] | None = None,
    ) -> list[tuple[str, float]]:
        """Rank the documents that can score for ``query``.

        ``candidate_filter`` is an optional predicate called with each candidate
        document's id before it is scored. A False answer skips that document's
        BM25 terms and its proximity scan. It cannot change the score or the
        position of any document that is kept, so a caller may pass the visibility
        rules it would otherwise apply to the result (D-074). The predicate is not
        called for documents that hold none of the query's terms.
        """
        if not self._n:
            return []
        # An append since the last query left the idf table and average length
        # describing the corpus as it was. Catch them up here, where the cost is
        # paid by whoever asks next rather than by every write.
        self._touch_stats()
        q_terms = [self.normalize(t) for t in self.query_fn(query)]
        # Pairs are taken before fuzzy expansion: an appended correction is not
        # adjacent to anything, and treating it as such would invent a phrase.
        q_pairs = [
            (a, b)
            for a, b in zip(q_terms, q_terms[1:], strict=False)
            if self.phrase_bonus > 0.0 and _phrasable(a) and _phrasable(b)
        ]
        # Proximity is a property of the question as asked. A fuzzy correction is
        # a guess about a word the corpus never contained, and letting it into the
        # window would reward a document for containing the guess.
        #
        # ASCII words only, the same scope the phrase index uses (D-041) and for
        # the same structural reason: Chinese indexes character bigrams, so a
        # term hit there already means two adjacent characters, and a Chinese
        # query expands to 7-11 terms whose co-occurrence measures tokeniser
        # agreement rather than topic concentration. Measured on the Chinese
        # benchmark (D-042): the bonus is flat at hit@1 and costs one question at
        # hit@5, with every candidate scoring the same proximity -- it separates
        # nothing there while perturbing the fold.
        q_distinct = (
            [t for t in dict.fromkeys(q_terms) if _phrasable(t)]
            if self.proximity_bonus > 0.0
            else []
        )
        if self.fuzzy:
            q_terms = self._expand(q_terms)
        if not q_terms:
            return []

        # Only documents containing at least one query term can score above zero,
        # so walk the postings instead of the corpus. A query with one rare term
        # touches a handful of documents out of tens of thousands.
        candidates: set[int] = set()
        for term in q_terms:
            posting = self._postings.get(term)
            if posting:
                candidates.update(idx for idx, _ in posting)
        if not candidates:
            return []
        if candidate_filter is not None:
            ids = self._ids
            candidates = {idx for idx in candidates if candidate_filter(ids[idx])}
            if not candidates:
                return []

        avgdl = self._avgdl or 1.0
        # One idf per query term, computed once. The vocabulary is 31k and a
        # query names about ten of it; this dict keeps the scoring loop a
        # plain lookup instead of a method call per (candidate, term).
        idf_by_term = {term: self._idf_of(term) for term in q_terms}
        pair_bonus_by_doc: dict[int, float] = {}
        for a, b in q_pairs:
            postings = self._pair_postings.get(f"{a} {b}")
            if not postings:
                continue
            weight = idf_by_term.get(a, 0.0) + idf_by_term.get(b, 0.0)
            for idx in postings:
                pair_bonus_by_doc[idx] = pair_bonus_by_doc.get(idx, 0.0) + weight
        ranked: list[tuple[int, float]] = []
        for idx in candidates:
            counts = self._docs[idx]
            dl = self._lens[idx]
            norm = self.k1 * (1.0 - self.b + self.b * dl / avgdl)
            score = 0.0
            for term in q_terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                score += idf_by_term[term] * (tf * (self.k1 + 1.0)) / (tf + norm)
            if pair_bonus_by_doc:
                score += self.phrase_bonus * pair_bonus_by_doc.get(idx, 0.0)
            if score > 0.0:
                ranked.append((idx, score))

        if self.proximity_bonus > 0.0 and len(q_distinct) >= self.proximity_min_terms:
            # The sequence cache is built only when the bonus was on at *index*
            # time. Raising it afterwards is a caller error, and an IndexError
            # mid-query would be a worse answer than falling back to plain BM25.
            if len(self._seqs) == self._n:
                ranked = self._apply_proximity(ranked, q_distinct, top_k)
            else:
                ranked.sort(key=lambda kv: (-kv[1], self._order.get(self._ids[kv[0]], 0)))
        else:
            ranked.sort(key=lambda kv: (-kv[1], self._order.get(self._ids[kv[0]], 0)))

        return [(self._ids[idx], score) for idx, score in ranked[:top_k]]

    def _apply_proximity(
        self,
        ranked: list[tuple[int, float]],
        q_distinct: list[str],
        top_k: int,
    ) -> list[tuple[int, float]]:
        """Scale each candidate's score by how concentrated the query is in it.

        **A document shorter than three windows is skipped.** There is no
        "passage" in a one-sentence belief, so the signal degenerates into
        document coverage -- which D-041 measured as flat or worse -- while
        keeping a multiplicative weight large enough to outvote BM25 outright.
        Measured on PrecisionMemBench (D-042): without this guard the bonus puts
        a scope-bleed belief into `negative-guidance-mongoose` and the benchmark
        drops 74/77 -> 73/77. With it, every PMB belief is below the floor and
        the benchmark is untouched.

        No pruning. Two bounds were written for this loop -- a per-document
        bound from the terms the document contains at all, and a ceiling bound
        from the maximum possible boost -- and `bench.locomo.pruning_effect_probe`
        measured both as ineffective at the shipped alpha: 271.6 proximity calls
        per query out of 272 candidates, in both the filtered and unfiltered call
        shapes. The ceiling is 2.5x, so no realistic gap between neighbouring
        scores ever clears it, and LoCoMo's sessions carry most of a question's
        terms, so `present / n_terms` is near 1 as well. Sixty lines of bound
        arithmetic that never fires, and that produced two wrong-answer bugs
        while being written, is a worse trade than 8 ms.

        **Presence answers most calls before any token is scanned.** The
        document's term multiset (``_docs``) is what the index already scored
        it by, so asking whether each query term occurs in it costs one hash
        lookup per term. For two of the three outcomes that lookup decides the
        result on its own, because the window arithmetic cannot change it:

        * no query term occurs -> ``0.0`` (the document only matched through a
          phrase pair or a fuzzy correction, neither of which may take part)
        * exactly one occurs -> ``1 / len(q_distinct)``, since one term is
          trivially inside its own window wherever it sits

        Only a document holding two or more distinct query terms needs the
        scan. Measured on the first 120 queries of the LoCoMo run (13,035
        recorded calls): 42% had no query term present and 37% had exactly one, and
        those two groups held 80% of the time spent in ``window_proximity``.
        Skipping their scans left every score bit-identical. In the LoCoMo
        phase breakdown (D-072) this method fell from 23.6 s to 7.1 s across
        1540 queries, and the query phase as a whole from 45.4 s to 21.7 s.

        Ordering keys: boosted score, then index insertion order. The same rule
        the index uses, and for the same reason: ties must not depend on
        identifier.
        """
        alpha = self.proximity_bonus
        floor = self.proximity_min_doc_tokens or self.proximity_window * 3
        order = self._order
        docs = self._docs
        seqs = self._seqs
        # An empty q_distinct reaches here when proximity_min_terms is 0 and the
        # query holds no ASCII word; no document can hold a term of an empty
        # query, so the shortcut below keeps every score as window_proximity did.
        # A window below one is the other case that keeps every score:
        # window_proximity returns 0.0 for it whatever the presence, so the
        # one-term shortcut must not apply 1/n there (D-073).
        single = 1.0 / len(q_distinct) if q_distinct and self.proximity_window >= 1 else 0.0
        if self.proximity_window < 1:
            # window_proximity answers 0.0 for every document, so every factor
            # is 1.0 and only the ordering is left to do. Returning early here
            # keeps the disabled case away from the position cache (D-073/D-076).
            ordered = sorted(ranked, key=lambda kv: (-kv[1], order.get(self._ids[kv[0]], 0)))
            return ordered[:top_k]
        out: list[tuple[int, float]] = []
        for idx, score in ranked:
            if self._lens[idx] >= floor:
                counts = docs[idx]
                present = 0
                for term in q_distinct:
                    if term in counts:
                        present += 1
                        if present > 1:
                            break
                if not present:
                    out.append((idx, score))
                elif present == 1:
                    out.append((idx, score * (1.0 + alpha * single)))
                else:
                    if not self._pos_scanned[idx]:
                        self._pos_scanned[idx] = 1
                        prox = window_proximity(q_distinct, seqs[idx], self.proximity_window)
                    else:
                        prox = _window_proximity_from_positions(
                            self._positions_of(idx), q_distinct, self.proximity_window
                        )
                    out.append((idx, score * (1.0 + alpha * prox)))
            else:
                out.append((idx, score))
        out.sort(key=lambda kv: (-kv[1], order.get(self._ids[kv[0]], 0)))
        return out[:top_k]
