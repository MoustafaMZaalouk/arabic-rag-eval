"""Arabic normalization (the canonical M1 normalizer).

NFKC, remove Arabic diacritics and tatweel, fold alef variants to bare alef,
alef-maqsura to ya, ta marbuta to ha, hamza-on-waw to waw, hamza-on-ya to ya,
map non-word characters to spaces (punctuation-stripping), collapse
whitespace, lowercase. Applied identically to passages (dedupe hash and
indexing) and questions (query time), so the comparison is consistent
everywhere. Intentionally simple and deterministic: no stemming, no stopword
removal - anything fancier must show a measured improvement first.

Note: the hamza-on-waw/ya fold is inert for the M1 pool - punctuation
stripping alone already yields the same 1,739 unique passages. It is kept as
part of the canonical normalizer definition; M1 metrics are computed with it
applied.
"""

import re
import unicodedata

# Diacritics: U+0610-U+061A, U+064B-U+065F, U+0670, U+06D6-U+06ED; plus tatweel U+0640.
_DIACRITICS = re.compile('[ً-ًٚ-ٰٟۖ-ۭـ]')
_ALEF_VARIANTS = re.compile('[أإآٱ]')
_WHITESPACE = re.compile(r'\s+')
_NON_WORD = re.compile(r'[^\w\s]', re.UNICODE)
_UNDERSCORE = re.compile(r'_+')


def normalize(text: str) -> str:
    """Normalize one string for retrieval; returns '' for empty/None input."""
    if not text:
        return ''
    text = unicodedata.normalize('NFKC', text)
    text = _DIACRITICS.sub('', text)
    text = _ALEF_VARIANTS.sub('ا', text)
    text = text.replace('ى', 'ي').replace('ة', 'ه').replace('ؤ', 'و').replace('ئ', 'ي')
    text = _NON_WORD.sub(' ', text)
    text = _UNDERSCORE.sub(' ', text)
    return _WHITESPACE.sub(' ', text).strip().lower()


def tokens(text: str) -> list:
    """Normalize then split on whitespace."""
    norm = normalize(text)
    return norm.split() if norm else []
