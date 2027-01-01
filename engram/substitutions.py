"""Text substitution and sentence splitting for ENGRAM.

Applies word substitution maps to normalize input text and to perform
pronoun/person transformations in templates; the maps themselves
(``DEFAULT_CONTRACTIONS``, ``DEFAULT_GENDER``) belong to ``constants``. Also
splits text into sentences with NLTK's punkt tokenizer, whose data
``nltk_data.NLTK_RESOURCES`` requires and loads.
"""

from re import Match, sub as re_sub

from nltk.tokenize import sent_tokenize

from engram.constants_language import DEFAULT_CONTRACTIONS, DEFAULT_GENDER
from engram.nltk_data import NLTK_RESOURCES


def get_all_input_subs(maps: dict) -> dict[str, str]:
    """Get combined substitution map for input normalization.

    Returns contractions and custom substitutions merged.
    """
    result = {}
    result.update(maps.get("contractions", {}))
    result.update(maps.get("custom", {}))
    return result


def substitute_word(match: Match, subs: dict[str, str]) -> str:
    """Substitute one non-whitespace token while preserving surrounding punctuation and case."""
    word = match.group(0)
    prefix = ""
    suffix = ""
    core = word

    while core and not core[0].isalnum():
        prefix += core[0]
        core = core[1:]

    while core and not core[-1].isalnum():
        suffix = core[-1] + suffix
        core = core[:-1]

    if not core:
        return word

    normalized_core = core.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'").replace("\u2032", "'")
    lower_core = normalized_core.lower()
    if lower_core not in subs:
        return word

    replacement = subs.get(lower_core, "")
    if core.isupper():
        replacement = replacement.upper()
    elif core[0].isupper() and replacement:
        replacement = replacement[0].upper() + replacement[1:]
    substituted = prefix + replacement + suffix
    return substituted


def apply_substitutions(text: str, subs: dict[str, str]) -> str:
    """Apply word-by-word substitutions to text while preserving whitespace and line breaks.

    Substitutions are applied to whole words only (not partial matches).
    Case, indentation, and line breaks are preserved in the output.

    Args:
        text: Input text.
        subs: Substitution map (lowercase keys -> replacement).

    Returns:
        Text with substitutions applied.
    """
    if not subs or not text:
        return text

    substituted = re_sub(r"\S+", lambda match: substitute_word(match, subs), text)
    return substituted


def expand_contractions(text: str, contractions=DEFAULT_CONTRACTIONS) -> str:
    """Expand contractions in text.

    Args:
        text: Input text.
        contractions: Custom contractions map; defaults to the standard map.

    Returns:
        Text with contractions expanded.
    """
    expanded = apply_substitutions(text, contractions)
    return expanded


def apply_gender(text: str, gender_map=DEFAULT_GENDER) -> str:
    """Apply gender substitution (gendered pronouns -> singular they/them).

    Args:
        text: Input text.
        gender_map: Custom gender map; defaults to the standard map.

    Returns:
        Text with gender substitutions applied.
    """
    substituted = apply_substitutions(text, gender_map)
    return substituted


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using NLTK.

    Uses NLTK's sent_tokenize for robust sentence boundary detection.
    Handles abbreviations (Mr., Dr.), decimals, URLs, etc.

    Args:
        text: Input text.

    Returns:
        List of sentences (stripped of leading/trailing whitespace).

    Raises:
        RuntimeError: required NLTK data is not available.
    """
    if not text or not text.strip():
        result = []
        return result

    NLTK_RESOURCES.require()
    sentences = sent_tokenize(text)

    cleaned = [s.strip() for s in sentences if s.strip()]
    return cleaned
