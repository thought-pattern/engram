"""Which stored facts a question is answered with.

A question's own words choose the facts: a fact that says more of them is nearer to what was asked, and one that says
none of a number the question names is about something else. The graph reads (``graph_recall.graph_lookup``) find the
facts that may fit; the functions here hold no state and read nothing.
"""

from re import compile as re_compile

from nltk.tag import pos_tag
from nltk.tokenize import word_tokenize

from engram.constants_graph import GRAPH_REPLY_FACT_LIMIT
from engram.constants_identity import IDENTITY_OPERATOR_TOKENS
from engram.constants_language import COMMAND_WORDS, CONTENT_POS_TAGS, QUESTION_WORDS
from engram.nltk_data import NLTK_RESOURCES
from engram.text import stem_text

WORD_RE = re_compile(r"\w+")


def word_stems(text: str) -> set[str]:
    """The stems of every word of a text; ``functools.lru_cache`` gives those of ``functools`` and ``lru_cache``."""
    result = {stem_text(word) for word in WORD_RE.findall(text.lower())}
    return result


def question_terms(text: str, stopwords: set[str]) -> dict[str, str]:
    """The words that say what a question is about, by stem, each with the text a stored fact is searched for.

    Nouns, verbs, adjectives, adverbs, numbers and names written as code count. The words that ask (``what``,
    ``how many``), those that command (``tell``) and those that join do not.
    """
    if not text.strip():
        return {}
    NLTK_RESOURCES.require()
    left_out = stopwords | QUESTION_WORDS | COMMAND_WORDS | IDENTITY_OPERATOR_TOKENS
    terms: dict[str, str] = {}
    for token, tag in pos_tag(word_tokenize(text)):
        if tag not in CONTENT_POS_TAGS and token.isalpha():
            continue
        # A clitic ("'s") is a token of its own and says nothing.
        for word in () if token.startswith("'") else WORD_RE.findall(token.lower()):
            if word not in left_out:
                stem = stem_text(word)
                terms.setdefault(stem, stem if word.startswith(stem) else word)
    return terms


def facts_for_question(terms: dict[str, str], rows: list[dict]) -> list[tuple[str, str, str]]:
    """The facts of ``rows`` that answer a question of these ``terms``, nearest first; [] when none may.

    Every fact that says all of the question's words is kept, up to the reply's limit. Where none says them all, the one
    nearest fact is: the most words said, then the greatest similarity, then the shortest. The others are about
    something else, and a reply that joined them would hide the one that answers. A row carries ``subject``,
    ``predicate`` and ``object``, its ``similarity`` where the vector index found it, and as ``asked_name`` the
    question's own name for the entity it was found by, which may be an alias the fact does not say.
    """
    numbers = {stem for stem in terms if any(character.isdigit() for character in stem)}
    found: dict[tuple, dict] = {}
    for row in rows:
        subject, predicate, obj = (" ".join(row.get(part, "").split()) for part in ("subject", "predicate", "object"))
        if not (subject and predicate and obj):
            continue
        fact = {"fact": (subject, predicate, obj), "said": set(), "similarity": 0.0}
        # The same fact found twice, or stored with its predicate in another case, is one fact.
        held = found.setdefault((subject, predicate.casefold(), obj), fact)
        held["said"] |= word_stems(" ".join((subject, predicate, obj, row.get("asked_name", "")))) & set(terms)
        held["similarity"] = max(held.get("similarity", 0.0), float(row.get("similarity", 0.0) or 0.0))
    ordered = sorted(
        (held for held in found.values() if numbers <= held.get("said", set())),
        key=lambda held: (
            -len(held.get("said", set())),
            -held.get("similarity", 0.0),
            len(" ".join(held.get("fact", ()))),
            held.get("fact", ()),
        ),
    )
    complete = [held for held in ordered if len(held.get("said", set())) == len(terms)]
    chosen = complete[:GRAPH_REPLY_FACT_LIMIT] if complete else ordered[:1]
    result = [held.get("fact", ()) for held in chosen]
    return result
