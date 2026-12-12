"""Friendly phrasing of recalled canonical facts.

A recalled fact is a canonical triple whose predicate is the graph's
slug (``located_in``). The raw projection reads ``Athens located_in
Greece``; this renders ``Athens is located in Greece.``. The wooden part
is the connector -- whether a predicate wants a copula (``is located
in``), a passive (``was authored by``), a possessive noun role (``'s
performer is``), or a bare active verb (``owns``). That split is a
grammatical property of each predicate, and spaCy's morphology recovers
it where a word list or NLTK's context-free tags cannot: ``VerbForm=Fin``
marks an active finite verb (``owns``, ``leads to``), ``VerbForm=Part`` a
stative participle (``located in``), and a nominal head a noun role
(``performer``). NLTK collapses ``located`` and ``founded`` to one
``VBN``; spaCy separates them and gives the head POS that picks the
article (``a member of`` vs ``located in``).

The frame is derived from each predicate without retaining hidden module
state. Parsed alone, a finite verb such as ``prevents`` reads as a plural
noun and ``get`` reads as an infinitive. Such a label is re-read after a
subject pronoun and becomes a verb only if WordNet knows its lemma as one.
A small override map keyed by slug gives the temporal predicates an idiom
(``date of birth`` -> ``was born on``) and fixes the remaining misreads. An override never
calls spaCy; every other label is parsed with the pre-provisioned model, which is a
hard requirement.

This is presentation only. ENGRAM owns the packaged idiomatic frame data that
Tapestry also reads, while each process owns its parser policy. ENGRAM does not
depend on Tapestry. Dynamic labels are literal text, never extra format fields.
"""

from nltk.corpus import wordnet
from spacy.language import Language

from engram.constants_language import FRAME_OVERRIDES, VOWELS
from engram.nltk_data import NLTK_RESOURCES
from engram.spacy_setup import SPACY_PIPELINES


def deslug(predicate: str) -> str:
    """Turn a canonical slug into its surface label (``located_in`` -> ``located in``)."""
    result = predicate.replace("_", " ").strip()
    return result


def finite_verb_label(nlp: Language, head, normalized: str) -> bool:
    """Recognize a verb label that spaCy misreads when it is parsed alone.

    Parsed alone, ``prevents`` or ``results in`` reads as a plural noun, and
    ``get`` or ``work better with`` reads as an infinitive. After a subject
    pronoun the tagger reads each one as a finite verb. WordNet must also know
    the lemma as a verb, so a noun role such as ``genre`` keeps its noun
    reading. WordNet is a required NLTK package; when its data is missing
    this raises ``RuntimeError``.
    """
    plural_noun = head.pos_ == "NOUN" and head.morph.get("Number", []) == ["Plur"]
    if not plural_noun and head.morph.get("VerbForm", []) != ["Inf"]:
        result = False
        return result
    carried = nlp("it " + normalized)
    if len(carried) < 2:
        result = False
        return result
    token = carried[1]
    if token.pos_ != "VERB" or token.morph.get("VerbForm", []) != ["Fin"]:
        result = False
        return result
    # WordNet is a required package: missing data raises rather than reading as "not a verb".
    NLTK_RESOURCES.require()
    with NLTK_RESOURCES.reader_lock:
        verb_synsets = wordnet.synsets(token.lemma_, pos=wordnet.VERB)
    result = bool(verb_synsets)
    return result


def frame_for_label(label: str) -> str:
    """Derive a ``{s} ... {o}`` frame from a label's grammar via spaCy morphology.

    Raises ``RuntimeError`` when the spaCy model is not installed.
    """
    normalized = label.lower().strip()
    if not normalized:
        result = ""
        return result
    nlp = SPACY_PIPELINES.pipeline(disable=("parser", "ner"))
    literal_label = label.strip().replace("{", "{{").replace("}", "}}")
    doc = nlp(normalized)
    if len(doc) == 0:
        result = ""
        return result
    head = doc[0]
    ends_prep = doc[-1].pos_ == "ADP"
    verb_form = head.morph.get("VerbForm", [])

    if head.pos_ == "AUX":
        # The label carries its own auxiliary (``is succeeded by``, ``can be``).
        result = "{s} " + literal_label + " {o}"
        return result

    present_finite = (verb_form == ["Fin"] and head.morph.get("Tense", []) == ["Pres"]) or (
        head.pos_ == "NOUN" and head.morph.get("Number", []) == ["Plur"] and finite_verb_label(nlp, head, normalized)
    )
    if present_finite:
        result = "{s} " + literal_label + " {o}"
        return result

    if normalized.endswith(" by"):
        result = "{s} was " + literal_label + " {o}"
        return result

    if verb_form == ["Fin"] or finite_verb_label(nlp, head, normalized):
        result = "{s} " + literal_label + " {o}"
        return result

    if verb_form == ["Part"]:
        # A participle behind a preposition is stative (`located in`); a
        # bare participle is a past-tense active verb (`created`).
        if ends_prep:
            result = "{s} is " + literal_label + " {o}"
            return result
        result = "{s} " + literal_label + " {o}"
        return result

    if verb_form == ["Inf"]:
        # spaCy reads a bare standalone noun (`genre`) as a base-form verb;
        # in this vocabulary those are noun roles.
        result = "{s}'s " + literal_label + " is {o}"
        return result

    if head.pos_ == "ADJ":
        result = "{s} is " + literal_label + " {o}"
        return result

    if head.pos_ in ("NOUN", "PROPN"):
        if ends_prep:
            article = "an " if normalized[:1] in VOWELS else "a "
            result = "{s} is " + article + literal_label + " {o}"
            return result
        result = "{s}'s " + literal_label + " is {o}"
        return result

    result = "{s} " + literal_label + " {o}"
    return result


def frame_for_predicate(predicate: str) -> str:
    """Return the configured or grammatically derived frame for a predicate slug."""
    override = FRAME_OVERRIDES.get(predicate, "")
    if override:
        result = override
        return result
    label = deslug(predicate)
    if not label:
        result = ""
        return result
    result = frame_for_label(label)
    return result


def phrase_fact(subject: str, predicate: str, obj: str) -> str:
    """Phrase one canonical triple as a friendly sentence, or "" if a slot is empty."""
    clean_subject = subject.strip() if subject else ""
    clean_object = obj.strip() if obj else ""
    if not (clean_subject and predicate and predicate.strip() and clean_object):
        result = ""
        return result
    frame = frame_for_predicate(predicate)
    if not frame:
        result = ""
        return result
    rendered = frame.format(s=clean_subject, o=clean_object)
    result = rendered if rendered.endswith(".") else rendered + "."
    return result


def phrase_facts(facts: list) -> str:
    """Phrase a list of (subject, predicate, object) triples into prose."""
    sentences = []
    for subject, predicate, obj in facts:
        sentence = phrase_fact(subject, predicate, obj)
        if sentence:
            sentences.append(sentence)
    result = " ".join(sentences)
    return result
