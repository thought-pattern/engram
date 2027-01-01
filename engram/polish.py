"""Output polish for ENGRAM responses.

Template substitution splices lowercase wildcard captures into authored text,
so a response can read "nice to know you're tired i have been working". This
module applies the mechanical casing repairs a reader expects: each sentence
starts with a capital letter, and the pronoun I (and its contractions) is
always capitalized. It deliberately does no grammar correction and inserts no
punctuation -- templates author their own punctuation, and anything beyond
casing risks rewriting content.
"""

from re import compile as re_compile

from engram.constants_language import STANDALONE_I_FORMS
from engram.substitutions import apply_substitutions, split_sentences

FENCE_OPEN_PATTERN = re_compile(r"[ \t]*(`{3,}|~{3,})([^\n]*)(?:\n|$)")
PARAGRAPH_BREAK_PATTERN = re_compile(r"(\n[ \t]*\n+)")
CODE_TOKEN_CHARACTERS = set("()[]{}=_/:0123456789@#$<>+*%|\\^~`")


def split_code_segments(text: str) -> list[tuple[bool, str]]:
    """Split text into ``(is_code, segment)`` pairs, honoring fenced block delimiter lengths."""
    segments: list[tuple[bool, str]] = []
    prose_start = 0
    cursor = 0
    length = len(text)
    while cursor < length:
        at_line_start = cursor == 0 or text[cursor - 1] == "\n"
        if at_line_start:
            fence_match = FENCE_OPEN_PATTERN.match(text, cursor)
            if fence_match:
                fence = fence_match.group(1)
                info = fence_match.group(2)
                fence_char = fence[0]
                if fence_char == "~" or "`" not in info:
                    if prose_start < cursor:
                        segments.append((False, text[prose_start:cursor]))
                    block_end = length
                    scan = fence_match.end()
                    close_pattern = re_compile(rf"[ \t]*{fence_char}{{{len(fence)},}}[ \t]*(?:\n|$)")
                    while scan < length:
                        line_end = text.find("\n", scan)
                        next_scan = length if line_end < 0 else line_end + 1
                        if close_pattern.fullmatch(text[scan:next_scan]):
                            block_end = next_scan
                            break
                        scan = next_scan
                    segments.append((True, text[cursor:block_end]))
                    cursor = block_end
                    prose_start = cursor
                    continue
        if text[cursor] == "`":
            run_end = cursor
            while run_end < length and text[run_end] == "`":
                run_end += 1
            tick_count = run_end - cursor
            line_end = text.find("\n", run_end)
            search_limit = length if line_end < 0 else line_end
            search = run_end
            close_end = -1
            while search < search_limit:
                tick_pos = text.find("`", search, search_limit)
                if tick_pos < 0:
                    break
                close_run_end = tick_pos
                while close_run_end < search_limit and text[close_run_end] == "`":
                    close_run_end += 1
                if close_run_end - tick_pos == tick_count:
                    close_end = close_run_end
                    break
                search = close_run_end
            if close_end > run_end:
                if prose_start < cursor:
                    segments.append((False, text[prose_start:cursor]))
                segments.append((True, text[cursor:close_end]))
                cursor = close_end
                prose_start = cursor
                continue
            cursor = run_end
            continue
        cursor += 1
    if prose_start < length:
        segments.append((False, text[prose_start:length]))
    return segments


def should_capitalize_token(token: str) -> bool:
    """Return whether a sentence-initial token is lowercase prose rather than code or a cased identifier."""
    if not token or not token[0].islower():
        result = False
        return result
    core = token.rstrip(".!?,;:")
    if not core or (token.endswith(":") and len(core) == 1):
        result = False
        return result
    if any(char.isupper() or char in CODE_TOKEN_CHARACTERS for char in core) or "." in core:
        result = False
        return result
    result = True
    return result


def polish_sentence(sentence: str) -> str:
    """Capitalize a sentence's opening prose word when appropriate."""
    tokens = sentence.split(maxsplit=1)
    if not tokens or not should_capitalize_token(tokens[0]):
        return sentence
    polished = sentence[0].upper() + sentence[1:]
    return polished


def polish_paragraph(paragraph: str) -> str:
    """Polish standalone I forms and sentence starts within one prose paragraph in place."""
    if not paragraph or not paragraph.strip():
        return paragraph
    substituted = apply_substitutions(paragraph, STANDALONE_I_FORMS)
    sentences = split_sentences(substituted)
    if not sentences:
        return substituted
    pieces: list[str] = []
    cursor = 0
    for sentence in sentences:
        position = substituted.find(sentence, cursor)
        if position < 0:
            continue
        pieces.append(substituted[cursor:position])
        pieces.append(polish_sentence(sentence))
        cursor = position + len(sentence)
    pieces.append(substituted[cursor:])
    polished = "".join(pieces)
    return polished


def polish_response(text: str) -> str:
    """Repair casing in a response: sentence starts and the pronoun I.

    Args:
        text: Response text (may contain several sentences, paragraphs, or code).

    Returns:
        The text with prose sentence-initial letters and standalone I capitalized,
        preserving line breaks, paragraph breaks, indentation, code spans, and identifiers.
    """
    if not text or not text.strip():
        return text

    segments = split_code_segments(text)
    output: list[str] = []
    for is_code, segment in segments:
        if is_code:
            output.append(segment)
            continue
        paragraphs = PARAGRAPH_BREAK_PATTERN.split(segment)
        for paragraph_index, part in enumerate(paragraphs):
            if paragraph_index % 2 == 1:
                output.append(part)
            else:
                output.append(polish_paragraph(part))
    polished = "".join(output)
    return polished
