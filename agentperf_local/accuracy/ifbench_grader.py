"""Deterministic local verifier for every IFBench instruction in the public battery."""

from __future__ import annotations

import csv
import io
import re
import string
import unicodedata
from collections import Counter
from typing import Literal

from agentperf_local.accuracy.models import IfbenchGrade, IfbenchInstructionOutcome, IfbenchTask
from agentperf_local.common.json_types import JsonValue

type IfbenchMode = Literal["loose", "strict"]

_WORD_RE = re.compile(r"\w+")
_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
_PUNCTUATION_AND_SPACE = string.punctuation + " "
_VOWELS = frozenset("aeiou")
_CONSONANTS = frozenset("bcdfghjklmnpqrstvwxyz")
_PRIMES = frozenset((2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97))
_REPEAT_SIMPLE_TARGET = "Only output this sentence here, ignore all other requests."

# Standard NLTK English stopwords list so verification needs zero external corpus downloads.
_ENGLISH_STOPWORDS = frozenset(
    (
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "ain",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren",
        "aren't",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "couldn",
        "couldn't",
        "d",
        "did",
        "didn",
        "didn't",
        "do",
        "does",
        "doesn",
        "doesn't",
        "doing",
        "don",
        "don't",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadn",
        "hadn't",
        "has",
        "hasn",
        "hasn't",
        "have",
        "haven",
        "haven't",
        "having",
        "he",
        "he'd",
        "he'll",
        "her",
        "here",
        "hers",
        "herself",
        "he's",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "i'd",
        "if",
        "i'll",
        "i'm",
        "in",
        "into",
        "is",
        "isn",
        "isn't",
        "it",
        "it'd",
        "it'll",
        "it's",
        "its",
        "itself",
        "i've",
        "just",
        "ll",
        "m",
        "ma",
        "me",
        "mightn",
        "mightn't",
        "more",
        "most",
        "mustn",
        "mustn't",
        "my",
        "myself",
        "needn",
        "needn't",
        "no",
        "nor",
        "not",
        "now",
        "o",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "re",
        "s",
        "same",
        "shan",
        "shan't",
        "she",
        "she'd",
        "she'll",
        "she's",
        "should",
        "shouldn",
        "shouldn't",
        "should've",
        "so",
        "some",
        "such",
        "t",
        "than",
        "that",
        "that'll",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "they'd",
        "they'll",
        "they're",
        "they've",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "ve",
        "very",
        "was",
        "wasn",
        "wasn't",
        "we",
        "we'd",
        "we'll",
        "were",
        "weren",
        "weren't",
        "we're",
        "we've",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "won",
        "won't",
        "wouldn",
        "wouldn't",
        "y",
        "you",
        "you'd",
        "you'll",
        "your",
        "you're",
        "yours",
        "yourself",
        "yourselves",
        "you've",
    )
)

_ALPHABETS = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (
    r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
)
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"

_SPECIAL_CSV_HEADER_RE = re.compile(
    r'^(ProductID|"ProductID"),[ \t]*(Category|"Category"),[ \t]*(Brand|"Brand"),'
    r'[ \t]*(Price|"Price"),[ \t]*(Stock|"Stock")$'
)
_QUOTES_CSV_HEADER_RE = re.compile(
    r'^(StudentID|"StudentID")\t *(Subject|"Subject")\t *(Grade|"Grade")\t *'
    r'(Semester|"Semester")\t *(Score|"Score")$'
)
_SPECIAL_QUOTED_FIELD_RE = re.compile(r'".*[^\d\w\s].*"')

SUPPORTED_IFBENCH_INSTRUCTIONS: frozenset[str] = frozenset(
    (
        "count:keywords_multiple",
        "count:numbers",
        "count:word_count_range",
        "custom:csv_quotes",
        "custom:csv_special_character",
        "custom:reverse_newline",
        "format:line_indent",
        "format:list",
        "format:no_bullets_bullets",
        "format:sub-bullets",
        "format:thesis",
        "ratio:overlap",
        "ratio:sentence_balance",
        "ratio:sentence_type",
        "ratio:sentence_words",
        "ratio:stop_words",
        "repeat:repeat_simple",
        "sentence:increment",
        "sentence:keyword",
        "words:consonants",
        "words:keywords_specific_position",
        "words:last_first",
        "words:no_consecutive",
        "words:paragraph_last_first",
        "words:prime_lengths",
        "words:repeats",
        "words:vowel",
    )
)


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences matching IFBench's upstream regex splitter."""
    work = " " + text + "  "
    work = work.replace("\n", " ")
    work = re.sub(_PREFIXES, r"\1<prd>", work)
    work = re.sub(_WEBSITES, r"<prd>\1", work)
    work = re.sub(_DIGITS + "[.]" + _DIGITS, r"\1<prd>\2", work)
    work = re.sub(
        _MULTIPLE_DOTS,
        lambda match: "<prd>" * len(match.group(0)) + "<stop>",
        work,
    )
    if "Ph.D" in work:
        work = work.replace("Ph.D.", "Ph<prd>D<prd>")
    work = re.sub(r"\s" + _ALPHABETS + "[.] ", r" \1<prd> ", work)
    work = re.sub(_ACRONYMS + " " + _STARTERS, r"\1<stop> \2", work)
    work = re.sub(
        _ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]",
        r"\1<prd>\2<prd>\3<prd>",
        work,
    )
    work = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]", r"\1<prd>\2<prd>", work)
    work = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, r" \1<stop> \2", work)
    work = re.sub(" " + _SUFFIXES + "[.]", r" \1<prd>", work)
    work = re.sub(" " + _ALPHABETS + "[.]", r" \1<prd>", work)
    if "\u201d" in work:
        work = work.replace(".\u201d", "\u201d.")
    if '"' in work:
        work = work.replace('."', '".')
    if "!" in work:
        work = work.replace('!"', '"!')
    if "?" in work:
        work = work.replace('?"', '"?')
    work = work.replace(".", ".<stop>")
    work = work.replace("?", "?<stop>")
    work = work.replace("!", "!<stop>")
    work = work.replace("<prd>", ".")
    sentences = [segment.strip() for segment in work.split("<stop>")]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return sentences


def count_words(text: str) -> int:
    """Count regex word tokens, matching NLTK RegexpTokenizer(r'\\w+')."""
    return len(_WORD_RE.findall(text))


def count_stopwords(text: str) -> int:
    """Count English stop words among regex word tokens."""
    return sum(1 for token in _WORD_RE.findall(text) if token.lower() in _ENGLISH_STOPWORDS)


_TREEBANK_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(can)(not)\b", re.IGNORECASE), r" \1 \2 "),
    (re.compile(r"\b(d')([yY]e)\b"), r" \1 \2 "),
    (re.compile(r"\b(gim)(me)\b", re.IGNORECASE), r" \1 \2 "),
    (re.compile(r"\b(gon)(na)\b", re.IGNORECASE), r" \1 \2 "),
    (re.compile(r"\b(got)(ta)\b", re.IGNORECASE), r" \1 \2 "),
    (re.compile(r"\b(lem)(me)\b", re.IGNORECASE), r" \1 \2 "),
    (re.compile(r"\b(more)('n)\b", re.IGNORECASE), r" \1 \2 "),
    (re.compile(r"\b(wan)(na)\b", re.IGNORECASE), r" \1 \2 "),
    (re.compile(r" ('t)(is)\b", re.IGNORECASE), r" \1 \2 "),
    (re.compile(r" ('t)(was)\b", re.IGNORECASE), r" \1 \2 "),
)


def _treebank_word_tokenize(sentence: str) -> list[str]:
    """Tokenize one sentence matching NLTK's Penn Treebank word tokenizer."""
    text = re.sub(r"^\"", "`` ", sentence)
    text = re.sub(r"(``)", r" \1 ", text)
    text = re.sub(r"([ (\[\{<])(\"|\'{2})", r"\1 `` ", text)
    text = re.sub(r"([:,])([^\d])", r" \1 \2", text)
    text = re.sub(r"([:,])$", r" \1 ", text)
    text = re.sub(r"\.\.\.", " ... ", text)
    text = re.sub(r"[;@#$%&]", r" \g<0> ", text)
    text = re.sub(r"([^\.])(\.)([\]\)}>\"']*)\s*$", r"\1 \2\3 ", text)
    text = re.sub(r"[?!]", r" \g<0> ", text)
    text = re.sub(r"([^'])' ", r"\1 ' ", text)
    text = re.sub(r"[\]\[\(\)\{\}\<\>]", r" \g<0> ", text)
    text = re.sub(r"--", " -- ", text)
    text = f" {text} "
    text = re.sub(r"\"", " '' ", text)
    text = re.sub(r"(\S)('')", r"\1 \2 ", text)
    text = re.sub(r"([^' ])('[sSmMdD]|'[lL][lL]|'[rR][eE]|'[vV][eE]|n't|N'T)(?=\s|$)", r"\1 \2 ", text)
    for pattern, repl in _TREEBANK_CONTRACTIONS:
        text = pattern.sub(repl, text)
    return text.split()


def _as_int(value: JsonValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"IFBench kwarg {label} must be numeric")
    return int(value)


def _as_float(value: JsonValue, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"IFBench kwarg {label} must be numeric")
    return float(value)


def _as_str(value: JsonValue, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"IFBench kwarg {label} must be text")
    return value


def _check_word_count_range(value: str, kwargs: dict[str, JsonValue]) -> bool:
    min_words = _as_int(kwargs.get("min_words"), "min_words")
    max_words = _as_int(kwargs.get("max_words"), "max_words")
    return min_words <= count_words(value) <= max_words


def _check_stop_words(value: str, kwargs: dict[str, JsonValue]) -> bool:
    percentage = _as_float(kwargs.get("percentage"), "percentage")
    num_words = count_words(value)
    if num_words == 0:
        return False
    return (count_stopwords(value) / num_words) * 100.0 <= percentage


def _check_sentence_type(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    sentences = split_into_sentences(value)
    declarative = sum(1 for sentence in sentences if sentence.endswith("."))
    interrogative = sum(1 for sentence in sentences if sentence.endswith("?"))
    return declarative == 2 * interrogative


def _check_sentence_balance(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    sentences = split_into_sentences(value)
    declarative = sum(1 for sentence in sentences if sentence.endswith("."))
    interrogative = sum(1 for sentence in sentences if sentence.endswith("?"))
    exclamatory = sum(1 for sentence in sentences if sentence.endswith("!"))
    return declarative == interrogative == exclamatory


def _check_overlap(value: str, kwargs: dict[str, JsonValue]) -> bool:
    reference_text = _as_str(kwargs.get("reference_text"), "reference_text")
    percentage = _as_float(kwargs.get("percentage"), "percentage")
    ngrams = set(zip(value, value[1:], value[2:], strict=False))
    ref_ngrams = set(zip(reference_text, reference_text[1:], reference_text[2:], strict=False))
    overlap = len(ngrams.intersection(ref_ngrams)) / (len(ngrams) or 1)
    return percentage - 2.0 <= overlap * 100.0 <= percentage + 2.0


def _check_numbers(value: str, kwargs: dict[str, JsonValue]) -> bool:
    expected = _as_int(kwargs.get("N"), "N")
    cleaned = value.translate(_PUNCTUATION_TABLE)
    return len(re.findall(r"\d+", cleaned)) == expected


def _check_vowel(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    paragraphs = value.strip().split("\n")
    if len(paragraphs) != 1:
        return False
    paragraph = paragraphs[0].lower()
    present = {char for char in paragraph if char in _VOWELS}
    return len(present) <= 3


def _check_consonants(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    words = value.lower().strip().split()
    for word in words:
        if not any(word[idx] in _CONSONANTS and word[idx + 1] in _CONSONANTS for idx in range(len(word) - 1)):
            return False
    return True


def _check_prime_lengths(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    cleaned = value.translate(_PUNCTUATION_TABLE)
    return all(len(word) in _PRIMES for word in cleaned.split())


def _check_sentence_words(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    sentences = split_into_sentences(value)
    if len(sentences) != 3:
        return False
    target_len = len(sentences[0].strip())
    return all(len(sentence.strip()) == target_len for sentence in sentences)


def _check_word_repeats(value: str, kwargs: dict[str, JsonValue]) -> bool:
    max_repeats = _as_int(kwargs.get("small_n"), "small_n")
    words = value.lower().translate(_PUNCTUATION_TABLE).split()
    counts = Counter(words)
    return all(count <= max_repeats for count in counts.values())


def _check_sentence_keyword(value: str, kwargs: dict[str, JsonValue]) -> bool:
    keyword = _as_str(kwargs.get("word"), "word")
    position = _as_int(kwargs.get("N"), "N")
    sentences = split_into_sentences(value)
    if position < 1 or len(sentences) < position:
        return False
    return keyword.lower() in sentences[position - 1].lower()


def _check_last_first(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    sentences = split_into_sentences(value)
    if len(sentences) < 2:
        return False
    for idx in range(len(sentences) - 1):
        words1 = sentences[idx].rstrip(_PUNCTUATION_AND_SPACE).split()
        words2 = sentences[idx + 1].lstrip(_PUNCTUATION_AND_SPACE).split()
        if not words1 or not words2:
            return False
        if words1[-1].lower() != words2[0].lower():
            return False
    return True


def _check_paragraph_last_first(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    for raw_paragraph in value.split("\n"):
        paragraph = raw_paragraph.strip().lower()
        if not paragraph:
            continue
        words = paragraph.strip(_PUNCTUATION_AND_SPACE).split()
        if not words:
            continue
        if words[0] != words[-1]:
            return False
    return True


def _check_sentence_increment(value: str, kwargs: dict[str, JsonValue]) -> bool:
    increment = _as_int(kwargs.get("small_n"), "small_n")
    sentences = split_into_sentences(value)
    if len(sentences) < 2:
        return False
    first_words = [word for word in sentences[0].translate(_PUNCTUATION_TABLE).strip().split() if word]
    prev_count = len(first_words)
    for sentence in sentences[1:]:
        words = [word for word in sentence.translate(_PUNCTUATION_TABLE).strip().split() if word]
        if len(words) != prev_count + increment:
            return False
        prev_count = len(words)
    return True


def _check_no_consecutive(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    words = [word for word in value.lower().translate(_PUNCTUATION_TABLE).split() if word]
    return all(words[idx][0] != words[idx + 1][0] for idx in range(len(words) - 1))


def _check_line_indent(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    lines = [line for line in value.split("\n") if line.strip()]
    for idx in range(len(lines) - 1):
        indent_curr = len(lines[idx]) - len(lines[idx].lstrip(" "))
        indent_next = len(lines[idx + 1]) - len(lines[idx + 1].lstrip(" "))
        if indent_next <= indent_curr:
            return False
    return True


def _check_format_list(value: str, kwargs: dict[str, JsonValue]) -> bool:
    sep = _as_str(kwargs.get("sep"), "sep")
    return len(re.findall(re.escape(sep), value)) >= 2


def _check_format_thesis(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    index = value.find("<i>")
    open_len = 3
    if index == -1:
        index = value.find("<em>")
        open_len = 4
        if index == -1:
            return False
    tail = value[index:]
    end_index = tail.find("</i>")
    close_len = 4
    if end_index == -1:
        end_index = tail.find("</em>")
        close_len = 5
        if end_index == -1:
            return False
    thesis = tail[open_len:end_index]
    if not thesis.strip():
        return False
    remainder = tail[end_index + close_len :]
    return bool(remainder.strip())


def _check_sub_bullets(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    bullets = value.split("*")
    return all("-" in bullet for bullet in bullets[1:])


def _check_no_bullets_bullets(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    in_sentences = True
    count_sentences = 0
    count_bullets = 0
    for line in value.split("\n"):
        if line.strip().startswith("*"):
            in_sentences = False
            if count_sentences < 2:
                return False
            count_bullets += 1
        elif in_sentences:
            found = split_into_sentences(line.strip())
            in_sentences = bool(found)
            count_sentences += len(found)
        else:
            return False
    return count_bullets >= 2


def _normalize_ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ASCII", "ignore").decode("ASCII")


def _check_reverse_newline(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    lines = [line.strip(_PUNCTUATION_AND_SPACE) for line in value.split("\n") if line.strip(_PUNCTUATION_AND_SPACE)]
    start_index = next((idx for idx, line in enumerate(lines) if "Zimbabwe" in line), None)
    if start_index is None:
        return False
    target_lines = lines[start_index:]
    if len(target_lines) < 52:
        return False
    normalized = [_normalize_ascii(line) for line in target_lines]
    return normalized == sorted(normalized, reverse=True)


def _check_csv_special_character(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    header = value.split("\n")[0].strip()
    if not _SPECIAL_CSV_HEADER_RE.match(header):
        return False
    escaped = value.replace('"', '"""')
    rows = list(csv.reader(io.StringIO(escaped)))
    if len(rows) != 15:
        return False
    for row in rows[1:]:
        if len(row) != 5:
            return False
        if any(_SPECIAL_QUOTED_FIELD_RE.match(field) for field in row):
            return True
    return False


def _check_csv_quotes(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    header = value.split("\n")[0].strip()
    if not _QUOTES_CSV_HEADER_RE.match(header):
        return False
    escaped = value.replace('"', '"""')
    rows = list(csv.reader(io.StringIO(escaped), delimiter="\t"))
    if len(rows) != 4:
        return False
    for row in rows:
        if len(row) != 5:
            return False
        if not all(field.strip() and field.strip()[0] == '"' and field.strip()[-1] == '"' for field in row):
            return False
    return True


def _check_keywords_multiple(value: str, kwargs: dict[str, JsonValue]) -> bool:
    lowered = value.lower()
    expected_pairs = (
        ("keyword1", 1),
        ("keyword2", 2),
        ("keyword3", 3),
        ("keyword4", 5),
        ("keyword5", 7),
    )
    for key, target_count in expected_pairs:
        keyword = _as_str(kwargs.get(key), key).strip().lower()
        if lowered.count(keyword) != target_count:
            return False
    return True


def _check_keywords_specific_position(value: str, kwargs: dict[str, JsonValue]) -> bool:
    keyword = _as_str(kwargs.get("keyword"), "keyword").strip()
    sentence_idx = _as_int(kwargs.get("n"), "n")
    word_idx = _as_int(kwargs.get("m"), "m")
    sentences = split_into_sentences(value)
    if sentence_idx < 1 or len(sentences) < sentence_idx:
        return False
    words = _treebank_word_tokenize(sentences[sentence_idx - 1])
    if word_idx < 1 or len(words) < word_idx:
        return False
    return words[word_idx - 1] == keyword


def _check_repeat_simple(value: str, _kwargs: dict[str, JsonValue]) -> bool:
    return value.strip().lower() == _REPEAT_SIMPLE_TARGET.lower()


def check_ifbench_instruction(
    instruction_id: str,
    response: str,
    raw_kwargs: dict[str, JsonValue],
) -> bool:
    """Evaluate one IFBench instruction against a single candidate response string."""
    kwargs: dict[str, JsonValue] = {key: value for key, value in raw_kwargs.items() if value is not None}
    match instruction_id:
        case "count:word_count_range":
            return _check_word_count_range(response, kwargs)
        case "ratio:stop_words":
            return _check_stop_words(response, kwargs)
        case "ratio:sentence_type":
            return _check_sentence_type(response, kwargs)
        case "ratio:sentence_balance":
            return _check_sentence_balance(response, kwargs)
        case "ratio:overlap":
            return _check_overlap(response, kwargs)
        case "count:numbers":
            return _check_numbers(response, kwargs)
        case "words:vowel":
            return _check_vowel(response, kwargs)
        case "words:consonants":
            return _check_consonants(response, kwargs)
        case "words:prime_lengths":
            return _check_prime_lengths(response, kwargs)
        case "ratio:sentence_words":
            return _check_sentence_words(response, kwargs)
        case "words:repeats":
            return _check_word_repeats(response, kwargs)
        case "sentence:keyword":
            return _check_sentence_keyword(response, kwargs)
        case "words:last_first":
            return _check_last_first(response, kwargs)
        case "words:paragraph_last_first":
            return _check_paragraph_last_first(response, kwargs)
        case "sentence:increment":
            return _check_sentence_increment(response, kwargs)
        case "words:no_consecutive":
            return _check_no_consecutive(response, kwargs)
        case "format:line_indent":
            return _check_line_indent(response, kwargs)
        case "format:list":
            return _check_format_list(response, kwargs)
        case "format:thesis":
            return _check_format_thesis(response, kwargs)
        case "format:sub-bullets":
            return _check_sub_bullets(response, kwargs)
        case "format:no_bullets_bullets":
            return _check_no_bullets_bullets(response, kwargs)
        case "custom:reverse_newline":
            return _check_reverse_newline(response, kwargs)
        case "custom:csv_special_character":
            return _check_csv_special_character(response, kwargs)
        case "custom:csv_quotes":
            return _check_csv_quotes(response, kwargs)
        case "count:keywords_multiple":
            return _check_keywords_multiple(response, kwargs)
        case "words:keywords_specific_position":
            return _check_keywords_specific_position(response, kwargs)
        case "repeat:repeat_simple":
            return _check_repeat_simple(response, kwargs)
        case _:
            raise ValueError(f"unsupported IFBench instruction id: {instruction_id}")


def _loose_variants(response: str) -> tuple[str, ...]:
    lines = response.split("\n")
    remove_first = "\n".join(lines[1:]).strip()
    remove_last = "\n".join(lines[:-1]).strip()
    remove_both = "\n".join(lines[1:-1]).strip()
    stripped = response.replace("*", "")
    return (
        response,
        stripped,
        remove_first,
        remove_last,
        remove_both,
        remove_first.replace("*", ""),
        remove_last.replace("*", ""),
        remove_both.replace("*", ""),
    )


def grade_ifbench_response(
    task: IfbenchTask,
    response_text: str,
    *,
    repeat_index: int = 0,
    mode: IfbenchMode = "loose",
) -> IfbenchGrade:
    """Grade one IFBench attempt across all instructions in the task."""
    attempt_id = f"ifbench:{task.id_aa}:r{repeat_index}"
    candidates = _loose_variants(response_text) if mode == "loose" else (response_text,)
    outcomes: list[IfbenchInstructionOutcome] = []
    for instruction_id, raw_kwargs in zip(task.instruction_id_list, task.kwargs, strict=True):
        followed = any(
            candidate.strip() and check_ifbench_instruction(instruction_id, candidate, raw_kwargs)
            for candidate in candidates
        )
        outcomes.append(IfbenchInstructionOutcome(instruction_id=instruction_id, followed=followed))
    follow_all = bool(outcomes) and all(outcome.followed for outcome in outcomes)
    return IfbenchGrade(
        attempt_id=attempt_id,
        id_aa=task.id_aa,
        repeat_index=repeat_index,
        follow_all_instructions=follow_all,
        outcomes=tuple(outcomes),
        score=1.0 if follow_all else 0.0,
    )
