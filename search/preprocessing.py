"""
Text Preprocessing module for Information Retrieval.
Implements lowercase conversion, Unicode normalization, technical term preservation,
smart tokenization, stopword removal, and pure-Python Porter Stemming.
"""

import re
import unicodedata
from typing import List, Set, Optional

# Predefined standard list of common English stopwords
ENGLISH_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "used", "using",
    "very", "was", "wasn't", "we", "were", "weren't", "what", "when", "where",
    "which", "while", "who", "whom", "why", "with", "would", "you", "your", "yours",
    "yourself", "yourselves"
}

# Regex to identify compound technical terms, protocols, versions, and programming languages
TECH_TOKEN_REGEX = re.compile(
    r'\b[a-zA-Z]\+\+|\b[a-zA-Z]\#|\.net\b|\b[a-zA-Z0-9]+(?:/[a-zA-Z0-9]+)+\b|\bv?[0-9]+(?:\.[0-9]+)+\b|\b[a-zA-Z0-9]+(?:\.[a-zA-Z]+)+\b',
    re.IGNORECASE
)

# Common technical terms protected from stemming
PROTECTED_TERMS: Set[str] = {
    "c++", "c#", ".net", "f#", "tcp/ip", "udp/ip", "http/2", "http/1.1", "ipv4", "ipv6",
    "i/o", "os/2", "ci/cd", "node.js", "vue.js", "react.js", "sql", "nosql", "html5", "css3"
}


class PorterStemmer:
    """
    Standard implementation of Martin Porter's suffix stripping algorithm (1980).
    Pure-Python, zero-dependency, local and offline-ready.
    Ref: 'An algorithm for suffix stripping', Program 14(3):130-137.
    """

    def __init__(self):
        self.b = ""
        self.k = 0
        self.k0 = 0
        self.j = 0

    def _cons(self, i: int) -> bool:
        """True if b[i] is a consonant."""
        ch = self.b[i]
        if ch in "aeiou":
            return False
        if ch == 'y':
            if i == self.k0:
                return True
            else:
                return not self._cons(i - 1)
        return True

    def _m(self) -> int:
        """Measure of word: number of consonant sequences between vowels."""
        n = 0
        i = self.k0
        while True:
            if i > self.j:
                return n
            if not self._cons(i):
                break
            i += 1
        i += 1
        while True:
            while True:
                if i > self.j:
                    return n
                if self._cons(i):
                    break
                i += 1
            i += 1
            n += 1
            while True:
                if i > self.j:
                    return n
                if not self._cons(i):
                    break
                i += 1
            i += 1

    def _vowelinstem(self) -> bool:
        """True if k0...j contains a vowel."""
        for i in range(self.k0, self.j + 1):
            if not self._cons(i):
                return True
        return False

    def _doublec(self, i: int) -> bool:
        """True if b[i], b[i-1] are double consonants."""
        if i < self.k0 + 1:
            return False
        if self.b[i] != self.b[i - 1]:
            return False
        return self._cons(i)

    def _cvc(self, i: int) -> bool:
        """True if i-2, i-1, i has form C-V-C and second C is not w, x, or y."""
        if i < self.k0 + 2 or not self._cons(i) or self._cons(i - 1) or not self._cons(i - 2):
            return False
        ch = self.b[i]
        if ch in "wxy":
            return False
        return True

    def _ends(self, s: str) -> bool:
        """True if k0...k ends with string s."""
        length = len(s)
        o = self.k - length + 1
        if o < self.k0:
            return False
        if self.b[o:self.k + 1] != s:
            return False
        self.j = self.k - length
        return True

    def _setto(self, s: str) -> None:
        """Set (j+1)...k to string s, and adjust k."""
        length = len(s)
        o = self.j + 1
        self.b = self.b[:o] + s + self.b[o + length:]
        self.k = self.j + length

    def _r(self, s: str) -> None:
        if self._m() > 0:
            self._setto(s)

    def _step1ab(self) -> None:
        if self.b[self.k] == 's':
            if self._ends("sses"):
                self.k -= 2
            elif self._ends("ies"):
                self._setto("i")
            elif self.b[self.k - 1] != 's':
                self.k -= 1

        if self._ends("eed"):
            if self._m() > 0:
                self.k -= 1
        elif (self._ends("ed") or self._ends("ing")) and self._vowelinstem():
            self.k = self.j
            if self._ends("at"):
                self._setto("ate")
            elif self._ends("bl"):
                self._setto("ble")
            elif self._ends("iz"):
                self._setto("ize")
            elif self._doublec(self.k):
                self.k -= 1
                ch = self.b[self.k]
                if ch in "lsz":
                    self.k += 1
            elif self._m() == 1 and self._cvc(self.k):
                self._setto("e")

    def _step1c(self) -> None:
        if self._ends("y") and self._vowelinstem():
            self.b = self.b[:self.k] + 'i' + self.b[self.k + 1:]

    def _step2(self) -> None:
        ch = self.b[self.k - 1] if self.k > self.k0 else ''
        if ch == 'a':
            if self._ends("ational"): self._r("ate")
            elif self._ends("tional"): self._r("tion")
        elif ch == 'c':
            if self._ends("enci"): self._r("ence")
            elif self._ends("anci"): self._r("ance")
        elif ch == 'e':
            if self._ends("izer"): self._r("ize")
        elif ch == 'l':
            if self._ends("bli"): self._r("ble")
            elif self._ends("alli"): self._r("al")
            elif self._ends("entli"): self._r("ent")
            elif self._ends("eli"): self._r("e")
            elif self._ends("ousli"): self._r("ous")
        elif ch == 'o':
            if self._ends("ization"): self._r("ize")
            elif self._ends("ation"): self._r("ate")
            elif self._ends("ator"): self._r("ate")
        elif ch == 's':
            if self._ends("alism"): self._r("al")
            elif self._ends("iveness"): self._r("ive")
            elif self._ends("fulness"): self._r("ful")
            elif self._ends("ousness"): self._r("ous")
        elif ch == 't':
            if self._ends("aliti"): self._r("al")
            elif self._ends("iviti"): self._r("ive")
            elif self._ends("biliti"): self._r("ble")
        elif ch == 'g':
            if self._ends("logi"): self._r("log")

    def _step3(self) -> None:
        ch = self.b[self.k]
        if ch == 'e':
            if self._ends("icate"): self._r("ic")
            elif self._ends("ative"): self._r("")
            elif self._ends("alize"): self._r("al")
        elif ch == 'i':
            if self._ends("iciti"): self._r("ic")
        elif ch == 'l':
            if self._ends("ical"): self._r("ic")
            elif self._ends("ful"): self._r("")
        elif ch == 's':
            if self._ends("ness"): self._r("")

    def _step4(self) -> None:
        ch = self.b[self.k - 1] if self.k > self.k0 else ''
        if ch == 'a':
            if self._ends("al"): pass
            else: return
        elif ch == 'c':
            if self._ends("ance") or self._ends("ence"): pass
            else: return
        elif ch == 'e':
            if self._ends("er"): pass
            else: return
        elif ch == 'i':
            if self._ends("ic"): pass
            else: return
        elif ch == 'l':
            if self._ends("able") or self._ends("ible"): pass
            else: return
        elif ch == 'n':
            if self._ends("ant") or self._ends("ement") or self._ends("ment") or self._ends("ent"): pass
            else: return
        elif ch == 'o':
            if self._ends("ion") and self.j >= self.k0 and self.b[self.j] in "st": pass
            elif self._ends("ou"): pass
            else: return
        elif ch == 's':
            if self._ends("ism"): pass
            else: return
        elif ch == 't':
            if self._ends("ate") or self._ends("iti"): pass
            else: return
        elif ch == 'u':
            if self._ends("ous"): pass
            else: return
        elif ch == 'v':
            if self._ends("ive"): pass
            else: return
        elif ch == 'z':
            if self._ends("ize"): pass
            else: return
        else:
            return
        if self._m() > 1:
            self.k = self.j

    def _step5(self) -> None:
        self.j = self.k
        if self.b[self.k] == 'e':
            a = self._m()
            if a > 1 or (a == 1 and not self._cvc(self.k - 1)):
                self.k -= 1
        if self.b[self.k] == 'l' and self._doublec(self.k) and self._m() > 1:
            self.k -= 1

    def stem(self, word: str) -> str:
        """Apply Porter Stemmer rules to a single word."""
        word = word.lower().strip()
        if len(word) <= 2:
            return word
        # Protect known technical terms, programming languages, and terms with symbols
        if word in PROTECTED_TERMS or any(c in word for c in "+#/."):
            return word
        # Protect terms containing numbers/versions
        if any(c.isdigit() for c in word):
            return word
        # Protect non-ASCII or non-alphabetic words
        if not word.isascii() or not word.isalpha():
            return word

        self.b = word
        self.k = len(word) - 1
        self.k0 = 0
        self._step1ab()
        self._step1c()
        self._step2()
        self._step3()
        self._step4()
        self._step5()
        return self.b[:self.k + 1]


_stemmer = PorterStemmer()


def porter_stem(word: str) -> str:
    """
    Stem a single word using Martin Porter's algorithm.
    Protects technical terms, numbers, and version strings from stemming.
    """
    if not word:
        return ""
    return _stemmer.stem(word)


# Backward-compatible alias
stem_word = porter_stem


def stem_tokens(tokens: List[str]) -> List[str]:
    """Apply Porter Stemming to an iterable list of tokens."""
    return [porter_stem(t) for t in tokens if t]


def to_lowercase(text: str) -> str:
    """Convert input text to lowercase."""
    if not text:
        return ""
    return text.lower()


def remove_punctuation_and_special(text: str, preserve_tech: bool = True) -> str:
    """
    Remove punctuation and non-alphanumeric characters, replacing them with whitespace.
    
    When preserve_tech is True, preserves:
    - Technical expressions (C++, C#, .NET, TCP/IP, HTTP/2, v2.0, node.js)
    - Unicode letters and accented characters (NFKC normalized)
    - Meaningful mathematical symbols (∑, ≠, ≤, ≥, ±, √, ², ³, α, β, π)
    """
    if not text:
        return ""

    # Normalize Unicode characters (NFKC decomposes ligatures like fi -> fi, normalizes width)
    normalized = unicodedata.normalize('NFKC', text)

    if not preserve_tech:
        return re.sub(r"[^a-zA-Z0-9\s]", " ", normalized)

    # Protect technical terms with unique placeholders
    placeholders = {}
    def placeholder_repl(m):
        key = f"__TP_{len(placeholders)}__"
        placeholders[key] = m.group(0)
        return key

    temp_text = TECH_TOKEN_REGEX.sub(placeholder_repl, normalized)

    # Separate underscores adjacent to mathematical operators or LaTeX delimiters
    # E.g., '∑_{i=1}^n' -> separates '_' so '∑' and 'x_i' are preserved without '∑_' merging
    temp_text = re.sub(r'([∑∏∫≠≤≥±√²³\+\-\*/=<>~^])_+', r'\1 ', temp_text)
    temp_text = re.sub(r'_+([∑∏∫≠≤≥±√²³\+\-\*/=<>~^])', r' \1', temp_text)
    temp_text = re.sub(r'_+([{}()\[\]])', r' \1', temp_text)
    temp_text = re.sub(r'([{}()\[\]])_+', r'\1 ', temp_text)

    # Strip unwanted punctuation while keeping Unicode words (\w), whitespace, placeholders,
    # Greek letters, and key mathematical operators
    cleaned = re.sub(r"[^\w\s∑∏∫≠≤≥±√²³]", " ", temp_text)

    # Restore technical terms
    for key, val in placeholders.items():
        cleaned = cleaned.replace(key, val)

    return cleaned


def tokenize(text: str) -> List[str]:
    """
    Tokenize text into a list of word tokens.
    Splits on whitespace and discards empty strings.
    """
    if not text:
        return []
    return [word for word in text.split() if word]


def remove_stopwords(tokens: List[str], stopwords: Set[str] = ENGLISH_STOPWORDS) -> List[str]:
    """
    Filter out common stopwords from a list of tokens.
    """
    if not tokens:
        return []
    return [token for token in tokens if token.lower() not in stopwords]


def preprocess_text(text: str, stem: bool = False) -> List[str]:
    """
    Complete text preprocessing pipeline:
    1. Unicode NFKC normalization and lowercase conversion
    2. Punctuation and special character removal (protecting technical terms and math symbols)
    3. Tokenization into individual terms
    4. Sub-part expansion for compound slash terms (e.g. 'tcp/ip' -> also includes 'tcp', 'ip')
    5. Stopword filtering
    6. Optional Porter Stemming (when stem=True)
    
    Returns:
        List of cleaned tokens.
    """
    if not text:
        return []

    lowered = to_lowercase(text)
    clean_text = remove_punctuation_and_special(lowered, preserve_tech=True)
    tokens = tokenize(clean_text)

    # Compound sub-token expansion: e.g. 'tcp/ip' -> emits 'tcp/ip', 'tcp', 'ip'
    expanded_tokens: List[str] = []
    for t in tokens:
        expanded_tokens.append(t)
        if '/' in t:
            parts = [p.strip() for p in t.split('/') if p.strip()]
            for p in parts:
                if p not in expanded_tokens:
                    expanded_tokens.append(p)

    clean_tokens = remove_stopwords(expanded_tokens)

    if stem:
        return stem_tokens(clean_tokens)

    return clean_tokens


def preprocess_and_stem(text: str) -> List[str]:
    """
    Convenience wrapper that runs complete preprocessing pipeline with Porter Stemming enabled.
    """
    return preprocess_text(text, stem=True)
