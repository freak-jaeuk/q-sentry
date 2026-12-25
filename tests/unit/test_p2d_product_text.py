"""The product names its design decisions by their keys (P2D-xx, P2R-xx), never by the identifiers
of the development work that implemented them: work-package names, numbers of the interface
agreements between work packages, review item numbers, tree names or check-step markers.

Scanned: the comments and string literals of src/** (tokenized, so identifiers are not text), and
the whole text of configs/*, tools/*, docs/**/*.md and README.md. Tests are not scanned.
"""

import io
import re
import tokenize
import unittest

from tests import ROOT

PATTERNS = {
    "interface agreement document": re.compile(r"\bcontracts?\.md\b"),
    "interface agreement number": re.compile(r"\bcontracts?\s+P\d\d\b|(?<![-\w])P(?:0[1-9]|1\d|2[0-4])\b"),
    "work package": re.compile(r"\blanes?\s+[A-Z][A-Za-z0-9]*\b|\b(?:between|every|other|several)\s+lanes?\b"),
    "tree name": re.compile(r"\bbase[01]\b"),
    "review item": re.compile(r"\breview\s*(?:#\d|N\d|NB\d|[A-Z]-R\d)|\b[A-Z]-R\d-[NB]\d|\bNB\d\b"),
    "integration test id": re.compile(r"\bIT-\d\b"),
    "amendment id": re.compile(r"\bamendment\s+A\d\b"),
    "work round": re.compile(r"\bP2D round\b|\bfix round\b"),
    "check-step marker": re.compile(r"P2D-VERIFY"),
}


def python_texts(path):
    src = path.read_text(encoding="utf-8")
    kinds = {tokenize.COMMENT, tokenize.STRING}
    if hasattr(tokenize, "FSTRING_MIDDLE"):
        kinds.add(tokenize.FSTRING_MIDDLE)
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in kinds:
            yield tok.start[0], tok.string


def plain_texts(path):
    yield 1, path.read_text(encoding="utf-8")


def sources():
    for path in sorted((ROOT / "src").rglob("*.py")):
        yield path, python_texts
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md")),
                 *sorted(p for p in (ROOT / "configs").iterdir() if p.is_file()),
                 *sorted(p for p in (ROOT / "tools").iterdir() if p.is_file())]:
        yield path, plain_texts


class ProductTextTests(unittest.TestCase):
    def test_no_work_identifiers_in_code_comments_configs_or_documents(self):
        found = []
        scanned = 0
        for path, texts in sources():
            scanned += 1
            for line, text in texts(path):
                for what, pattern in PATTERNS.items():
                    for m in pattern.finditer(text):
                        at = line + text.count("\n", 0, m.start())
                        found.append(f"{path.relative_to(ROOT)}:{at}: {what}: {m.group(0)!r}")
        self.assertGreater(scanned, 50)
        self.assertEqual(found, [])

    def test_the_patterns_find_what_they_name(self):
        for text in ("see contracts.md", "(P2D-13, P14)", "contract P02", "shared between lanes",
                     "lane V", "on base1", "review #1", "review N3", "V-R1-N7", "IT-1", "amendment A1",
                     "P2D round", "the fix round", "<!-- P2D-VERIFY: x -->"):
            with self.subTest(text=text):
                self.assertTrue(any(p.search(text) for p in PATTERNS.values()))
        for text in ("P2D-13", "P2R-42", "K13", "self._lanes", "p95", "P2 review fixes", "MUST-04 AC2"):
            with self.subTest(text=text):
                self.assertFalse(any(p.search(text) for p in PATTERNS.values()))


if __name__ == "__main__":
    unittest.main()
