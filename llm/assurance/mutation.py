"""LeCov's five mutation operators (EDA + punctuation insertion)."""
from __future__ import annotations

import random

PUNCT = [".", ";", "?", ":", "!", ","]
STOP = set("a an the of to in on at for by with and or but is are was were be been do does did "
           "what which who whom whose when where why how i you he she it we they this that these those".split())

_wordnet = None


def _wn():
    global _wordnet
    if _wordnet is None:
        try:
            from nltk.corpus import wordnet
            wordnet.synsets("test")
            _wordnet = wordnet
        except Exception:  # pragma: no cover - depends on nltk data being installed
            _wordnet = False
    return _wordnet


def synonyms(word: str) -> list[str]:
    wn = _wn()
    if not wn:
        return []
    out = []
    for s in wn.synsets(word):
        for lemma in s.lemmas():
            w = lemma.name().replace("_", " ")
            if w.lower() != word.lower() and w not in out:
                out.append(w)
    return out


def synonym_replacement(words, rng, n=1):
    words = words[:]
    cands = [i for i, w in enumerate(words) if w.lower() not in STOP and synonyms(w)]
    rng.shuffle(cands)
    for i in cands[:n]:
        words[i] = rng.choice(synonyms(words[i]))
    return words


def random_deletion(words, rng, p=0.1):
    if len(words) <= 1:
        return words
    kept = [w for w in words if rng.random() > p]
    return kept or [rng.choice(words)]


def random_insertion(words, rng, n=1):
    words = words[:]
    for _ in range(n):
        cands = [w for w in words if w.lower() not in STOP and synonyms(w)]
        if not cands:
            break
        words.insert(rng.randrange(len(words) + 1), rng.choice(synonyms(rng.choice(cands))))
    return words


def random_swap(words, rng, n=1):
    words = words[:]
    if len(words) < 2:
        return words
    for _ in range(n):
        i, j = rng.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    return words


def punctuation_insertion(words, rng):
    words = words[:]
    n = rng.randint(1, max(1, len(words) // 3))
    for _ in range(n):
        words.insert(rng.randrange(len(words) + 1), rng.choice(PUNCT))
    return words


OPS = {
    "synonym_replacement": synonym_replacement,
    "random_deletion": random_deletion,
    "random_insertion": random_insertion,
    "random_swap": random_swap,
    "punctuation_insertion": punctuation_insertion,
}


def mutate_text(text: str, rng: random.Random, op: str | None = None) -> tuple[str, str]:
    """Apply one operator. Synonym-based operators fall back to swap if WordNet is unavailable
    or the sentence has no replaceable word, so a mutant always differs from its parent."""
    words = text.split()
    op = op or rng.choice(list(OPS))
    new = OPS[op](words, rng)
    if new == words:
        op, new = "random_swap", random_swap(words, rng)
    if new == words:
        op, new = "punctuation_insertion", punctuation_insertion(words, rng)
    return " ".join(new), op


def mutate_case(case: dict, rng: random.Random, new_id: str, op: str | None = None) -> dict:
    text, used = mutate_text(case["text"], rng, op)
    child = dict(case)
    child.update(id=new_id, text=text, mutations=list(case.get("mutations", [])) + [used])
    return child


def seed_queue_mutation(seeds: list[dict], n_tests: int, rng: random.Random, prefix: str) -> list[dict]:
    """LeCov RQ1: grow a test set from seeds by repeatedly mutating a random queue member."""
    queue = list(seeds)
    out = []
    while len(out) < n_tests:
        parent = rng.choice(queue)
        child = mutate_case(parent, rng, f"{prefix}-{len(out)}")
        queue.append(child)
        out.append(child)
    return out
