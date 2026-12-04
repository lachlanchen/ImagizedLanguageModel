"""Private component meanings anchored in original derivative FIT families."""

import gzip
import json
import re

from scripts.etym import affix_definition_data as data

PUBLIC = data.PUBLIC.with_name("derivative_book_affixes")
PRIVATE = data.PRIVATE.with_name("derivative_book_affixes")
RECEIPT = PUBLIC / "coverage.json"
BANK = PRIVATE / "dictionary.json.gz"


def signed(form, kind):
    """Use only an explicit English prefix/suffix role and compatible notation."""
    if kind == "prefix" and re.fullmatch("[a-z]+-?", form):
        return form.rstrip("-") + "-"
    if kind == "suffix" and re.fullmatch("-?[a-z]+", form):
        return "-" + form.lstrip("-")
    return None


class Dictionary:
    def __init__(self, bank):
        self._senses = bank["senses"]
        self._bases = frozenset(bank["bases"])

    def _records(self, key, base, fit_groups, language):
        if language not in {"english", "any"}:
            raise ValueError("language must be 'english' or 'any'")
        groups = None if fit_groups is None else frozenset(fit_groups)
        for record in self._senses:
            if key is not None and record["affix"] != key:
                continue
            if not record["verified_component"] or (
                language == "english" and not record["english_cue"]
            ):
                continue
            paths = []
            for path in record["paths"]:
                if base is not None and path["term"] != base:
                    continue
                anchors = (
                    path["fit"]
                    if base is None
                    else [a for a in path["fit"] if "base" in a["roles"]]
                )
                if groups is not None:
                    anchors = [a for a in anchors if a["group"] in groups]
                if anchors:
                    paths.append(dict(path, fit=anchors))
            if paths:
                cue = {
                    k: v
                    for k, v in record.items()
                    if k not in {"paths", "matches", "graph_wording"}
                }
                yield dict(cue, paths=paths)

    def lookup(self, signed_affix, *, fit_groups=None, language="english"):
        """Exact signed key. No normalization, translation, or fallthrough to a word."""
        if not isinstance(signed_affix, str) or not re.fullmatch(
            r"[a-z]+-|-[a-z]+", signed_affix
        ):
            return ()
        return tuple(self._records(signed_affix, None, fit_groups, language))

    def for_base(self, base, *, fit_groups=None, language="english"):
        """Meanings of attested affix components on this exact FIT base term."""
        if base not in self._bases:
            return ()
        return tuple(self._records(None, base, fit_groups, language))


def load(expected_receipt=None):
    receipt = (
        json.loads(RECEIPT.read_bytes())
        if expected_receipt is None
        else data.read(RECEIPT, expected_receipt)
    )
    data.check(
        data.sha(BANK) == receipt["private_bank_sha256"], "Private dictionary differs"
    )
    with gzip.open(BANK, "rt", encoding="utf-8") as f:
        return Dictionary(json.load(f))
