from scripts.check_printed_head_pages import product_page


def test_deferral_and_abstention_precede_sense_access():
    def unexpected_lookup(word):
        raise AssertionError(f"Unexpected WordNet lookup of {word}")

    protected = {"panelhead"}
    for status, base, affix, expected in [
        ("ok", "panelhead", "-s", "deferred_protected_base"),
        ("abstain", None, None, "abstain"),
    ]:
        prediction = dict(head="other", base=base, affix=affix, status=status)
        assert product_page(prediction, protected, unexpected_lookup) == (
            expected,
            None,
            None,
            None,
        )
