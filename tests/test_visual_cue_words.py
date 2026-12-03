from scripts.audit_visual_cue_words import matches, words


def test_exact_native_runs_case_punctuation_and_cap():
    alpha = set("abcABC")
    own = words(tuple("ab,c-Ab"), alpha)[0]
    mate = words(tuple("abc/c"), alpha)[0]
    assert own == {tuple("ab"), ("c",), tuple("Ab")}
    for out, stop, present, capped in [
        ("abc", "eos", False, False),
        ("ab", "cap", False, True),
        ("ab,ab", "cap", True, False),
        ("AB", "eos", False, False),
        ("ab", "eos", True, False),
    ]:
        m = matches(tuple("ab"), tuple(out), stop, own, mate, alpha)
        assert m == dict(own=True, mate=False, emitted=present, unwitnessed_cap=capped)
    assert matches(("c",), (), "eos", own, mate, alpha) == dict(
        own=True, mate=True, emitted=False, unwitnessed_cap=False
    )
