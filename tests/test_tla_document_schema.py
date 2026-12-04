from collections import Counter, defaultdict

from scripts.audit_tla_document_schema import (
    count_sentence,
    hierarchy,
    identify,
    order_status,
    signs,
)


def test_native_signs_and_independent_orders():
    lookup = signs()
    assert identify("-Aa1", lookup) == identify("AA001", lookup) == 0x1340D
    assert identify("A5a", lookup) == 0x13005
    assert identify("A1*B1", lookup) is None
    assert identify("--A1", lookup) is None
    assert order_status([2, 5]) == "increasing"
    assert order_status([1, 1]) == "duplicate_or_decreasing"
    assert order_status([0, None]) == "missing_or_noninteger"

    def word(code, order):
        return dict(
            eClass="BTSWord",
            lKey="lex",
            graphics=[dict(eClass="BTSGraphic", code=code, innerSentenceOrder=order)],
        )

    def sentence(items):
        return dict(
            _id="s",
            sentenceItems=items,
            translation={"translations": [dict(value="Beleg", lang="de")]},
        )

    def count(items):
        counts = Counter()
        count_sentence(
            sentence(items),
            lookup,
            counts,
            defaultdict(Counter),
            defaultdict(Counter),
            defaultdict(list),
        )
        return counts

    a, b = word("A1", 2), word("B1", 1)
    assert count([a, b])["de/direct/wordwise_increasing_only"] == 1
    assert count([b, dict(eClass="BTSMarker"), a])["de/markers/increasing"] == 1
    assert not count([dict(eClass="BTSSubtext", sentenceItems=[a]), b])
    assert not count([word("A1:B1", 1)])


def test_multiple_parents_without_root_guess():
    def node(cls, *parents):
        return dict(
            parents=parents,
            type="Caption" if cls == "BTSTCObject" else None,
            **{"class": cls},
        )

    nodes = dict(
        a=node("BTSText", "b"),
        b=node("BTSText", "o", "p"),
        c=node("BTSText", "o", "missing"),
        o=node("BTSTCObject"),
        p=node("BTSTCObject"),
    )
    result = hierarchy(nodes, {"a", "b", "c"})["counts"]
    assert result["texts_with_resolved_object"] == 3
    assert result["texts_with_multiple_nearest_objects"] == 2
    assert result["nearest_objects_grouping_multiple_texts"] == 2
    assert result["texts_at_least_one_unresolved_parent"] == 1
