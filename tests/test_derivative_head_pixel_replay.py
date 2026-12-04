import pytest

from ilm import derivative_ink as ink
from scripts.replay_derivative_head_pixels import cells, joint_reply, learn_evidence


@pytest.mark.parametrize("fit_head,other_head,base,target,affix,remove,add,key,orientation", [
    ("happiness", "silliness", "happy", "silly", "-ness", "iness", "y", "ness", "suffix"),
    ("untrue", "unkind", "true", "kind", "un-", "nu", "", "nu", "prefix"),
])
def test_edits_use_the_recipient_stem_and_fit_witness_cells(
        fit_head, other_head, base, target, affix, remove, add, key, orientation):
    row = dict(head=fit_head, base=base, affix=affix, group="A")
    witness = ink.source(fit_head, base, affix, "example")
    tiles = [cells(witness, i) for i in range(3)]
    support = learn_evidence([row, row])
    trace = dict(affix=affix, orientation=orientation, remove=remove, add=add,
                 family_support=1, global_family_support=1, key=key, key_length=len(key))
    decision = dict(base=target, affix=affix, rule=trace)
    source = cells(ink.answer(other_head), 0)
    result = joint_reply(source, decision, row, tiles, support)
    assert result == dict(base=ink.answer(target), affix=ink.answer(affix))
    trace["family_support"] = 2
    with pytest.raises(ValueError, match="family support"):
        joint_reply(source, decision, row, tiles, support)
