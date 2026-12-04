"""Match two pictured definitions to two pictured word-family pages by joint likelihood."""

import argparse
import json
from pathlib import Path

from ilm import definition_count as language
from scripts.train_definition_count import FIT


def word_evidence(model, pages, words, expected_source):
    roles = [language.Roles(page, model.mode) for page in pages]
    states = [language.START, language.START]
    evidence = []
    for word in (*words, None):
        costs = [-model.score_word(role, state, word) for role, state in zip(roles, states)]
        evidence.append(dict(word=language.spelling(word) if word is not None else None,
                             bits_by_source=costs,
                             input_order_advantage_bits=costs[1-expected_source] - costs[expected_source]))
        if word is not None:
            states = [role.advance(state, word, model.vocabulary) for role, state in zip(roles, states)]
    return evidence


def match(model, sources, definitions, *, explain=False):
    if len(sources)!=2 or len(definitions)!=2:
        raise ValueError("Supply two source PNGs and two definition PNGs")
    pages = [language.Page.read(raw) for raw in sources]
    candidates = [language.target_words(raw) for raw in definitions]
    losses = [[model.score(page, words) for words in candidates] for page in pages]
    advantage = losses[0][1]+losses[1][0]-losses[0][0]-losses[1][1]
    if abs(advantage)<=1e-9:
        order = None
    else:
        order = [1,2] if advantage>0 else [2,1]
    result = dict(definition_number_for_each_source=order, input_order_advantage_bits=advantage,
                  bits_by_source_and_definition=losses, tie_tolerance_bits=1e-9)
    if explain:
        result["word_scores_by_definition"] = [
            word_evidence(model, pages, words, i) for i, words in enumerate(candidates)
        ]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",nargs=2,required=True,type=Path)
    p.add_argument("--definitions",nargs=2,required=True,type=Path)
    p.add_argument("--mode",choices=language.MODES,default="ordered")
    p.add_argument("--explain", action="store_true", help="Include both sources' scores for each word and EOS")
    args=p.parse_args()
    result=match(language.Model.load(FIT,args.mode),[p.read_bytes() for p in args.sources],
                 [p.read_bytes() for p in args.definitions], explain=args.explain)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
