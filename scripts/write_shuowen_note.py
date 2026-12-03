"""Write a commentary image for one clause of a retained Shuowen headword."""

import argparse
from pathlib import Path

from ilm.visual_lm.duan_page import pack_reply
from scripts.etym.prepare_duan_commentary import load_palette
from scripts.etym.prepare_duan_copy_fields import field_for_headword
from scripts.read_shuowen_note import entry_for
from scripts.write_duan_program import restore, write


def source_images(headword, clause, entry_id=None):
    entry = entry_for(headword, entry_id)
    count = len(entry["clauses"])
    if not 1 <= clause <= count:
        raise ValueError(f"{entry['id']} has {count} clauses. Choose a number from 1 to {count}.")
    lemma = pack_reply(entry["clauses"][clause - 1], load_palette())
    field, status = field_for_headword(headword)
    return entry["id"], lemma, field, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headword", required=True, help="Look up a retained Chinese headword")
    parser.add_argument("--entry", help="Edition ID for ambiguous headwords")
    parser.add_argument("--clause", required=True, type=int, help="One-based clause number")
    parser.add_argument("--output", required=True, type=Path, help="Write the original generated PNG")
    args = parser.parse_args()
    try:
        ident, lemma, field, status = source_images(args.headword, args.clause, args.entry)
        answer, trace = write(restore(), lemma, field)
        answer.save(args.output, format="PNG")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"{ident}, clause {args.clause}, spelling field {status}, "
          f"{len(trace['sequence'])} generated glyphs ({trace['stop']})")


if __name__ == "__main__":
    main()
