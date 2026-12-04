import unittest
from contextlib import redirect_stdout
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from io import BytesIO, StringIO

from PIL import Image

from ilm import derivative_ink as ink
from ilm import pictured_head_analysis as model


def reader(examples, names):
    rows = [(r, f, *(model.glyphs(s) for s in (x, y, a))) for r, f, x, y, a in examples]
    state = model.fit_counts(rows)
    state["witnesses"] = {r: (f, r+"-page") for r, f, *_ in rows}
    return model.JointReader(state, set(names))


class PicturedHeadTest(unittest.TestCase):
    def test_distinct_families_and_smallest_matching_witness(self):
        rt = reader([("z","1","runner","run","-er"), ("b","1","runner","run","-er"),
                     ("u","2","runner","run","-er"), ("a","3","sinner","sin","-er")], ["run", "sin"])
        out = rt.predict(ink.answer("runner"))
        self.assertEqual(out["base"], "run")
        self.assertEqual(out["rule"]["family_support"], 2)
        self.assertEqual(out["rule"]["global_family_support"], 3)
        self.assertEqual(out["witness"], {"id":"b","group":"1","source":"b-page"})
        self.assertEqual(rt.predict(ink.answer("runner"), "literal")["status"], "abstain")

    def test_prefix_literal_reverses_letters_and_prefers_longer_key(self):
        rt = reader([("a","1","undo","do","un-"), ("b","2","redo","do","re-"),
                     ("c","3","reddo","do","red-")], ["do","dab","ddo"])
        for arm in ("joint", "literal"):
            out = rt.predict(ink.answer("reddo"), arm)
            self.assertEqual((out["base"],out["affix"],out["rule"]["remove"]), ("do","red-","der"))
            self.assertEqual(rt.predict(ink.answer("undab"), arm)["base"], "dab")
        self.assertEqual(rt.predict(ink.answer("unq"))["status"], "abstain")

    def test_key_length_competes_across_orientations(self):
        rt = reader([("a","1","update","date","up-"), ("b","2","played","play","-ed"),
                     ("c","3","walked","walk","-ed")], ["dated","updat"])
        out = rt.predict(ink.answer("updated"))
        self.assertEqual((out["base"],out["rule"]["family_support"]), ("dated",1))

    def test_filters_dictionary_before_backoff_and_resolves_ties_by_native_ink(self):
        rt = reader([("a","1","baker","bake","-er"), ("b","2","baker","bak","-er")], ["bak","bake"])
        expected = min(["bak","bake"], key=model.glyphs)
        self.assertEqual(rt.predict(ink.answer("baker"))["base"], expected)
        self.assertEqual(rt.predict(ink.answer("baker"), "literal")["base"], "bak")
        rt.names = {"bake"}
        self.assertEqual(rt.predict(ink.answer("baker"))["base"], "bake")
        self.assertEqual(rt.predict(ink.answer("baker"), "literal")["status"], "abstain")

    def test_admission_boundaries_and_empty_remove(self):
        cells = model.glyphs
        self.assertIsNone(model.operation(cells("aa"),cells("ab"),cells("-x")))
        self.assertIsNone(model.operation(cells("aa"),cells("aa"),cells("-x")))
        self.assertIsNotNone(model.operation(cells("ab"+"x"*12),cells("ab"+"y"*8),cells("-x")))
        self.assertIsNone(model.operation(cells("ab"+"x"*13),cells("ab"),cells("-x")))
        self.assertIsNone(model.operation(cells("ab"),cells("ab"+"y"*9),cells("-x")))
        rt = reader([("a","1","cat","cats","-x")], ["cats","bats"])
        self.assertEqual(rt.predict(ink.answer("bat"))["base"], "bats")
        self.assertEqual(rt.predict(ink.answer(""))["status"], "abstain")

    def test_only_primary_glyphs_and_physical_right_padding(self):
        rt = reader([("a","x","redo","do","re-")], ["do"])
        crop = Image.open(BytesIO(ink.answer("redo")))
        page = Image.new("L",(crop.width+32,24),255)
        page.paste(crop)
        out = BytesIO()
        page.save(out,format="PNG")
        self.assertEqual(rt.predict(out.getvalue()), rt.predict(ink.answer("redo")))
        page.putpixel((0,0),127)
        out = BytesIO()
        page.save(out,format="PNG")
        with self.assertRaises(ValueError):
            rt.predict(out.getvalue())
        with self.assertRaises(ValueError):
            rt.predict(ink.source("redo","do","re-","an act"))

    def test_cli_abstains_on_nonordinary_head_and_base(self):
        from scripts import read_pictured_head_analysis as cli
        rt = reader([("a","1","baker","bak_1","-er")], ["bak_1"])
        with TemporaryDirectory() as folder, patch.object(cli.JointReader, "load", return_value=rt):
            path = Path(folder)/"head.png"
            for head in ("baker", "baker2", "b_aker", "ba-ker", "Baker"):
                path.write_bytes(ink.answer(head))
                buf = StringIO()
                with patch("sys.argv", ["read", "--source", str(path)]), redirect_stdout(buf):
                    cli.main()
                out = json.loads(buf.getvalue())
                self.assertEqual((out["head"],out["status"],out["base"]), (head,"abstain",None))
