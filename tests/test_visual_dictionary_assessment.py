from scripts import assess_visual_dictionary_writer as study


def test_both_source_members_remain_distinct_and_cap_cannot_earn_stopped_credit():
    pixels = {"ink": ("glyph",), "empty": ()}
    panel = [{"id": "head", "examples": []}]
    votes = {}
    for side in range(2):
        item = {"id": str(side), "arms": {}}
        panel[0]["examples"].append(item)
        for arm in study.ARMS:
            item["arms"][arm] = {"png": "ink", "length": 1, "stop": "eos", "verbatim_train": False}
            votes["head", str(side), arm] = {
                "id": f"{side}-{arm}",
                "fidelity": "supported" if arm == "broad" else "possible",
                "specific": "yes",
                "complete": "yes",
                "grammatical": "yes",
                "unsupported": "no",
                "partial_cue": "yes",
                "ambiguous": "no",
            }
    panel[0]["examples"][1]["arms"]["broad"]["stop"] = "cap"
    banks = {"broad": {("glyph",)}}
    result, rows = study.semantic(panel, votes, pixels, banks)
    assert result["passed"] and len(rows) == 10
    assert result["arms"]["broad"]["whole"] == 1 and result["arms"]["broad"]["both"] == 0
    assert result["arms"]["broad"]["counts"]["visible_whole"] == 2
    assert result["arms"]["broad"]["counts"]["whole_outside_arm"] == 1
    assert result["arms"]["broad"]["counts"]["whole_outside_broad"] == 0
    assert result["specimens"]["first_gain_vs_retrieval"] == {"head_id": "head", "example_id": "0"}
    assert result["specimens"]["first_loss_vs_retrieval"] is None
    votes["head", "1", "exchanged"]["fidelity"] = "supported"
    result, _ = study.semantic(panel, votes, pixels, banks)
    assert (
        result["paired"]["exchanged"]["usage_gains"]
        == result["paired"]["exchanged"]["usage_losses"]
        == 1
    )
    assert not result["passed"]


def test_training_universes_include_shared_usage_and_separate_dictionary_breadth(monkeypatch):
    monkeypatch.setattr(study.planner, "pin", lambda *args: None)
    chars = {"a": "aa", "b": "bb"}
    metadata = {
        "extra_sha256": study.EXTRA,
        "original_files": {p.name: "" for p in (study.lexicon.CHARS, study.lexicon.OLD)},
    }
    monkeypatch.setattr(study.audit, "read", lambda p: metadata if p == study.lexicon.PREP else chars)
    monkeypatch.setattr(study.data, "train", lambda: [{"gloss": ("usage",)}])
    monkeypatch.setattr(study.lexicon, "old_rows", lambda: ({"gloss": "a"} for _ in range(27583)))
    monkeypatch.setattr(study.lexicon, "read_rows", lambda p: ({"gloss": "b"} for _ in range(130590)))
    result = study.inventories({("aa",), ("bb",), ("usage",), ("unseen",)})
    assert result["usage"] == {("usage",)}
    assert result["repeated"] == {("aa",), ("usage",)}
    assert result["broad"] == {("aa",), ("bb",), ("usage",)}


def test_two_sealed_packets_join_back_to_each_original_arm(tmp_path, monkeypatch):
    import hashlib
    import io
    from zipfile import ZipFile

    from PIL import Image

    for field in ("PRIVATE", "PUBLIC", "GEN"):
        folder = tmp_path / field
        folder.mkdir()
        monkeypatch.setattr(study, field, folder)
    with ZipFile(study.GEN / "pixels.zip", "w") as z:
        addresses = []
        for width, shade in ((1, 255), (32, 100), (32, 80)):
            buf = io.BytesIO()
            Image.new("L", (width, 32), shade).save(buf, format="PNG")
            raw = buf.getvalue()
            address = hashlib.sha256(raw).hexdigest()
            z.writestr(address + ".png", raw)
            addresses.append(address)
    blank, ink, other = addresses
    pixels = study.audit.read_pixels(study.GEN / "pixels.zip")
    glyph = pixels[ink][0]
    sources, refs, cases, texts = [], [], [], {}
    for n in range(32):
        name = f"head-{n}"
        queries = []
        for j in range(2):
            qid = f"{name}/{j}"
            texts[name, qid] = "字", ("用甲", "用乙")[j]
            arms = {}
            for arm in study.ARMS:
                answer = {"broad": (ink, other)[j], "exchanged": (other, ink)[j]}.get(arm, blank)
                arms[arm] = {
                    "png": answer,
                    "length": len(pixels[answer]),
                    "stop": "eos",
                    "verbatim_train": False,
                }
            arms["exchanged"]["donor_id"] = f"{name}/{1-j}"
            queries.append({"id": qid, "png": (ink, other)[j], "arms": arms})
        cases.append({"id": name, "head": ink, "examples": queries})
        sources.append(
            {
                "id": name,
                "examples": queries,
                "candidates": [{"keys": (glyph,)}, {"keys": (glyph, glyph)}],
            }
        )
        refs.append({"id": name, "targets": [0, 1]})
    monkeypatch.setattr(
        study.planner, "reading_sources", lambda *_: ({glyph: ["x"], pixels[other][0]: ["y"]}, texts)
    )
    monkeypatch.setattr(study.data, "dev_sources", lambda: iter(sources))
    monkeypatch.setattr(study.data, "dev_refs", lambda: iter(refs))
    roster = {"panel": cases}
    banks = {k: set() for k in ("usage", "broad", "repeated")}
    study.packets(cases, pixels, roster, "fixture")
    study.exact(cases, pixels, banks, "fixture")
    counts = study.audit.read(study.PUBLIC / "exact.json")["arms"]
    assert counts["broad"]["exact"] == 32 and counts["broad"]["both_exact"] == 0
    hashes = {}
    for role in study.READERS:
        folder = study.PRIVATE / role
        cards = study.audit.read(folder / "packet.json")["cards"]
        assert len(cards) == 192
        votes = [
            dict(
                id=c["id"],
                sense_zh="义",
                reason="fixture",
                cue="用",
                specific="yes",
                complete="yes",
                grammatical="yes",
                unsupported="no",
                fidelity="supported"
                if (
                    c["answer_png"] == blank
                    or c["answer_png"] == {"用甲": ink, "用乙": other}[c["example"]]
                )
                else "incompatible",
                partial_cue="yes",
                ambiguous="no",
            )
            for c in cards
        ]
        ballot = {
            "reviewer": role,
            "packet_sha256": study.audit.hashfile(folder / "packet.json"),
            "familiarity": "synthetic",
            "votes": votes,
        }
        study.audit.save(folder / "ballot.json", study.audit.encode(ballot))
        hashes[role] = study.audit.hashfile(folder / "ballot.json")
    study.join(cases, pixels, roster, banks, "fixture", hashes)
    result = study.audit.read(study.PUBLIC / "result.json")
    assert result["unique_cards"] == 192 and result["passed"]
    assert result["readers"]["primary"]["arms"]["broad"]["both"] == 32
    assert result["readers"]["secondary"]["arms"]["repeated"]["whole"] == 0
    assert result["agreement_unique_cards"]["visible_whole"]["kappa"] == 1.0
    with ZipFile(study.PUBLIC / "specimens.zip") as specimens:
        assert (
            hashlib.sha256(specimens.read("first_gain_vs_retrieval/usage_0_broad.png")).hexdigest()
            == ink
        )
