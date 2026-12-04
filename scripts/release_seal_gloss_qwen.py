"""Run or verify the 48 already sealed requests after authenticating the joint native release."""

import argparse
from pathlib import Path

from scripts import compare_seal_gloss_qwen as panel

NATIVE = panel.ROOT / "references/evidence/shuowen_seal_gloss/freeze.json"
NATIVE_SHA = "abc5c21b05a3fc0a554ac1d015837fa31f7bab682fac1c4a51c8203cf439162d"
PREPARATION_SHA = "aa7e28df0116954bf88f29388a341d28d67b039d26ebded413efb1244f0431b5"
FIT_SHA = "7c974229cad6759a582eb3dad821d2d02d2320d5c2519aeab1b61bd41bcae881"
PLAN_SHA = "de1a22f80724e5566b75f335cdf35360828fc1427df361a24b2d5d01cb39ba43"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    args = parser.parse_args()
    panel.service.bound(NATIVE, NATIVE_SHA)
    native = panel.service.load(NATIVE)
    panel.service.validate_files(NATIVE.parent, native["files"])
    for filename, digest in native["bindings"].items():
        panel.service.bound(panel.ROOT / filename, digest)
    plan_path = panel.PUBLIC / "plan.json"
    panel.service.bound(plan_path, PLAN_SHA)
    plan, bodies = panel.plan_for(PREPARATION_SHA, FIT_SHA)
    panel.wire.require(
        panel.wire.compact(plan) == plan_path.read_bytes(),
        "Different registered requests",
    )
    plan["bindings"].update(
        {
            str(p.relative_to(panel.ROOT)): panel.wire.file_hash(p)
            for p in (NATIVE, plan_path, Path(__file__).resolve())
        }
    )
    core = panel.wire.runtime()
    if args.mode == "run" and not (panel.PUBLIC / "freeze.json").exists():
        resources = panel.run(plan, bodies, core)
        panel.release(plan, bodies, resources, core)
    print(panel.verify(plan, bodies, core))


if __name__ == "__main__":
    main()
