"""Write an English definition from a four-field pictured dictionary request."""
import argparse
import json
import torch
from ilm.derivative_mask_writer import Writer,render_args


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    render_args(p)
    a=p.parse_args()
    torch.set_num_threads(1)
    result=Writer.load().predict(a.source.read_bytes(),a.passes)
    a.output.write_bytes(result.pop("png"))
    a.trace.write_text(json.dumps(result,indent=2)+"\n")
    print(result["text"])
