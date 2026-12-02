"""Create a small aligned TsFile with the same page/index format as the batch replay."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--encoder", required=True, type=Path)
    ap.add_argument("--java-classpath", required=True, type=Path,
                    help="Text file containing the resolved Apache TsFile 2.3.1 classpath")
    args = ap.parse_args()
    folder = args.output.resolve()
    cp = args.java_classpath.read_text().strip()
    folder.mkdir(parents=True, exist_ok=False)
    pages = [[0,0,0,4096,8192],[0,0,1,4096,8192],[0,1,0,1920,1920],[0,2,0,97,97]]
    batches = [[[0,0,3800,5400],[0,0,3960,5560],[0,1,112,1712],[0,2,0,97]],
               [[0,0,555,2155],[0,1,12,1612],[0,0,5760,7360],[0,2,0,97]]]
    manifest = dict(page_rows=4096,pages=pages,batches=batches)
    with TemporaryDirectory() as temp, (folder/"source").open("wb") as original, (folder/"bodies").open("wb") as bodies:
        raw, compressed = (Path(temp)/n for n in ("words.f32","page.fpp"))
        original.write(struct.pack("<I",len(pages)))
        for _,series,page_id,n,_ in pages:
            x = np.arange(n,dtype="<i8")+page_id*4096
            values = ((x%13) if series==0 and page_id==0 else np.sin(x*.013)+0.00001*x).astype("<f4")
            original.write(struct.pack("<I",n))
            original.write(x.tobytes())
            original.write(values.tobytes())
            raw.write_bytes(values.tobytes())
            subprocess.run([args.encoder.resolve(),"encode",raw,compressed,"1024"],check=True)
            body=compressed.read_bytes()[8:]
            bodies.write(struct.pack("<I",len(body)))
            bodies.write(body)
    (folder/"workload.json").write_text(json.dumps(manifest))
    subprocess.run(["java","--class-path",cp,str(Path(__file__).with_name("FastPageFixture.java")),folder],check=True)
    (folder/"bodies").unlink()


if __name__ == "__main__":
    main()
