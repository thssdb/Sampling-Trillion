"""Read the actual encoded value-page and complete-file sizes of a prepared fixture."""
import argparse
import csv
import json
from pathlib import Path
import struct
import sys


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixture",type=Path)
    cli.add_argument("stems",nargs="+")
    args=cli.parse_args()
    pages=json.loads((args.fixture/"workload.json").read_text())["pages"]
    raw=4*sum(row[3] for row in pages)
    out=csv.writer(sys.stdout)
    out.writerow(("stem","pages","raw_float_bytes","physical_value_page_bytes","value_page_ratio",
                  "tsfile_bytes","directory_bytes","total_bytes"))
    for name in args.stems:
        idx=(args.fixture/(name+".idx")).read_bytes()
        size=(args.fixture/(name+".tsfile")).stat().st_size
        if len(idx)!=16*len(pages):
            raise ValueError(f"Wrong number of persisted entries: {name}")
        previous=total=0
        for offset,length,unpacked in struct.iter_unpack("<qii",idx):
            if offset<previous or length<=0 or unpacked<=0 or offset+length>size:
                raise ValueError(f"Invalid page extent in {name}")
            previous=offset+length
            total+=length
        out.writerow((name,len(pages),raw,total,raw/total,size,len(idx),size+len(idx)))


if __name__=="__main__":
    main()
