"""Replay the three same-file policies on a prepared dense Fast Page Predict TsFile."""
import argparse
import csv
from contextlib import ExitStack
import ctypes as C
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import struct
from time import perf_counter_ns

import numpy as np
from baselines.prepare import CODECS, VARIANTS, variant_stem

ENTRY = np.dtype([("offset","<i8"),("bytes","<i4"),("unpacked","<i4")])
POLICIES = ("Full payload + all blocks", "Full payload + hit blocks", "Hit range + hit blocks")


def training_fields(values, series_length):
    """Timer MTP layout with 512 context rows, 64-row tokens and 16 prediction steps."""
    if series_length < 65:
        raise ValueError("Series is shorter than a training window")
    short = series_length < 1088
    tokens = 1 if short else min((series_length - 1088)//64, 8)
    expected = series_length if short else tokens*64 + 1088
    if len(values) != expected:
        raise ValueError("Window length differs from the training recipe")
    x = values[:tokens*64]
    y = values[64:]
    mask = np.ones(8,dtype=np.int32)
    mask[tokens:] = 0
    mask_y = np.ones(64,dtype=np.int32)
    if short:
        mask_y[len(y):] = 0
        y = np.pad(y,(0,1088-len(y)))
    pad = (8-tokens)*64
    if pad:
        x, y = np.pad(x,(0,pad)), np.pad(y,(0,pad))
    else:
        x, y = x.copy(), y.copy()
    return x, y, mask, mask_y


def fingerprint(samples):
    digest = sha256()
    for sample in samples:
        for field in sample:
            array = np.ascontiguousarray(field)
            digest.update(repr((array.shape,array.dtype.str)).encode("ascii"))
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def open_library(path):
    lib = C.CDLL(str(path.resolve()))
    ptr = C.c_void_p
    lib.open_predictive_directory.argtypes = [C.c_int,C.c_int,ptr,ptr,C.POINTER(C.c_size_t)]
    lib.open_predictive_directory.restype = ptr
    lib.close_predictive_directory.argtypes = [ptr]
    lib.close_predictive_directory.restype = None
    lib.read_predictive_ranges.argtypes = [ptr,C.c_int,ptr,ptr,ptr,C.c_int,ptr,C.c_int,C.c_int,ptr]
    lib.read_predictive_ranges.restype = C.c_int
    lib.supports_baseline.argtypes = [C.c_int]
    lib.read_baseline_ranges.argtypes = [C.c_int,C.c_int,C.c_int,ptr,ptr,ptr,C.c_int,ptr,C.c_int,ptr]
    lib.read_baseline_ranges.restype = C.c_int
    return lib


def evict(fd):
    os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
    size=os.fstat(fd).st_size
    n=(size+mmap.PAGESIZE-1)//mmap.PAGESIZE
    vector=(C.c_ubyte*n)()
    with mmap.mmap(fd,0,access=mmap.ACCESS_COPY) as data:
        addr=C.addressof(C.c_char.from_buffer(data))
        lib=C.CDLL(None,use_errno=True)
        lib.mincore.argtypes=[C.c_void_p,C.c_size_t,C.POINTER(C.c_ubyte)]
        if lib.mincore(addr,size,vector):
            raise OSError(C.get_errno(),"mincore")
    if sum(v&1 for v in vector)/n > .01:
        raise RuntimeError("More than 1% of the data file remains resident")


def source_pages(folder, pages):
    raw=np.memmap(folder/"source",mode="r",dtype=np.uint8)
    if struct.unpack_from("<I",raw)[0] != len(pages):
        raise ValueError("Source page count mismatch")
    pos=4
    values=[]
    for _,_,_,n,_ in pages:
        if struct.unpack_from("<I",raw,pos)[0] != n:
            raise ValueError("Source page length mismatch")
        pos+=4+8*n
        values.append(np.frombuffer(raw,dtype="<f4",count=n,offset=pos))
        pos+=4*n
    if pos!=len(raw):
        raise ValueError("Trailing data in source")
    return values


def replay(args):
    if args.repeats < 1:
        raise ValueError("At least one repetition is required")
    plan=json.loads((args.fixture/"workload.json").read_text())
    pages,batches=plan["pages"],plan["batches"]
    page_rows=plan["page_rows"]
    ids={(d,s,k):i for i,(d,s,k,n,total) in enumerate(pages)}
    if len(ids)!=len(pages) or not batches or not all(batches):
        raise ValueError("Empty batches or duplicate pages")
    lengths=np.asarray([p[3] for p in pages],dtype=np.int32)
    totals={(d,s):total for d,s,_,_,total in pages}
    original=source_pages(args.fixture,pages)
    def pieces(batch):
        result,slots=[],[0]
        for ds,series,a,b in batch:
            if not 0<=a<b<=totals[ds,series]:
                raise ValueError("Window outside its series")
            for k in range(a//page_rows,(b-1)//page_rows+1):
                lo,hi=max(a,k*page_rows),min(b,(k+1)*page_rows)
                result.append((ids[ds,series,k],lo-k*page_rows,hi-k*page_rows,slots[-1]+lo-a))
            slots.append(slots[-1]+b-a)
        if slots[-1] > np.iinfo(np.int32).max:
            raise ValueError("Batch output exceeds the reader's offset range")
        return np.asarray(result,dtype=np.int32),slots

    def assemble(batch,segments):
        return [training_fields(seg.astype(np.float64),totals[ds,s])
                for (ds,s,a,b),seg in zip(batch,segments)]

    references=[]
    for batch in batches:
        raw=[]
        for ds,s,a,b in batch:
            raw.append(np.concatenate([original[ids[ds,s,k]][max(0,a-k*page_rows):min(page_rows,b-k*page_rows)]
                                       for k in range(a//page_rows,(b-1)//page_rows+1)]))
        references.append((raw,fingerprint(assemble(batch,raw))))

    results=[]
    # Multiple compare methods share exactly the same plan, decoder timing boundary and slot assembly.
    # A single-method policy experiment reuses one open file and one startup directory.
    suite = []
    if args.layout:
        for width_text,allowance_text,library in args.layout:
            width,allowance=int(width_text),int(allowance_text)
            stem=variant_stem("full",width,allowance)
            suite.append((stem,stem,0,2,Path(library),width))
        if len({row[1] for row in suite})!=len(suite):
            raise ValueError("Duplicate layout in parameter sweep")
    elif args.codecs:
        for name in args.codecs:
            if name=="ours":
                suite.append((name,args.stem,0,2,args.library,args.width))
            else:
                kind,stem=CODECS[name]
                suite.append((name,stem,kind,0,args.library,args.width))
    elif args.variants:
        suite=[(name,variant_stem(name,args.width,args.allowance),0,2,args.library,args.width) for name in args.variants]
    else:
        suite=[(name,args.stem,0,policy,args.library,args.width) for policy,name in enumerate(POLICIES)]
    with ExitStack() as stack:
        opened={}
        libraries={}
        for _,stem,kind,_,path,width in suite:
            if stem in opened:continue
            if path is None:raise ValueError("Provide --library or --layout WIDTH ALLOWANCE LIBRARY")
            if path not in libraries:libraries[path]=open_library(path)
            lib=libraries[path]
            if kind==0 and width!=lib.replay_block_width():
                raise ValueError(f"Native block width differs from requested width {width}")
            idx_path=args.fixture/(stem+".idx")
            if idx_path.stat().st_size!=16*len(pages):
                raise ValueError("Incomplete persisted directory")
            index=np.fromfile(idx_path,dtype=ENTRY)
            file=stack.enter_context((args.fixture/(stem+".tsfile")).open("rb"))
            fd=file.fileno()
            size=os.fstat(fd).st_size
            for row in index:
                if int(row["bytes"])<=0 or int(row["unpacked"])<=0 or not 0<=int(row["offset"])<=size-int(row["bytes"]):
                    raise ValueError("Invalid value-page extent")
            ctx=None
            if kind==0:
                if np.any(index["bytes"]!=index["unpacked"]):
                    raise ValueError("Predictive value pages require uncompressed outer frames")
                mem=C.c_size_t()
                ctx=lib.open_predictive_directory(fd,len(pages),index.ctypes.data,lengths.ctypes.data,C.byref(mem))
                if not ctx:raise ValueError("Cannot open the persisted page directory")
                stack.callback(lib.close_predictive_directory,ctx)
            elif not lib.supports_baseline(kind):
                raise ValueError(f"{stem} support was not enabled in this build")
            opened[stem]=(fd,index,ctx,lib)
        def run(bid,method):
            label,stem,kind,policy,_,_=suite[method]
            fd,index,ctx,lib=opened[stem]
            if args.cache=="cold":
                evict(fd)
            batch=batches[bid]
            start=perf_counter_ns()
            parts,slots=pieces(batch)
            output=np.empty(slots[-1],dtype=np.float32)
            io=np.zeros(2,dtype=np.int64)
            read_start=perf_counter_ns()
            if kind:
                error=lib.read_baseline_ranges(kind,fd,len(pages),index.ctypes.data,lengths.ctypes.data,
                                               parts.ctypes.data,len(parts),output.ctypes.data,len(output),io.ctypes.data)
            else:
                error=lib.read_predictive_ranges(ctx,fd,index.ctypes.data,lengths.ctypes.data,parts.ctypes.data,
                                                 len(parts),output.ctypes.data,len(output),policy,io.ctypes.data)
            if error:
                raise RuntimeError("Native window read failed")
            read_end=perf_counter_ns()
            segments=[output[a:b] for a,b in zip(slots,slots[1:])]
            samples=assemble(batch,segments)
            end=perf_counter_ns()
            raw,expected=references[bid]
            if any(not np.array_equal(a.view("u4"),b.view("u4")) for a,b in zip(segments,raw)):
                raise ValueError("Window FLOAT32 bits differ from source")
            actual=fingerprint(samples)
            if actual!=expected:
                raise ValueError("Output training fields differ from source")
            return dict(policy=label,batch=bid,windows=len(batch),requested_bytes=int(io[0]),
                        requests=int(io[1]),sampling_ms=(end-start)/1e6,native_ms=(read_end-read_start)/1e6,
                        assembly_ms=(end-read_end)/1e6,training_sha256=actual)
        count=len(suite)
        for pos in range(count):
            run(0,pos)
        for rep in range(args.repeats):
            for bid in range(len(batches)):
                shift=rep*len(batches)+bid if args.codecs else rep+bid
                for j in range(count):
                    results.append(dict(repeat=rep,**run(bid,(shift+j)%count)))
    with args.output.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,results[0])
        writer.writeheader()
        writer.writerows(results)
    print(f"Verified {len(results)} batch replays from {len(batches)} distinct batches.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture",type=Path)
    parser.add_argument("--library",type=Path)
    groups=parser.add_mutually_exclusive_group()
    groups.add_argument("--layout",action="append",nargs=3,metavar=("WIDTH","ALLOWANCE","LIBRARY"))
    groups.add_argument("--codecs",choices=["ours",*CODECS],nargs="+")
    groups.add_argument("--variants",choices=VARIANTS,nargs="+")
    parser.add_argument("--width",type=int,default=1024)
    parser.add_argument("--allowance",type=int,default=10)
    parser.add_argument("--stem",default="full")
    parser.add_argument("--cache",choices=("cold","warm"),default="cold")
    parser.add_argument("--repeats",type=int,default=6)
    parser.add_argument("--output",type=Path,required=True)
    replay(parser.parse_args())
