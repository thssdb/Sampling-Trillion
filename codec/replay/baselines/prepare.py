"""Encode aligned comparison TsFiles from the same source pages as the measured reader."""
import argparse
import ctypes as C
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
CODECS={"raw":(1,"raw"),"gorilla":(3,"gorilla"),"plain":(4,"plain"),"fpzip":(9,"fpzip_page"),
        "zstd":(11,"zstd_page"),"chimp":(15,"chimp_page"),"camel":(16,"camel_page"),"alp":(17,"alp_page")}
VARIANTS=("full","no-dictionary","no-coordinates","no-integer-deltas","no-integer-zstd")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixture",type=Path)
    cli.add_argument("--java-classpath",required=True,type=Path)
    cli.add_argument("--library",required=True,type=Path)
    cli.add_argument("--codecs",nargs="*",choices=list(CODECS))
    cli.add_argument("--variants",nargs="*",choices=VARIANTS,default=[])
    cli.add_argument("--width",type=int,default=1024)
    cli.add_argument("--allowance",type=int,default=10,help="Extra bytes per 100 integers")
    args=cli.parse_args()
    methods=args.codecs if args.codecs is not None else ([] if args.variants else ["raw","gorilla","plain","zstd","chimp","camel"])
    if not methods and not args.variants:
        cli.error("Select codecs or encoder variants")
    folder=args.fixture.resolve()
    src=folder/"source"
    if not src.is_file():
        cli.error("Missing prepared source pages")
    lib=C.CDLL(str(args.library.resolve()))
    lib.supports_baseline.argtypes=[C.c_int]
    lib.encode_comparison_file.argtypes=[C.c_int,C.c_char_p,C.c_char_p]
    lib.encode_variant_file.argtypes=[C.c_int,C.c_int,C.c_int,C.c_char_p,C.c_char_p]
    cp=args.java_classpath.read_text().strip()
    with TemporaryDirectory(dir=folder) as temp:
        tmp=Path(temp)
        # Keep the source fixture untouched and publish a pair only after the writer succeeds.
        os.link(src,tmp/"source")
        subprocess.run(["javac","-cp",cp,"-d",tmp,HERE.parent/"FastPageFixture.java",
                        HERE/"CamelFloat32.java",HERE/"BaselineFixture.java"],check=True)
        def write(stem,mode,encoder=None):
            outputs=[folder/(stem+ext) for ext in (".tsfile",".idx")]
            if any(p.exists() for p in outputs):
                raise FileExistsError(f"Output already exists for {stem}")
            body=tmp/"body.bin"
            if encoder is not None and encoder(os.fsencode(src),os.fsencode(body))!=0:
                raise ValueError("Page encoding failed")
            subprocess.run(["java","-cp",str(tmp)+os.pathsep+cp,"BaselineFixture",tmp,stem,mode,body],check=True)
            for path in outputs:
                (tmp/path.name).replace(path)
        for name in methods:
            kind,stem=CODECS[name]
            if not lib.supports_baseline(kind):
                raise ValueError(f"{name} support was not enabled at build time")
            if name in ("raw","zstd","fpzip","alp"):
                write(stem,"body",lambda src,out:lib.encode_comparison_file(kind,src,out))
            else:
                write(stem,name)
        for name in args.variants:
            stem=variant_stem(name,args.width,args.allowance)
            write(stem,"body",lambda src,out:lib.encode_variant_file(VARIANTS.index(name),args.width,args.allowance,src,out))


def variant_stem(name,width,allowance):
    return f"{name}-w{width}-a{allowance}"


if __name__=="__main__":
    main()
