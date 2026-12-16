"""Verify frozen V4.3 protocol/code hashes, seed set, and dataset checksum before confirmatory runs."""
import argparse,hashlib,os,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"v4"/"src")]
import yaml
from numpy.random import SeedSequence
from common.protocol import freeze_problems

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify(config,hashes,records):
    cfg=yaml.safe_load(Path(config).read_text(encoding="utf-8"));problems=freeze_problems(cfg)
    if problems:raise ValueError("config not frozen: "+"; ".join(problems))
    conf=cfg["statistics"]["confirmatory"]
    if conf["spec"]!="ss:20261210:180" or conf["n"]!=180:raise ValueError("unexpected confirmatory seed spec/count")
    expected=list(map(int,SeedSequence(20261210).generate_state(180)))
    if conf["seeds"]!=expected or len(set(expected))!=180:raise ValueError("confirmatory seed list mismatch/duplicate")
    dev=set(cfg["statistics"]["dev"]["seeds"])
    if dev & set(expected):raise ValueError("dev/confirmatory seeds overlap")
    with open(hashes,encoding="utf-8") as f:lines=[x.rstrip("\r\n") for x in f]
    entries=[x.split("  ",1) for x in lines if "  " in x]
    bad=[p for h,p in entries if sha(str(ROOT/p))!=h]
    if bad:raise ValueError("frozen file hash mismatch: "+", ".join(bad))
    data_sha=sha(records)
    if data_sha!=cfg["benchmark"]["tfrecord_sha256"]:raise ValueError("dataset checksum mismatch")
    print("PASS frozen=%s n=%d seed_spec=%s files=%d dataset=%s"%
          (cfg["version"],len(expected),conf["spec"],len(entries),data_sha))
    return 0

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",default="v4/configs/v4_3.yaml");p.add_argument("--hashes",default="v4/checkpoints/FROZEN_HASHES_V4_3.txt")
    p.add_argument("--records",default="datas/nasbench_only108.tfrecord");a=p.parse_args();sys.exit(verify(a.config,a.hashes,a.records))
