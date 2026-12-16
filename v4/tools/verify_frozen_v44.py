"""Verify frozen V4.4 protocol/code hashes and the NASBench record checksum."""
import argparse,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"v4"/"src")]
import yaml
from common.protocol import freeze_problems

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="v4/configs/v4_4.yaml");p.add_argument("--hashes",default="v4/checkpoints/FROZEN_HASHES_V4_4.txt")
    p.add_argument("--records",default="datas/nasbench_only108.tfrecord");a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text(encoding="utf-8"));problems=freeze_problems(cfg)
    if problems:raise SystemExit("config not frozen: "+"; ".join(problems))
    if cfg["version"]!="1.0-frozen":raise SystemExit("unexpected V4.4 version")
    lines=Path(a.hashes).read_text(encoding="utf-8").splitlines();items=[x.split("  ",1) for x in lines if "  " in x]
    bad=[name for expected,name in items if sha(ROOT/name)!=expected]
    if bad:raise SystemExit("frozen hash mismatch: "+", ".join(bad))
    data=sha(a.records)
    if data!=cfg["benchmark"]["tfrecord_sha256"]:raise SystemExit("TFRecord checksum mismatch")
    print("PASS frozen=%s files=%d records=%s"%(cfg["version"],len(items),data))
if __name__=="__main__":main()
