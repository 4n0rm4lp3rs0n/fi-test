"""Prepare the V4.4 offline feature/target table without exposing test outcomes."""
import argparse,hashlib,json,os,platform,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"v4"/"src"),str(ROOT/"v4"/"src"/"v4_4")]
from features import build

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="v4/configs/v4_4.yaml")
    p.add_argument("--records",default="datas/nasbench_only108.tfrecord");p.add_argument("--out",default="v4_runs/v4_4")
    a=p.parse_args();import yaml
    cfg=yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    data_sha=hashlib.sha256(Path(a.records).read_bytes()).hexdigest()
    if data_sha!=cfg["benchmark"]["tfrecord_sha256"]:raise SystemExit("dataset hash mismatch; refuse V4.4 preparation")
    os.makedirs(a.out,exist_ok=True)
    npz=os.path.join(a.out,"features.npz")
    hashes,raw,structural,target,bucket=build(a.records,npz)
    manifest={"experiment_id":"v4_4","config_sha256":hashlib.sha256(Path(a.config).read_bytes()).hexdigest(),
      "records_sha256":data_sha,"features_sha256":hashlib.sha256(Path(npz).read_bytes()).hexdigest(),
      "feature_code_sha256":hashlib.sha256((ROOT/"addons/v3_struct.py").read_bytes()).hexdigest(),
      "n_architectures":len(hashes),"n_unique_hashes":len(set(hashes.tolist())),"python":platform.python_version(),
      "n_raw_features":int(raw.shape[1]),"n_structural_features":int(structural.shape[1]),
      "split_counts":{str(i):int((bucket==i).sum()) for i in range(10)},"labels_include_test":False}
    with open(os.path.join(a.out,"manifest.json"),"w",encoding="utf-8") as f:json.dump(manifest,f,indent=2,sort_keys=True)
    print("V4.4 feature table prepared",manifest)
if __name__=="__main__":main()
