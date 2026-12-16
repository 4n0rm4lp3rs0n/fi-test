"""Check V4.4 feature-table dimensions, labels, unique architecture grouping, and split isolation."""
import argparse,hashlib,json,os
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument("--exp",default="v4_runs/v4_4");a=p.parse_args()
    with open(os.path.join(a.exp,"manifest.json"),encoding="utf-8") as f:m=json.load(f)
    z=np.load(os.path.join(a.exp,"features.npz"),allow_pickle=False)
    h=z["hashes"]; raw=z["raw"];struct=z["structural"];y=z["target"];b=z["bucket"]
    errors=[]
    if len(set(h.tolist()))!=len(h):errors.append("duplicate architecture rows")
    if raw.shape!=(len(h),26) or struct.shape!=(len(h),19):errors.append("feature dimensions mismatch")
    if y.shape!=(len(h),) or b.shape!=(len(h),):errors.append("target/split row count mismatch")
    if not np.isfinite(y).all() or not np.isfinite(raw).all() or not np.isfinite(struct).all():errors.append("non-finite feature/target")
    if set(np.unique(b).tolist())!=set(range(10)):errors.append("split buckets missing")
    if int(m.get("n_architectures",-1))!=len(h) or m.get("n_unique_hashes")!=len(h):errors.append("manifest row/hash count mismatch")
    expected=np.asarray([int(hashlib.sha256(str(x).encode("ascii")).hexdigest()[:8],16)%10 for x in h],dtype=np.int8)
    if not np.array_equal(expected,b):errors.append("split bucket does not match frozen hash rule")
    if m.get("labels_include_test") is not False:errors.append("manifest indicates test labels may have been included")
    if np.any(raw[:,21:]<0) or np.any(raw[:,21:]>2):errors.append("raw operation category out of range")
    digest=hashlib.sha256(PathLike(os.path.join(a.exp,"features.npz"))).hexdigest()
    if digest!=m.get("features_sha256"):errors.append("feature archive checksum mismatch")
    if errors:print("FAIL",errors);return 1
    print("PASS rows=%d raw=%d structural=%d disjoint architecture buckets=%s"%(len(h),raw.shape[1],struct.shape[1],m["split_counts"]))
    return 0

def PathLike(path):
    with open(path,"rb") as f:return f.read()

if __name__=="__main__":
    import sys;sys.exit(main())
