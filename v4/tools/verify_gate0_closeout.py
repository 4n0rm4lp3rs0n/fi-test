from __future__ import print_function
import hashlib, json, math, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
G0=ROOT/'v4_runs'/'gate0'
INDEX=G0/'audit'/'final_artifact_index.json'
OUT=G0/'audit'/'closeout_verification.json'
def sha(p):
    h=hashlib.sha256()
    with open(str(p),'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()
def main():
    idx=json.loads(INDEX.read_text(encoding='utf-8'))
    checks=[]
    for e in idx['artifacts']:
        p=ROOT/e['path']
        ok=p.is_file() and sha(p)==e['sha256'] and p.stat().st_size==e['size_bytes']
        checks.append({'name':'artifact:'+e['path'],'pass':bool(ok),'sha256_actual':sha(p) if p.is_file() else None})
    ci=json.loads((ROOT/'v4_runs'/'v4_4'/'results'/'supplementary_bootstrap_ci.json').read_text(encoding='utf-8'))
    checks.append({'name':'p4_metric_group_count','pass':len(ci['metrics'])==20,'detail':str(len(ci['metrics']))})
    checks.append({'name':'p4_paired_group_count','pass':len(ci['paired_raw_minus_structural'])==10,'detail':str(len(ci['paired_raw_minus_structural']))})
    finite=True; valid=True
    for group in list(ci['metrics'].values())+list(ci['paired_raw_minus_structural'].values()):
        for interval in group['ci95'].values():
            finite=finite and all(math.isfinite(float(x)) for x in interval)
        for n in group['valid_bootstrap_replicates'].values():
            valid=valid and int(n)==2000
    checks.append({'name':'p4_finite_cis','pass':finite})
    checks.append({'name':'p4_bootstrap_counts','pass':valid})
    ov=json.loads((G0/'audit'/'train_overlap.json').read_text(encoding='utf-8'))
    checkrows=(ov.get('proposal_score_file_rows')==121380 and ov.get('candidate_pool_rows')==104040 and ov.get('selected_call_audit_rows')==17340)
    checks.append({'name':'p1_score_row_composition','pass':checkrows})
    p5=json.loads((ROOT/'v4_runs'/'v4_3'/'prefix_flag_sensitivity'/'prefix_flag_sensitivity.json').read_text(encoding='utf-8'))
    checks.append({'name':'p5_pair_count','pass':p5.get('n_remaining_pairs')==164 and p5.get('n_excluded_flagged_seeds')==16})
    g=json.loads((G0/'gate0_results.json').read_text(encoding='utf-8'))
    no_go=abs(g['summary_by_stream']['v4_3']['mean_recoverable_call_share']-0.00261437908496732)<1e-12
    checks.append({'name':'gate0_no_go_evidence','pass':no_go})
    report={'status':'PASS' if all(x['pass'] for x in checks) else 'FAIL','index_sha256':sha(INDEX),'artifact_count':len(idx['artifacts']),'checks':checks,'source_provenance_limitation':idx['limitations']['historical_gate0_scorer_sha_unavailable']}
    OUT.write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf-8')
    print(json.dumps(report,indent=2,sort_keys=True))
    if report['status']!='PASS':sys.exit(1)
if __name__=='__main__':
    main()
