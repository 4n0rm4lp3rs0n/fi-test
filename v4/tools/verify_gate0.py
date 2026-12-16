from __future__ import print_function
import hashlib, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
G0=ROOT/'v4_runs'/'gate0'
def sha(p):
    h=hashlib.sha256()
    with open(str(p),'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read_jsonl(p):
    with open(str(p),encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]
def main():
    checks=[]
    def check(name,ok,detail=''): checks.append({'name':name,'pass':bool(ok),'detail':detail})
    m=json.loads((G0/'score_manifest.json').read_text(encoding='utf-8'))
    prereg=ROOT/'v4'/'reports'/'09_gate0_preregistration.md'; features=ROOT/'v4_runs'/'v4_4'/'features.npz'; records=ROOT/'datas'/'nasbench_only108.tfrecord'
    proposal=G0/'proposal_scores.jsonl'; prediction=G0/'predictions.jsonl'
    check('prereg_sha256',sha(prereg)==m['gate0_prereg_sha256'],sha(prereg)); check('feature_archive_sha256',sha(features)==m['feature_archive_sha256'],sha(features)); check('records_sha256',sha(records)==m['records_sha256'],sha(records))
    check('proposal_score_sha256',sha(proposal)==m['proposal_score_sha256'],sha(proposal)); check('prediction_score_sha256',sha(prediction)==m['prediction_score_sha256'],sha(prediction)); check('255_scored_streams',len(m['streams'])==255,str(len(m['streams'])))
    rec=m['reconstruction']; check('model_holdout_reproduction',rec.get('raw_holdout_max_abs_diff',1)<=1e-12 and rec.get('structural_holdout_max_abs_diff',1)<=1e-12,str(rec)); check('frozen_structural_cutoff',abs(rec.get('reconstructed_oof_q30',-1)-0.0028620205218006767)<=1e-12,str(rec.get('reconstructed_oof_q30')))
    rows=read_jsonl(proposal);preds=read_jsonl(prediction); n_candidates=sum(not r.get('selected_by_d1') for r in rows); n_selected=sum(bool(r.get('selected_by_d1')) for r in rows)
    check('proposal_rows',len(rows)==121380,str(len(rows)));check('candidate_rows',n_candidates==104040,str(n_candidates));check('selected_audit_rows',n_selected==17340,str(n_selected));check('unique_scored_hashes',len({r['hash'] for r in preds})==8383,str(len({r['hash'] for r in preds})))
    result=json.loads((G0/'gate0_results.json').read_text(encoding='utf-8'));check('gate0_summary_manifest_link',result.get('score_manifest_sha256')==sha(G0/'score_manifest.json'),str(result.get('score_manifest_sha256')));check('gate0_call_counts',result.get('call_counts_by_stream')=={'v4_1':5100,'v4_3':12240},str(result.get('call_counts_by_stream')))
    report={'status':'PASS' if all(x['pass'] for x in checks) else 'FAIL','checks':checks,'historical_gate0_code_sha256_expected':m.get('gate0_code_sha256'),'historical_gate0_code_sha256_current':sha(ROOT/'v4'/'src'/'v4_4'/'gate0.py'),'historical_source_found_in_git':False,'note':'Historical scoring source SHA not represented in reachable or unreachable Git commits inspected; replay required for current-source comparison.','score_manifest_sha256':sha(G0/'score_manifest.json'),'gate0_results_sha256':sha(G0/'gate0_results.json')}
    out=G0/'audit'/'verification.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf-8');print(json.dumps(report,indent=2,sort_keys=True))
    if report['status']!='PASS':sys.exit(1)
if __name__=='__main__':main()
