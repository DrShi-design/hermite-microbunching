from pathlib import Path
import csv,json
import numpy as np

def export_tables(root,result):
    root=Path(root);out=root/'data/csv'
    def table(name,rows,fields):
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    table('controlled_cases.csv',result['cases'],['q','theta','tolerance','N','M','error','bound','evolution_error','evolution_bound','reconstruction_bound'])
    table('controlled_geometry.csv',result['checks']['geometry'],['chi','wall','N','M','error','bound'])
    timings=[dict(q=x['q'],theta=x['theta'],method=x['method'],repetition=i+1,seconds=t,error=x['error']) for x in result['timing'] for i,t in enumerate(x['raw_seconds'])]
    table('controlled_timing_repetitions.csv',timings,['q','theta','method','repetition','seconds','error'])
    scan=np.load(root/'data/controlled_scan.npz')
    rows=[dict(q=q,theta=t,N=int(scan['N'][i,j]),M=int(scan['M'][i,j]),maximum_error=scan['error'][i,j],maximum_bound=scan['bound'][i,j]) for i,q in enumerate(scan['q']) for j,t in enumerate(scan['theta'])]
    table('controlled_interaction_grid.csv',rows,['q','theta','N','M','maximum_error','maximum_bound'])

if __name__=='__main__':
    r=Path(__file__).resolve().parents[1]
    export_tables(r,json.loads((r/'data/controlled_results.json').read_text()))
