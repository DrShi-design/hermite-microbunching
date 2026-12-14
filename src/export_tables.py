import csv
import json
from pathlib import Path
import numpy as np
from scipy.constants import c, e, epsilon_0, m_e

root = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((root/path).read_text(encoding='utf-8'))


def save(table, header, rows):
    path = root/'tables'/f'table{table}.csv'
    path.parent.mkdir(exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split())
        writer.writerows(rows)


def main():
    s = load('data/study_results.json')
    gamma, a, current, chi = 20., 5.e-4, 10., 1.
    beta = np.sqrt(1-gamma**-2)
    k = chi*gamma/a
    ia = 4*np.pi*epsilon_0*m_e*c**3/e
    ksc = np.sqrt(4*current*s['geometry']['mu']/(ia*(beta*gamma)**3*a*a))
    energy = .5*ksc*beta**2*gamma**3/k*m_e*c*c/(1.e3*e)
    save(1,'wavelength_um ksc_per_m length_m sigma_keV R56_mm',
         [[2*np.pi/k*1.e6,ksc,3/ksc,energy,-4.45*1000/(gamma**2*ksc)]])
    fields='q C d_opt B_opt B_moment_at_opt'
    save(2,fields,[[r[k] for k in fields.split()] for r in s['cases'] if r['q'] in (.25,.5,.8)])
    rows=[]
    for r in load('results/benchmark.json')['cases']:
        first, reuse = r['cold'], r['cached']['24001']
        assert r['Mminus']==r['Mplus']==r['M']
        row=[r['q'],r['theta'],r['tol'],r['N'],r['Mplus'],r['checked_error']/r['tol']]
        for block, keys in ((first,['audited','fixed','given_N']),(reuse,['Mplus','N','fixed'])):
            for key in keys:
                v=block[key]
                assert len(v['ms'])==9 and np.median(v['ms'])==v['median']
                row.append(v['median'])
        rows.append(row)
    save(3,'q theta tol N Mplus error_ratio checked_ms fixed96_ms givenN_ms reuseM_ms reuseN_ms reuse96_ms',rows)
    rows=[]
    prev=None
    for r in load('data/revision_results.json')['coupled_solver']:
        if (r['velocity_nodes'],r['time_steps'])==(96,2400):
            err=r['max_response_difference']
            rows.append([r['cells'],r['exit_density'],err,prev/err if prev is not None else ''])
            prev=err
    assert [r[0] for r in rows]==[60,120,240,480]
    save(4,'cells C max_error ratio',rows)


if __name__ == '__main__':
    main()

