import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from predict import predict, evaluate
from kinetic_model import spectrum
from continuous_dispersion import select_interval, interval_bound


def main():
    q, theta, span, tol = .8, 6., (-8., 4.), 1.e-4
    r = predict(q,theta,span,tol)
    print('N = {N}, M_P = {M_P}, minimum in [{M_minus}, {M_plus}]'.format(**r))
    print('U(54) = {poisson_upper:.8e}, combined upper(54) = {upper:.8e}'.format(**r))
    print(f"L(53) = {r['lower'][52]:.8e} at d = {r['witness'][52]:.2f}")
    print(f"Smallest lower bound over m = 1,...,53: {min(r['lower'][:53]):.8e}")
    print('Selected response at d = 0 and -6.55:', evaluate(r,[0.,-6.55]))
    lam, w, _ = spectrum(modes=128)
    a = select_interval(lam,w,q,theta,span,tol)
    at_peak = interval_bound(lam,w,q,a['state'],a['residuals'],53,(-6.55,-6.55))[0]
    print(f'Upper bound for 53 at d = -6.55 alone: {at_peak:.8e}')
    assert r['M_minus'] == r['M_plus'] == 54
    assert at_peak < tol and r['upper'] < tol < min(r['lower'][:53])


if __name__ == '__main__':
    main()

