#!/usr/bin/env python3
"""
make_equations.py -- equation images for the cross-section results.

    python3 make_equations.py

Reads the SAME results_raw.txt as make_tables.py (so numbers always match the
tables) and writes
    tex_equations/eq_inclusive.tex   math-only LaTeX (amsmath), paste into a paper
    tex_equations/eq_fiducial.tex
    tex_equations/eq_uncertainty.tex
    tex_equations/eq_numbers.tex
    png_equations/eq_*.png           one image each (title + equations + legend)

Relations (all taken from the fit output, nothing assumed):
    inclusive:  sigma = mu * sigma_pred  (= N_reco^fit / (L eps))
    fiducial :  sigma_fid = r_fid * sigma_fid^pred
    each uncertainty row = (signal-strength row) x (prediction)
"""
import math
import shutil
import subprocess

import make_tables as mt

HERE = mt.HERE
TEXD = HERE / 'tex_equations'
PNGD = HERE / 'png_equations'

BLOCK_CM = 17

# --------------------------------------------------------------- numbers
secs = mt.parse(mt.RAW)
s1, s2, s3 = secs


def unsign(x):
    return x.lstrip('+-')


def row_pct(sec, startswith):
    for blk in sec['blocks']:
        for r in blk:
            if r['label'].startswith(startswith):
                return r['pct']
    raise SystemExit('row not found: ' + startswith)


mu, dmu = s1['value'], unsign(s1['up'])
L, sp, nmc = s2['lumi'], s2['sigma_pred'], s2['nreco_mc']
nfit, sig, dsig = s2['nreco_fit'], s2['value'], unsign(s2['up'])
eps_m, eps_e = s2['eps'].split('e')
eps_tex = r'%s\times10^{%d}' % (eps_m, int(eps_e))
spf, rf = s3['sigma_fid_pred'], s3['r_fid']
sigf, dsigf = s3['value'], unsign(s3['up'])
rel_incl = row_pct(s1, 'Total')
rel_fid = row_pct(s3, 'Total')
rel_norm = row_pct(s1, 'normalisation (acceptance')

f = float
calc_sig_mu = f(mu) * f(sp)                       # mu * sigma_pred
calc_nfit = f(mu) * f(nmc)                        # mu * N_reco^MC
calc_eps = f(nmc) / (f(L) * f(sp))                # N_MC / (L sigma_pred)
calc_sig_n = f(nfit) / (f(L) * f(eps_m) * 10 ** int(eps_e))   # N_fit / (L eps)
calc_dsig = f(sp) * f(dmu)
calc_sigf = f(rf) * f(spf)
implied_drf = f(dsigf) / f(spf)
rel_check = math.sqrt(f(rel_incl) ** 2 - f(rel_norm) ** 2)
ACC_ON = mt.INCLUDE_ACCEPTANCE   # acceptance block is OFF until a migration treatment exists
A_, dAu_, dAd_ = mt.ACC, mt.ACC_UP, mt.ACC_DN     # A +dAu -dAd
if ACC_ON:
    acc_up_pct, acc_dn_pct = 100 * s3['acc_up_rel'], 100 * s3['acc_dn_rel']
    acc_up, acc_dn = s3['acc_up_abs'], s3['acc_dn_abs']   # (dA/A) sigma_fid  [fb]
    tot_up, tot_dn = s3['tot_up_abs'], s3['tot_dn_abs']   # fit (+) acceptance [fb]
    tot_up_pct, tot_dn_pct = 100 * s3['tot_up_rel'], 100 * s3['tot_dn_rel']

# --------------------------------------------------------------- LaTeX bodies
def fill(s, **kw):
    for k, v in kw.items():
        s = s.replace('@@%s@@' % k, str(v))
    return s


EQ_INCLUSIVE = r"""% Inclusive cross section from the signal strength (standard fit).
% mu: signal strength; sigma_pred: inclusive cross section the signal MC is
% normalised to; L: integrated luminosity; eps: acceptance x reco efficiency.
\begin{align*}
N_{\mathrm{reco}} &= \mathcal{L}\,\sigma\,\epsilon ,
  \qquad
  \epsilon = \frac{N_{\mathrm{reco}}^{\mathrm{MC}}}{\mathcal{L}\,\sigma_{\mathrm{pred}}} ,
  \qquad
  N_{\mathrm{reco}}^{\mathrm{fit}} = \mu\,N_{\mathrm{reco}}^{\mathrm{MC}} \\[6pt]
\sigma &= \frac{N_{\mathrm{reco}}^{\mathrm{fit}}}{\mathcal{L}\,\epsilon}
        = \frac{\mu\,N_{\mathrm{reco}}^{\mathrm{MC}}}{\mathcal{L}\,\epsilon}
        = \mu\,\sigma_{\mathrm{pred}}
\end{align*}
"""

EQ_FIDUCIAL_ACC = r"""% Fiducial cross section (fiducial card: signal-theory nuisances rescaled so the
% total signal yield stays fixed; r_fid is the signal strength of that fit).
% The prediction sigma_fid^pred = sigma_pred * A carries the acceptance uncertainty dA/A,
% (asymmetric, +/-), added in quadrature to the fit uncertainty on r_fid.
\begin{align*}
\sigma_{\mathrm{fid}} &= r_{\mathrm{fid}}\,\sigma_{\mathrm{fid}}^{\mathrm{pred}} ,
\qquad
\sigma_{\mathrm{fid}}^{\mathrm{pred}} = \sigma_{\mathrm{pred}}\,A \\[8pt]
\Delta\sigma_{\mathrm{fid}}^{\mathrm{fit}} &= \Delta r_{\mathrm{fid}}\,\sigma_{\mathrm{fid}}^{\mathrm{pred}} ,
\qquad
\Delta\sigma_{\mathrm{fid}}^{A,\pm} = \frac{\delta A^{\pm}}{A}\,\sigma_{\mathrm{fid}} \\[8pt]
\Delta\sigma_{\mathrm{fid}}^{\pm} &= \sqrt{\bigl(\Delta\sigma_{\mathrm{fid}}^{\mathrm{fit}}\bigr)^{2}
  + \bigl(\Delta\sigma_{\mathrm{fid}}^{A,\pm}\bigr)^{2}}
 \;\Longleftrightarrow\;
 \left(\frac{\Delta\sigma_{\mathrm{fid}}^{\pm}}{\sigma_{\mathrm{fid}}}\right)^{2}
 = \left(\frac{\Delta r_{\mathrm{fid}}}{r_{\mathrm{fid}}}\right)^{2}
 + \left(\frac{\delta A^{\pm}}{A}\right)^{2}
\end{align*}
"""

EQ_FIDUCIAL_FIT = r"""% Fiducial cross section (fiducial card: signal-theory nuisances rescaled so the
% total signal yield stays fixed; r_fid is the signal strength of that fit).
\begin{align*}
\sigma_{\mathrm{fid}} = r_{\mathrm{fid}}\,\sigma_{\mathrm{fid}}^{\mathrm{pred}} ,
\qquad
\Delta\sigma_{\mathrm{fid}} = \Delta r_{\mathrm{fid}}\,\sigma_{\mathrm{fid}}^{\mathrm{pred}}
\end{align*}
"""
EQ_FIDUCIAL = EQ_FIDUCIAL_ACC if ACC_ON else EQ_FIDUCIAL_FIT

EQ_UNCERTAINTY = r"""% Uncertainty propagation: every row of the breakdown is the signal-strength
% row multiplied by the corresponding prediction (i = statistical, MC-stat, systematic groups, ...).
\begin{align*}
\Delta\sigma_i &= \sigma_{\mathrm{pred}}\,\Delta\mu_i ,
 \qquad \frac{\Delta\sigma}{\sigma} = \frac{\Delta\mu}{\mu} \\[10pt]
\Delta\sigma_{\mathrm{fid},i} &= \sigma_{\mathrm{fid}}^{\mathrm{pred}}\,\Delta r_{\mathrm{fid},i} ,
 \qquad \frac{\Delta\sigma_{\mathrm{fid}}}{\sigma_{\mathrm{fid}}} = \frac{\Delta r_{\mathrm{fid}}}{r_{\mathrm{fid}}}
\end{align*}
% Removing the signal-theory normalisation uncertainty (fiducial card), in quadrature:
\[
\left(\frac{\Delta\sigma_{\mathrm{fid}}}{\sigma_{\mathrm{fid}}}\right)^{2}
 \simeq \left(\frac{\Delta\sigma}{\sigma}\right)^{2}
      - \left(\frac{\Delta\sigma^{\mathrm{th,norm}}_{\mathrm{sig}}}{\sigma}\right)^{2}
\]
"""

ACC_NUMBERS = r""" \\[12pt]
\Delta\sigma_{\mathrm{fid}}^{A,+} &= \frac{\delta A^{+}}{A}\,\sigma_{\mathrm{fid}}
        = \frac{@@DAU@@}{@@A@@}\times @@SIGF@@\fb \simeq @@ACCUP@@\fb
        \quad(@@ACCUPP@@\,\%) \\[8pt]
\Delta\sigma_{\mathrm{fid}}^{A,-} &= \frac{\delta A^{-}}{A}\,\sigma_{\mathrm{fid}}
        = \frac{@@DAD@@}{@@A@@}\times @@SIGF@@\fb \simeq @@ACCDN@@\fb
        \quad(@@ACCDNP@@\,\%) \\[12pt]
\Delta\sigma_{\mathrm{fid}}^{\pm} &= \sqrt{(@@DSIGF@@)^{2} + (\Delta\sigma_{\mathrm{fid}}^{A,\pm})^{2}}\fb
        \;\Rightarrow\; {}^{+@@TOTUP@@}_{-@@TOTDN@@}\fb
        \quad({}^{+@@TOTUPP@@}_{-@@TOTDNP@@}\,\%)"""

EQ_NUMBERS = fill(r"""% Worked evaluation with the current fit results (inputs shown rounded as in the
% tables; the reported values below are from the unrounded fit).
\begin{align*}
\sigma &= \mu\,\sigma_{\mathrm{pred}}
        = @@MU@@ \times @@SP@@\fb \simeq @@CALCSIG@@\fb
        \quad(\text{reported } @@SIG@@\fb) \\[12pt]
N_{\mathrm{reco}}^{\mathrm{fit}} &= \mu\,N_{\mathrm{reco}}^{\mathrm{MC}}
        = @@MU@@ \times @@NMC@@ \simeq @@CALCNFIT@@ ,
 \qquad \epsilon = \frac{@@NMC@@}{@@L@@\fbinv\times @@SP@@\fb} = @@EPS@@ \\[12pt]
\Delta\sigma &= \sigma_{\mathrm{pred}}\,\Delta\mu
        = @@SP@@\fb\times @@DMU@@ \simeq @@CALCDSIG@@\fb
        \quad(\text{reported } @@DSIG@@\fb) \\[20pt]
\sigma_{\mathrm{fid}} &= r_{\mathrm{fid}}\,\sigma_{\mathrm{fid}}^{\mathrm{pred}}
        = @@RF@@ \times @@SPF@@\fb \simeq @@CALCSIGF@@\fb
        \quad(\text{reported } @@SIGF@@\fb) \\[12pt]
\Delta r_{\mathrm{fid}} &= \frac{\Delta\sigma_{\mathrm{fid}}}{\sigma_{\mathrm{fid}}^{\mathrm{pred}}}
        = \frac{@@DSIGF@@\fb}{@@SPF@@\fb} \simeq @@IMPDRF@@@@ACCBLOCK@@
\end{align*}
""", ACCBLOCK=(ACC_NUMBERS if ACC_ON else ''), MU=mu, SP=sp, CALCSIG='%.1f' % calc_sig_mu, SIG=sig, NMC=nmc,
    CALCNFIT='%.1f' % calc_nfit, L=L, EPS='%.3f\\times10^{-3}' % (calc_eps * 1e3),
    DMU=dmu, CALCDSIG='%.1f' % calc_dsig, DSIG=dsig, RF=rf, SPF=spf,
    CALCSIGF='%.3f' % calc_sigf, SIGF=sigf, DSIGF=dsigf,
    IMPDRF='%.3f' % implied_drf, DAU=dAu_, DAD=dAd_, A=A_,
    **(dict(ACCUP='%.2f' % acc_up, ACCDN='%.2f' % acc_dn,
            ACCUPP='%.1f' % acc_up_pct, ACCDNP='%.1f' % acc_dn_pct,
            TOTUP='%.2f' % tot_up, TOTDN='%.2f' % tot_dn,
            TOTUPP='%.1f' % tot_up_pct, TOTDNP='%.1f' % tot_dn_pct) if ACC_ON else {}))

FRAGMENTS = {
    'eq_inclusive': EQ_INCLUSIVE,
    'eq_fiducial': EQ_FIDUCIAL,
    'eq_uncertainty': EQ_UNCERTAINTY,
    'eq_numbers': EQ_NUMBERS,
}

# --------------------------------------------------------------- image pages
def legend(rows):
    """rows: [(symbol tex, meaning tex, value tex)]"""
    out = [r'\renewcommand{\arraystretch}{1.35}',
           r'\begin{tabular}{@{}l@{\hspace{1.1em}}>{\raggedright\arraybackslash}p{9.6cm}r@{}}']
    for sym, mean, val in rows:
        out.append(r'$%s$ & %s & %s \\' % (sym, mean, val))
    out.append(r'\end{tabular}')
    return '\n'.join(out)


def keybox(math, size=r'\Large'):
    return (r'\fcolorbox{cmsblue}{cmsblue!7}{\parbox{%.1fcm}{\centering\vspace{5pt}'
            r'%s $\displaystyle %s$\vspace{5pt}}}' % (BLOCK_CM - 0.6, size, math))


def page(title, body):
    return (r'\noindent\colorbox{cmsblue}{\parbox{%.1fcm}{\color{white}\bfseries\large'
            r'\vspace{2pt}%s\vspace{2pt}}}\par\vspace{8pt}' '\n%s\n' %
            (BLOCK_CM - 0.6, title, body))


IMAGES = {}

IMAGES['eq_inclusive'] = page(
    'Inclusive cross section from the signal strength',
    keybox(r'\sigma \;=\; \mu\,\sigma_{\mathrm{pred}}') + r'\par\vspace{10pt}' '\n'
    r'\input{tex_equations/eq_inclusive}' '\n\\vspace{2pt}\n'
    + legend([
        (r'\mu', 'fitted signal strength, $\\sigma/\\sigma_{\\mathrm{pred}}$ (standard fit)', mu),
        (r'\sigma_{\mathrm{pred}}', 'inclusive cross section the signal MC is normalised to',
         r'$%s\fb$' % sp),
        (r'\mathcal{L}', 'integrated luminosity (Run~2)', r'$%s\fbinv$' % L),
        (r'N_{\mathrm{reco}}^{\mathrm{MC}}', 'signal events expected in the signal regions', nmc),
        (r'\epsilon', 'acceptance $\\times$ reconstruction efficiency', r'$%s$' % eps_tex),
        (r'N_{\mathrm{reco}}^{\mathrm{fit}}', 'fitted signal yield, $\\mu N_{\\mathrm{reco}}^{\\mathrm{MC}}$', nfit),
    ]) + '\n' + r'\par\vspace{8pt}{\footnotesize The last equality is an identity: '
    r'$\sigma$ is $\mu\,\sigma_{\mathrm{pred}}$; $\epsilon$ only expresses it as an event yield.}')

_IMG_FID_ACC = lambda: page(
    'Fiducial cross section and its uncertainty',
    keybox(r'\sigma_{\mathrm{fid}} \;=\; r_{\mathrm{fid}}\;\sigma_{\mathrm{fid}}^{\mathrm{pred}}')
    + r'\par\vspace{10pt}' '\n'
    r'\input{tex_equations/eq_fiducial}' '\n\\vspace{6pt}\n'
    + legend([
        (r'r_{\mathrm{fid}}', 'signal strength of the fiducial-card fit', rf),
        (r'\sigma_{\mathrm{fid}}^{\mathrm{pred}}',
         'predicted fiducial cross section, $\\sigma_{\\mathrm{pred}}A$', r'$%s\fb$' % spf),
        (r'\delta A^{\pm}/A', 'relative acceptance uncertainty, $A=%s\\,^{+%s}_{-%s}$'
         % (A_, dAu_, dAd_), r'$^{+%.1f}_{-%.1f}\,\%%$' % (acc_up_pct, acc_dn_pct)),
        (r'\Delta r_{\mathrm{fid}}', 'fit uncertainty on $r_{\\mathrm{fid}}$, '
         '$\\Delta\\sigma_{\\mathrm{fid}}^{\\mathrm{fit}}/\\sigma_{\\mathrm{fid}}^{\\mathrm{pred}}$',
         r'$%.3f$' % implied_drf),
    ]) + '\n' + r'\par\vspace{10pt}' '\n'
    + (r'\fcolorbox{cmsblue}{cmsblue!7}{\parbox{%.1fcm}{\vspace{4pt}\centering '
       r'$\sigma_{\mathrm{fid}} = %s \pm %s\,(\mathrm{fit})\,^{+%.2f}_{-%.2f}\,(A)\ \mathrm{fb} '
       r'= %s\,^{+%.2f}_{-%.2f}\ \mathrm{fb}$\quad($^{+%.1f}_{-%.1f}\,\%%$)\vspace{4pt}}}'
       % (BLOCK_CM - 0.6, sigf, dsigf, acc_up, acc_dn, sigf, tot_up, tot_dn,
          tot_up_pct, tot_dn_pct)) + '\n'
    r'\par\vspace{10pt}' '\n'
    r'\begin{minipage}{%.1fcm}\small\raggedright' '\n'
    r'The fit uncertainty on $r_{\mathrm{fid}}$ excludes the signal-theory normalisation: in the '
    r'fiducial card the signal-theory nuisances are rescaled to keep the \emph{total signal yield '
    r'fixed}. The prediction $\sigma_{\mathrm{fid}}^{\mathrm{pred}}$ carries the acceptance '
    r'uncertainty (asymmetric), which is added in quadrature to the fit uncertainty on $\sigma_{\mathrm{fid}}$, Up and Down separately.' '\n'
    r'\end{minipage}' % (BLOCK_CM - 0.6))

IMAGES['eq_fiducial'] = page(
    'Fiducial cross section from the signal strength',
    keybox(r'\sigma_{\mathrm{fid}} \;=\; r_{\mathrm{fid}}\;\sigma_{\mathrm{fid}}^{\mathrm{pred}}')
    + r'\par\vspace{10pt}' '\n'
    r'\input{tex_equations/eq_fiducial}' '\n\\vspace{6pt}\n'
    + legend([
        (r'r_{\mathrm{fid}}', 'signal strength of the fiducial-card fit', rf),
        (r'\sigma_{\mathrm{fid}}^{\mathrm{pred}}', 'predicted fiducial cross section',
         r'$%s\fb$' % spf),
        (r'\Delta r_{\mathrm{fid}}', 'fit uncertainty on $r_{\mathrm{fid}}$, '
         '$\\Delta\\sigma_{\\mathrm{fid}}/\\sigma_{\\mathrm{fid}}^{\\mathrm{pred}}$',
         r'$%.3f$' % implied_drf),
    ]) + '\n' + r'\par\vspace{10pt}' '\n'
    r'\begin{minipage}{%.1fcm}\small\raggedright' '\n'
    r'In the fiducial card the signal-theory nuisances are rescaled so that the '
    r'\emph{total signal yield stays fixed}: they act on the BDT shape and channel migration, '
    r'but not on the overall normalisation. The theory uncertainty on '
    r'acceptance~$\times$~efficiency therefore belongs to the prediction '
    r'$\sigma_{\mathrm{fid}}^{\mathrm{pred}}$ and is \textbf{not} part of the '
    r'$\sigma_{\mathrm{fid}}$ uncertainty. The acceptance uncertainty of the prediction is '
    r'not yet propagated: no in/out-of-fiducial migration treatment exists in the single-POI fit.' '\n'
    r'\end{minipage}' % (BLOCK_CM - 0.6))

if ACC_ON:
    IMAGES['eq_fiducial'] = _IMG_FID_ACC()

IMAGES['eq_uncertainty'] = page(
    'Uncertainty propagation',
    r'\noindent\begin{minipage}{%.1fcm}\small Every row of the breakdown ($i$ = data statistics, '
    r'MC statistics, each systematic group, \dots) is the signal-strength row times the prediction; '
    r'relative uncertainties are unchanged by the conversion.\end{minipage}\par\vspace{8pt}' '\n'
    % (BLOCK_CM - 0.6) +
    r'\input{tex_equations/eq_uncertainty}' '\n\\vspace{6pt}\n'
    r'\fcolorbox{cmsblue}{cmsblue!7}{\parbox{%.1fcm}{\vspace{4pt}\small\centering '
    r'\textbf{Check with the current results:}\quad '
    r'$\sqrt{(%s\,\%%)^2-(%s\,\%%)^2} = %.1f\,\%%$ \;vs.\; reported fiducial %s\,\%% '
    r'\par\vspace{2pt}{\footnotesize ($%s\,\%%$ total relative uncertainty on $\mu$; '
    r'$%s\,\%%$ signal-theory normalisation; combined in quadrature, correlations ignored)}'
    r'\vspace{4pt}}}' % (BLOCK_CM - 0.6, rel_incl, rel_norm, rel_check, rel_fid,
                          rel_incl, rel_norm))

IMAGES['eq_numbers'] = page(
    'Worked evaluation with the current fit results',
    r'\input{tex_equations/eq_numbers}' '\n\\vspace{4pt}\n'
    r'{\footnotesize Inputs are shown rounded as in the tables, so the recomputed values can differ in the '
    r'last digit from the reported ones, which use the unrounded fit.}')


def build(name, body):
    wrap = (r'\documentclass[11pt]{article}' '\n'
            r'\usepackage[paperwidth=%dcm,paperheight=95cm,margin=0pt]{geometry}' '\n'
            % (BLOCK_CM * mt.SCALE + 6) + mt.PREAMBLE +
            r'\pagestyle{empty}\setlength{\parindent}{0pt}' '\n'
            r'\input{tex/cms_shims}' '\n'
            r'\definecolor{cmsblue}{RGB}{0,62,120}' '\n'
            r'\begin{document}' '\n'
            r'\noindent\scalebox{%d}{\begin{minipage}{%dcm}' '\n%s\n'
            r'\end{minipage}}' '\n'
            r'\end{document}' '\n') % (mt.SCALE, BLOCK_CM, body)
    wf = 'img_%s.tex' % name
    (mt.BUILD / wf).write_text(wrap)
    mt.run_latex('build/' + wf)
    pdf = mt.BUILD / ('img_%s.pdf' % name)
    raw = mt.BUILD / ('img_%s.png' % name)
    subprocess.run(['sips', '-s', 'format', 'png', str(pdf), '--out', str(raw)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mt.crop(raw, PNGD / (name + '.png'))
    print('  wrote png_equations/%s.png' % name)


def main():
    TEXD.mkdir(exist_ok=True)
    PNGD.mkdir(exist_ok=True)
    mt.BUILD.mkdir(exist_ok=True)
    (HERE / 'tex').mkdir(exist_ok=True)
    if not (HERE / 'tex' / 'cms_shims.tex').exists():
        (HERE / 'tex' / 'cms_shims.tex').write_text(mt.SHIMS)
    for name, tex in FRAGMENTS.items():
        (TEXD / (name + '.tex')).write_text(tex)
    for name, body in IMAGES.items():
        build(name, body)
    if '--keep-build' not in __import__('sys').argv:
        shutil.rmtree(mt.BUILD)
    print('done.')


if __name__ == '__main__':
    main()
