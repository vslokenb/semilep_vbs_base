#!/usr/bin/env python3
"""
make_tables.py -- turn the three fit-result blocks in results_raw.txt into
CMS-style LaTeX tables, one PDF with all three, and one PNG per table.

    python3 make_tables.py            # rebuild everything
    python3 make_tables.py --keep-build   # keep build/ (logs, aux files)

Outputs (next to this script):
    tex/cms_shims.tex          \\providecommand shims (no-ops under the CMS class)
    tex/table_mu.tex           Table 1: signal strength        -- \\begin{table}...
    tex/table_xsec.tex         Table 2: inclusive cross section
    tex/table_fid.tex          Table 3: fiducial cross section
    vbs_results_tables.tex/.pdf  the three tables in one article-class document
    png/table_*.png            one PNG per table (cropped, ~290 dpi)

Every number in the tables is parsed from results_raw.txt as a STRING and written
back unchanged (nothing is re-rounded or retyped). The one computation is a
consistency check of the "% of value" column against (|down|+|up|)/2 / central.

Style: CMS convention -- caption ABOVE the table (\\topcaption), horizontal rules
only (\\hline), no vertical rules. With the CMS classes (cms-tdr / cms-paper) just
\\input the three table_*.tex files; cms_shims.tex is only needed for plain LaTeX.

Needs pdflatex (BasicTeX is enough), sips (macOS) and PIL for the PNGs.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
RAW = HERE / 'results_raw.txt'
TEX = HERE / 'tex'
PNG = HERE / 'png'
BUILD = HERE / 'build'

# Acceptance of the fiducial region, from the acceptance study (NOT in results_raw.txt):
# sigma_fid^pred = sigma_pred * A carries this relative uncertainty, which is added in
# quadrature to the fiducial-fit uncertainty (the fit itself excludes it).
ACC, ACC_UP, ACC_DN = 0.0192, 0.0021, 0.0016    # A +ACC_UP / -ACC_DN
# OFF for now (the single-POI fit has no in/out-of-fiducial migration treatment yet):
# the fiducial table and images then show the fit uncertainty only. Set True to add
# the acceptance block and the combined total again.
INCLUDE_ACCEPTANCE = False

SCALE = 4            # PNG raster = scaled page, so text stays sharp (~288 dpi)
TABLE_WIDTH_CM = 17  # width of the typeset table block (label column is 57% of it)

# ------------------------------------------------------------------ typesetting
SPECIAL = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
           '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
           '~': r'\textasciitilde{}', '^': r'\^{}'}


def esc(s):
    return ''.join(SPECIAL.get(c, c) for c in s)


def _tt(m):
    return r'\texttt{' + esc(m.group(0)).replace(r'\_', r'\_\allowbreak{}') + '}'


# (pattern, replacement) -- applied in order BEFORE escaping, via placeholders
TOKENS = [
    (re.compile(r'norm_\*'), r'$\mathrm{norm}_{*}$'),
    (re.compile(r'sqrt\(total\^2 - shape\^2\)'),
     r'$\sqrt{\mathrm{total}^{2}-\mathrm{shape}^{2}}$'),
    (re.compile(r'C_rG C_GG\^-1 C_Gr'), r'$C_{rG}\,C_{GG}^{-1}\,C_{Gr}$'),
    (re.compile(r'sigma_pred'), r'$\sigma_{\mathrm{pred}}$'),
    (re.compile(r'sigma_fid'), r'$\sigma_{\mathrm{fid}}$'),
    (re.compile(r'(?<=\s)x(?=\s)'), r'$\times$'),
    (re.compile(r'\beps\b'), r'$\epsilon$'),
    (re.compile(r'\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b'), _tt),
]


def typeset(s):
    holes = []

    def stash(rep):
        def f(m):
            holes.append(rep(m) if callable(rep) else rep)
            return '\x00%d\x00' % (len(holes) - 1)
        return f

    for rx, rep in TOKENS:
        s = rx.sub(stash(rep), s)
    s = esc(s)
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    return re.sub('\x00(\\d+)\x00', lambda m: holes[int(m.group(1))], s)


# ------------------------------------------------------------------ parsing
RULE = re.compile(r'^-{20,}\s*$')
ROW = re.compile(r'^(\s*)(\S.*?)\s{2,}([+-]\d+\.\d+)\s+([+-]\d+\.\d+)\s+'
                 r'(\d+\.\d+)(?:\s+\[(.*?)\])?\s*$')


def parse_section(chunk):
    lines = chunk.strip('\n').split('\n')
    sec = {'title': lines[0].strip(), 'blocks': [], 'notes': []}

    m = re.search(r'result:\s*([\d.]+)\s+(-[\d.]+)/(\+[\d.]+)', chunk)
    if not m:
        raise SystemExit('no "result:" line in section: ' + sec['title'])
    sec['value'], sec['down'], sec['up'] = m.groups()

    def grab(pattern, key):
        mm = re.search(pattern, chunk)
        if mm:
            sec[key] = mm.group(1)

    grab(r'\n\s*L\s*=\s*([\d.]+)\s*fb', 'lumi')
    grab(r'sigma_pred\s*=\s*([\d.]+)\s*fb', 'sigma_pred')
    grab(r'N_reco\(MC\)\s*=\s*([\d.]+)\s*signal', 'nreco_mc')
    grab(r'eps\s*=\s*N_reco.*?=\s*([\d.]+e[+-]?\d+)', 'eps')
    grab(r'N_reco\(fit\)\s*=.*?=\s*([\d.]+)\s*->', 'nreco_fit')
    grab(r'sigma_fid\(pred\):\s*([\d.]+)\s*fb', 'sigma_fid_pred')
    grab(r'r_fid\s*:\s*([\d.]+)', 'r_fid')

    state, cur, raw_notes = 'pre', [], []
    for ln in lines[1:]:
        if state == 'pre':
            if ln.startswith('Source'):
                state = 'rows'
            continue
        if state == 'rows':
            if RULE.match(ln):
                if cur:
                    sec['blocks'].append(cur)
                    cur = []
                continue
            m = ROW.match(ln)
            if m:
                cur.append(dict(indent=len(m.group(1)), label=m.group(2),
                                down=m.group(3), up=m.group(4),
                                pct=m.group(5), note=m.group(6)))
            elif ln.strip():
                state = 'notes'
                raw_notes.append(ln)
            continue
        if ln.strip():
            raw_notes.append(ln)
    if cur:
        sec['blocks'].append(cur)

    # paragraphs: a non-indented line starts one; indented lines continue it;
    # a line starting with ',' continues a wrapped nuisance list
    paras = []
    for ln in raw_notes:
        if ln.startswith(',') and paras:
            paras[-1] += ln
        elif ln.strip().startswith('NOTE:'):
            paras.append(ln.strip())
        elif ln.startswith(' ') and paras:
            paras[-1] += ' ' + ln.strip()
        else:
            paras.append(ln.strip())
    sec['notes'] = paras
    return sec


def add_acceptance(sec):
    """Fiducial section: keep the fit rows as they are, relabel the first
    'Total' as the fit total, and append a block with the (asymmetric)
    acceptance uncertainty of the prediction and the total including it,
    fit and acceptance combined in quadrature separately for Up and Down."""
    val = float(sec['value'])
    fit = float(sec['up'])
    up_rel, dn_rel = ACC_UP / ACC, ACC_DN / ACC
    up_abs, dn_abs = up_rel * val, dn_rel * val
    tot_up = (fit ** 2 + up_abs ** 2) ** 0.5
    tot_dn = (fit ** 2 + dn_abs ** 2) ** 0.5
    sec.update(acc_up_rel=up_rel, acc_dn_rel=dn_rel, acc_up_abs=up_abs,
               acc_dn_abs=dn_abs, tot_up_abs=tot_up, tot_dn_abs=tot_dn,
               tot_up_rel=tot_up / val, tot_dn_rel=tot_dn / val)
    sec['blocks'][0][0]['label'] = 'Total (fit)'
    sec['blocks'].append([
        dict(indent=0, label='Acceptance uncertainty of the prediction',
             down='-%.3f' % dn_abs, up='+%.3f' % up_abs,
             pct='%.1f' % (50 * (up_rel + dn_rel)),
             note='A = %s +%s/-%s (external input; the fit excludes it), '
                  'i.e. +%.1f%% / -%.1f%% on the prediction'
                  % (ACC, ACC_UP, ACC_DN, 100 * up_rel, 100 * dn_rel),
             bold=False),
        dict(indent=0, label='Total including the acceptance uncertainty',
             down='-%.3f' % tot_dn, up='+%.3f' % tot_up,
             pct='%.1f' % (50 * (tot_up + tot_dn) / val),
             note='fit total and acceptance uncertainty in quadrature, '
                  'separately for Up and Down',
             bold=True),
    ])


def parse(path):
    chunks = [c for c in re.split(r'^=+\s*$', path.read_text(), flags=re.M)
              if c.strip()]
    if len(chunks) != 3:
        raise SystemExit('expected 3 sections in %s, found %d' % (path, len(chunks)))
    secs = [parse_section(c) for c in chunks]
    if INCLUDE_ACCEPTANCE:
        add_acceptance(secs[2])
    return secs


def validate(sec):
    """'% of value' must equal (|down|+|up|)/2 / central, to rounding."""
    val = float(sec['value'])
    bad = 0
    n = 0
    for blk in sec['blocks']:
        for r in blk:
            n += 1
            want = (abs(float(r['down'])) + abs(float(r['up']))) / 2 / val * 100
            if abs(want - float(r['pct'])) > 0.06:
                bad += 1
                print('  [warn] %-52s pct %s vs %.2f' % (r['label'][:52], r['pct'], want))
    print('  %-34s %d rows, %d inconsistent in "%% of value"'
          % (sec['title'][:34], n, bad))
    return bad


# ------------------------------------------------------------------ LaTeX
def _sym(down, up):
    return down.lstrip('-') == up.lstrip('+')


def is_sym(sec):
    """True when every uncertainty (result and all rows) is symmetric, as for a
    Hessian-based breakdown; then one +- column replaces Down/Up."""
    return (_sym(sec['down'], sec['up']) and
            all(_sym(r['down'], r['up']) for blk in sec['blocks'] for r in blk))


def pm(sec):
    if is_sym(sec):
        return r'%s\pm%s' % (sec['value'], sec['up'].lstrip('+'))
    return r'%s\,^{%s}_{%s}' % (sec['value'], sec['up'], sec['down'])


def row_tex(r, first, fn, sym):
    """fn: dict {remark text: footnote letter}, filled in row order."""
    lab = r['label']
    # rows flagged as overlapping the others are shown, but visibly non-additive
    gray = bool(r['note']) and r['note'].startswith('overlaps')
    if lab.startswith('[check]'):
        lab = 'Quadrature sum of the systematic rows (check)'
        gray = True
    if 'NOT INCLUDED' in lab:
        lab = lab.replace('NOT INCLUDED', 'not included')
        gray = True
    cell = typeset(lab)
    if r['note']:
        letter = fn.setdefault(r['note'], chr(ord('a') + len(fn)))
        cell += r'$^{\mathrm{%s}}$' % letter
    lvl = r['indent'] // 2
    if lvl:
        cell = r'\hspace{%dem}%s' % (lvl, cell)
    if sym:
        nums = [r'$\pm%s$' % r['up'].lstrip('+'), r['pct']]
    else:
        nums = [r'$%s$' % r['down'], r'$%s$' % r['up'], r['pct']]
    if first or r.get('bold'):
        cell = r'\bfseries ' + cell
        nums = [r'\bfseries ' + n for n in nums]
    if gray:
        cell = r'\textcolor{gray}{\itshape %s}' % cell
        nums = [r'\textcolor{gray}{%s}' % n for n in nums]
    return ' & '.join([cell] + nums) + r' \\'


def table_tex(sec, num, label, caption, unit):
    u = (' [%s]' % unit) if unit else ''
    sym = is_sym(sec)
    if sym:
        spec = r'>{\raggedright\arraybackslash}p{0.62\linewidth}rr'
        head = r'Source & Uncertainty%s & Relative (\%%) \\' % u
    else:
        spec = r'>{\raggedright\arraybackslash}p{0.57\linewidth}rrr'
        head = r'Source & Down%s & Up%s & Relative (\%%) \\' % (u, u)
    out = [
        r'\begin{table}[htbp]',
        r'\topcaption{%s}' % caption,
        r'\label{tab:%s}' % label,
        r'\centering',
        r'\renewcommand{\arraystretch}{1.12}',
        r'\begin{tabular}{%s}' % spec,
        r'\hline',
        head,
        r'\hline',
    ]
    first = True
    fn = {}
    for i, blk in enumerate(sec['blocks']):
        if i:
            out.append(r'\hline')
        for r in blk:
            out.append(row_tex(r, first, fn, sym))
            first = False
    # per-row remarks ("[from the fiducial card]", ...) become footnote letters
    foot = []
    for text, letter in fn.items():
        body = typeset(text)
        if text.startswith('sqrt'):
            body = 'computed as ' + body
        foot.append(r'$^{\mathrm{%s}}$~%s' % (letter, body))
    paras = (['; '.join(foot) + '.'] if foot else []) + \
            [typeset(p) for p in sec['notes']]
    out += [r'\hline', r'\end{tabular}', '',
            r'\vspace{4pt}',
            r'\begin{minipage}{0.97\linewidth}\footnotesize\raggedright']
    out.append(('\n' + r'\par\vspace{2pt}' + '\n').join(paras))
    out += [r'\end{minipage}', r'\end{table}', '']
    return '\n'.join(out)


SHIMS = r"""% CMS-style helper macros. Under the CMS classes (cms-tdr / cms-paper) these are
% already defined and \providecommand does nothing; for plain LaTeX they supply
% what the tables need. Requires amsmath (\text) and xcolor.
\providecommand{\fb}{\ensuremath{\,\text{fb}}}
\providecommand{\fbinv}{\ensuremath{\,\text{fb}^{-1}}}
\providecommand{\topcaption}{\caption}   % CMS puts table captions ABOVE the table
"""

PREAMBLE = r"""\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb,graphicx,xcolor,array}
"""


def main():
    keep = '--keep-build' in sys.argv
    secs = parse(RAW)
    print('Validating "% of value" column:')
    for s in secs:
        validate(s)

    s1, s2, s3 = secs
    cap1 = (r'Breakdown of the uncertainties on the signal strength '
            r'$\mu=\sigma/\sigma_{\mathrm{pred}}$ from the standard fit, '
            r'$\mu = %s$. The \textquotedblleft Relative\textquotedblright{} '
            r'column is %s divided by the central value.'
            % (pm(s1), 'the uncertainty' if is_sym(s1) else
               'the mean of the down and up uncertainties'))
    cap2 = (r'Breakdown of the uncertainties on the inclusive cross section '
            r'$\sigma=\mu\,\sigma_{\mathrm{pred}}$ from the standard fit, '
            r'$\sigma = %s$\fb, with $\mathcal{L}=%s$\fbinv, '
            r'$\sigma_{\mathrm{pred}}=%s$\fb, '
            r'$N_{\mathrm{reco}}^{\mathrm{MC}}=%s$ signal events, '
            r'$\epsilon=%s\times10^{%d}$ and '
            r'$N_{\mathrm{reco}}^{\mathrm{fit}}=%s$.'
            % (pm(s2), s2['lumi'], s2['sigma_pred'], s2['nreco_mc'],
               float(s2['eps'].split('e')[0]), int(s2['eps'].split('e')[1]),
               s2['nreco_fit']))
    cap3 = (r'Breakdown of the uncertainties on the fiducial cross section from '
            r'the fiducial-card fit, $\sigma_{\mathrm{fid}} = %s$\fb{} '
            r'(prediction $\sigma_{\mathrm{fid}}^{\mathrm{pred}}=%s$\fb, '
            r'$r_{\mathrm{fid}}=%s$). The signal-theory normalisation '
            r'uncertainty is not part of the fit.'
            % (pm(s3), s3['sigma_fid_pred'], s3['r_fid']))
    if INCLUDE_ACCEPTANCE:
        cap3 += (r' The last block adds the asymmetric acceptance uncertainty of '
                 r'the prediction ($\delta A/A=^{+%.1f}_{-%.1f}\,\%%$) in '
                 r'quadrature: $\sigma_{\mathrm{fid}} = %s\,^{+%.3f}_{-%.3f}$\fb.'
                 % (100 * s3['acc_up_rel'], 100 * s3['acc_dn_rel'], s3['value'],
                    s3['tot_up_abs'], s3['tot_dn_abs']))

    # eps in the paste is '4.019e-03' -> mantissa 4.019, exponent -3 (int('-03') == -3)
    TEX.mkdir(exist_ok=True)
    PNG.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    (TEX / 'cms_shims.tex').write_text(SHIMS)

    specs = [('table_mu', s1, 'mu', cap1, ''),
             ('table_xsec', s2, 'xsec', cap2, 'fb'),
             ('table_fid', s3, 'fid', cap3, 'fb')]
    for k, (name, sec, label, cap, unit) in enumerate(specs, 1):
        (TEX / (name + '.tex')).write_text(table_tex(sec, k, label, cap, unit))

    # ---- full document (all three tables, article class, plain LaTeX)
    doc = (r'\documentclass[11pt]{article}' '\n'
           r'\usepackage[margin=2cm]{geometry}' '\n' + PREAMBLE +
           r'\input{tex/cms_shims}' '\n'
           r'\begin{document}' '\n'
           r'\input{tex/table_mu}' '\n'
           r'\input{tex/table_xsec}' '\n'
           r'\input{tex/table_fid}' '\n'
           r'\end{document}' '\n')
    (HERE / 'vbs_results_tables.tex').write_text(doc)
    run_latex('vbs_results_tables.tex')
    shutil.copy(BUILD / 'vbs_results_tables.pdf', HERE / 'vbs_results_tables.pdf')

    # ---- one PNG per table: non-float, scaled page, rasterised, cropped
    for k, (name, *_rest) in enumerate(specs, 1):
        wrap = (r'\documentclass[11pt]{article}' '\n'
                r'\usepackage[paperwidth=%dcm,paperheight=95cm,margin=0pt]{geometry}'
                '\n' % (TABLE_WIDTH_CM * SCALE + 6) + PREAMBLE +
                r'\pagestyle{empty}\setlength{\parindent}{0pt}' '\n'
                r'\input{tex/cms_shims}' '\n'
                r'\renewenvironment{table}[1][]{\par}{\par}' '\n'
                r'\renewcommand{\topcaption}[1]{\refstepcounter{table}'
                r'\noindent\textbf{Table~\thetable:} #1\par\vspace{4pt}}' '\n'
                r'\setcounter{table}{%d}' '\n'
                r'\begin{document}' '\n'
                r'\noindent\scalebox{%d}{\begin{minipage}{%dcm}' '\n'
                r'\input{tex/%s}' '\n'
                r'\end{minipage}}' '\n'
                r'\end{document}' '\n') % (k - 1, SCALE, TABLE_WIDTH_CM, name)
        wf = 'png_%s.tex' % name
        (BUILD / wf).write_text(wrap)
        run_latex('build/' + wf)
        pdf = BUILD / ('png_%s.pdf' % name)
        raw_png = BUILD / ('png_%s.png' % name)
        subprocess.run(['sips', '-s', 'format', 'png', str(pdf), '--out', str(raw_png)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        crop(raw_png, PNG / (name + '.png'))
        print('  wrote png/%s.png' % name)

    if not keep:
        shutil.rmtree(BUILD)
    print('done.')


def run_latex(texfile):
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                        '-output-directory=build', texfile],
                       cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2500:])
        raise SystemExit('pdflatex failed on ' + texfile)


def crop(src, dst, pad=48):
    im = Image.open(src).convert('RGBA')
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    flat = Image.alpha_composite(bg, im).convert('RGB')
    box = ImageChops.difference(flat, Image.new('RGB', flat.size, (255, 255, 255))).getbbox()
    if box is None:
        raise SystemExit('rendered page is blank: ' + str(src))
    l, t, r, b = box
    flat = flat.crop((max(l - pad, 0), max(t - pad, 0),
                      min(r + pad, flat.width), min(b + pad, flat.height)))
    flat.save(dst, dpi=(72 * SCALE, 72 * SCALE))


if __name__ == '__main__':
    main()
