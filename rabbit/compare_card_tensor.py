#!/usr/bin/env python3
"""
compare_card_tensor.py -- check that a rabbit tensor (rabbit_text2hdf5.py output)
reproduces the Combine datacard it was converted from, bin by bin.

For every channel bin x process it compares:
  data      tensor data_obs              vs  the card's data_obs histogram
  nominal   tensor norm                  vs  template * rate / template integral
                                             (combine normalizes each template to
                                             the rate column)
  every systematic, Up and Down:
            tensor norm * exp(logk ...)   vs  variation template * the same
                                             rate/integral factor
            (lnN: nominal * kappa; rateParam: nominal * --rate-param-kappa^+-1,
             the converter's unconstrained-lnN representation)
and reports everything outside tolerance, plus:
  - systematics present on only one side,
  - tensor variations where the card has '-',
  - bins the multiplicative (log-kappa) tensor cannot encode: nominal <= 0 with a
    variation that differs from it (combine's additive morphing can represent these).

The hlogk layout and the sign convention of its asymmetric part are NOT assumed:
every candidate is scored against the card (the symmetric lnN rows pin the layout),
the scores are printed, and the best one is used.

Run in the rabbit env (h5py, hdf5plugin, uproot, numpy):
  python3 compare_card_tensor.py datacard.txt test_rate_param_sym.hdf5
"""
import argparse
import fnmatch
import os
import sys

import numpy as np
import h5py

try:
    import hdf5plugin  # noqa: F401 -- registers the compression filters rabbit writes with
except ImportError:
    print('[warn] hdf5plugin not importable; compressed tensor datasets will not read')
import uproot

KINDS = ('lnN', 'shape', 'shapeN', 'shapeN2', 'shape?', 'lnU')


# ---------------------------------------------------------------------------
# Datacard side
# ---------------------------------------------------------------------------

def parse_card(path):
    shapes, binrows, procrows, rates, nuis, rateparams = [], [], [], None, [], []
    for raw in open(path):
        line = raw.split('#')[0].strip()
        if not line or line.startswith('-'):
            continue
        t = line.split()
        key = t[0]
        if key in ('imax', 'jmax', 'kmax', 'observation'):
            continue
        if key == 'shapes':
            shapes.append(t[1:])
        elif key == 'bin':
            binrows.append(t[1:])
        elif key == 'process':
            procrows.append(t[1:])
        elif key == 'rate':
            rates = [float(x) for x in t[1:]]
        elif len(t) >= 3 and t[1] in KINDS:
            nuis.append((t[0], t[1], t[2:]))
        elif len(t) >= 4 and t[1] == 'rateParam':
            rateparams.append((t[0], t[2], t[3]))
        # autoMCStats, group, param, ... are not part of this comparison
    if len(binrows) < 2 or len(procrows) < 2 or rates is None:
        sys.exit(f'ERROR: could not parse the bin/process/rate block of {path}')

    def numeric(row):
        try:
            [int(x) for x in row]
            return True
        except ValueError:
            return False

    names = procrows[1] if numeric(procrows[0]) else procrows[0]
    cols = list(zip(binrows[1], names, rates))
    return dict(channels=binrows[0], cols=cols, shapes=shapes,
                nuis=nuis, rateparams=rateparams)


class Shapes:
    """Resolve and cache templates exactly as the card's shapes lines specify."""

    def __init__(self, specs, carddir, mass):
        self.specs, self.dir, self.mass = specs, carddir, mass
        self.files, self.cache = {}, {}

    def _spec(self, proc, chan):
        best, bestscore = None, -1
        for s in self.specs:
            if fnmatch.fnmatchcase(proc, s[0]) and fnmatch.fnmatchcase(chan, s[1]):
                score = 2 * (s[0] != '*') + (s[1] != '*')
                if score > bestscore:
                    best, bestscore = s, score
        if best is None:
            sys.exit(f'ERROR: no shapes line matches process {proc!r} channel {chan!r}')
        return best

    def get(self, proc, chan, syst=None):
        s = self._spec(proc, chan)
        pat = s[3] if syst is None else (s[4] if len(s) > 4 else None)
        if pat is None:
            return None
        key = (pat.replace('$CHANNEL', chan).replace('$PROCESS', proc)
                  .replace('$SYSTEMATIC', syst or '').replace('$MASS', self.mass))
        path = s[2].replace('$MASS', self.mass)
        if not os.path.isabs(path):
            path = os.path.join(self.dir, path)
        ck = (path, key)
        if ck not in self.cache:
            if path not in self.files:
                self.files[path] = uproot.open(path)
            try:
                h = self.files[path][key]
                self.cache[ck] = (np.asarray(h.values(), dtype=np.float64),
                                  np.asarray(h.variances(), dtype=np.float64))
            except KeyError:
                self.cache[ck] = None
        return self.cache[ck]


# ---------------------------------------------------------------------------
# Tensor side
# ---------------------------------------------------------------------------

def read_tensor(path):
    f = h5py.File(path, 'r')
    keys = sorted(f.keys())

    def get(name):
        if name not in f:
            sys.exit(f'ERROR: dataset {name!r} not in {path}\n       keys: {keys}')
        return f[name][()]

    def dec(a):
        return [x.decode() if isinstance(x, bytes) else str(x) for x in np.ravel(a)]

    procs, systs = dec(get('hprocs')), dec(get('hsysts'))
    data = np.asarray(get('hdata_obs'), dtype=np.float64).ravel()
    nb, npr, ns = len(data), len(procs), len(systs)
    norm = np.asarray(get('hnorm'), dtype=np.float64).ravel()
    if norm.size != nb * npr:
        sys.exit(f'ERROR: hnorm has {norm.size} entries, expected {nb} bins x {npr} procs '
                 f'(sparse tensor? reconvert without --sparse)')
    norm = norm.reshape(nb, npr)
    lk = np.asarray(get('hlogk'), dtype=np.float64).ravel()
    sumw2 = np.asarray(f['hsumw2'][()], dtype=np.float64).ravel() if 'hsumw2' in f else None
    return dict(keys=keys, procs=procs, systs=systs, data=data, norm=norm,
                logk=lk, sumw2=sumw2, nb=nb, npr=npr, ns=ns)


def logk_layouts(lk, nb, npr, ns):
    n3 = nb * npr * ns
    out = {}
    if lk.size == n3:
        a = lk.reshape(nb, npr, ns)
        out['symmetric [bin,proc,syst]'] = (a, np.zeros_like(a))
    elif lk.size == 2 * n3:
        a = lk.reshape(nb, npr, 2, ns)
        out['[bin,proc,2,syst]'] = (a[:, :, 0, :], a[:, :, 1, :])
        a = lk.reshape(nb, npr, ns, 2)
        out['[bin,proc,syst,2]'] = (a[..., 0], a[..., 1])
        a = lk.reshape(2, nb, npr, ns)
        out['[2,bin,proc,syst]'] = (a[0], a[1])
    else:
        sys.exit(f'ERROR: hlogk has {lk.size} entries; expected {n3} (symmetric) or '
                 f'{2 * n3} (asymmetric) for {nb} bins x {npr} procs x {ns} systs')
    return out


def tensor_variations(norm, avg, hd, sign):
    # combinetf convention: logkup = log(up/nom), logkdown = -log(down/nom),
    # stored as avg = (logkup+logkdown)/2 and halfdiff = (logkup-logkdown)/2.
    # `sign` lets the halfdiff sign convention be tested rather than assumed.
    nom = norm[:, :, None]
    up = nom * np.exp(avg + sign * hd)
    dn = nom * np.exp(-(avg - sign * hd))
    return up, dn


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('card')
    ap.add_argument('tensor')
    ap.add_argument('--rate-param-kappa', type=float, default=1.01,
                    help='the --rateParamKappa used for the conversion (converter default 1.01)')
    ap.add_argument('--mass', default='125.38', help='$MASS value (converter default 125.38)')
    ap.add_argument('--rtol', type=float, default=1e-5)
    ap.add_argument('--atol', type=float, default=1e-6, help='absolute tolerance, events')
    ap.add_argument('--top', type=int, default=15, help='worst entries to list per check')
    ap.add_argument('--all', action='store_true', help='print every systematic, not only failures')
    args = ap.parse_args()

    card = parse_card(args.card)
    shp = Shapes(card['shapes'], os.path.dirname(os.path.abspath(args.card)), args.mass)
    T = read_tensor(args.tensor)
    nb, npr, ns = T['nb'], T['npr'], T['ns']
    print(f'tensor: {nb} bins, {npr} processes, {ns} systematics; datasets: {T["keys"]}')

    # ---- channel -> tensor bin range, in card order ---------------------------
    offs, o = {}, 0
    for ch in card['channels']:
        d = shp.get('data_obs', ch)
        if d is None:
            sys.exit(f'ERROR: no data_obs template for channel {ch}')
        offs[ch] = slice(o, o + len(d[0]))
        o += len(d[0])
    if o != nb:
        sys.exit(f'ERROR: card channels sum to {o} bins, tensor has {nb}; '
                 f'channel sizes: { {c: s.stop - s.start for c, s in offs.items()} }')

    n_fail = 0

    # ---- data ------------------------------------------------------------------
    cdata = np.concatenate([shp.get('data_obs', ch)[0] for ch in card['channels']])
    dd = np.abs(T['data'] - cdata)
    bad = dd > args.atol + args.rtol * np.abs(cdata)
    print(f'\n[data]  max |diff| = {dd.max():.3g}  ({bad.sum()} bins outside tolerance)')
    if bad.any():
        n_fail += int(bad.sum())
        for i in np.where(bad)[0][:args.top]:
            print(f'    bin {i}: tensor {T["data"][i]:.6g}  card {cdata[i]:.6g}')

    # ---- nominal (and the per-column normalization factor) -------------------------
    pidx = {p: i for i, p in enumerate(T['procs'])}
    sidx = {s: i for i, s in enumerate(T['systs'])}
    exp_nom = np.zeros((nb, npr))
    exp_var = np.zeros((nb, npr))
    colinfo = []  # (ch, proc, slice, pi, scale)
    missing_procs = set()
    for ch, proc, rate in card['cols']:
        if proc not in pidx:
            missing_procs.add(proc)
            continue
        nom = shp.get(proc, ch)
        if nom is None:
            sys.exit(f'ERROR: nominal template missing for {ch}/{proc}')
        integ = nom[0].sum()
        scale = rate / integ if integ != 0 else np.nan
        sl, pi = offs[ch], pidx[proc]
        exp_nom[sl, pi] = nom[0] * scale
        exp_var[sl, pi] = nom[1] * scale ** 2
        colinfo.append((ch, proc, sl, pi, scale))
    if missing_procs:
        n_fail += len(missing_procs)
        print(f'\n[processes] in card but NOT in tensor: {sorted(missing_procs)}')
    extra_procs = set(T['procs']) - {p for _, p, _ in card['cols']}
    if extra_procs:
        print(f'[processes] in tensor but not in card: {sorted(extra_procs)}')

    nd = np.abs(T['norm'] - exp_nom)
    bad = nd > args.atol + args.rtol * np.abs(exp_nom)
    print(f'\n[nominal]  max |diff| = {nd.max():.3g}  ({bad.sum()} bin x process entries outside tolerance)')
    if bad.any():
        n_fail += int(bad.sum())
        order = np.argsort(-nd[bad])
        for k in order[:args.top]:
            b, p = np.argwhere(bad)[k]
            print(f'    bin {b} {T["procs"][p]}: tensor {T["norm"][b, p]:.6g}  card {exp_nom[b, p]:.6g}')

    # ---- expected variations from the card ----------------------------------------
    exp_up = np.repeat(exp_nom[:, :, None], ns, axis=2)   # inactive entries: no variation
    exp_dn = exp_up.copy()
    active = np.zeros((nb, npr, ns), dtype=bool)
    kind_of = {}
    lnN_sym = np.zeros((nb, npr, ns), dtype=bool)          # pins the hlogk layout
    lnN_logk = np.zeros((nb, npr, ns))
    missing_systs, notes = [], []
    col_by_key = {(ch, proc): (sl, pi, scale) for ch, proc, sl, pi, scale in colinfo}

    for name, kind, vals in card['nuis']:
        if name not in sidx:
            missing_systs.append(name)
            continue
        si = sidx[name]
        kind_of[name] = kind
        for (ch, proc, _), v in zip(card['cols'], vals):
            if v in ('-', '0') or (ch, proc) not in col_by_key:
                continue
            sl, pi, scale = col_by_key[(ch, proc)]
            nom = exp_nom[sl, pi]
            use_lnN = kind in ('lnN', 'lnU')
            if kind == 'shape?':
                use_lnN = shp.get(proc, ch, name + 'Up') is None
            if use_lnN:
                if '/' in v:
                    kd, ku = (float(x) for x in v.split('/'))
                else:
                    ku = float(v)
                    kd = 1.0 / ku
                    lnN_sym[sl, pi, si] = True
                    lnN_logk[sl, pi, si] = np.log(ku)
                exp_up[sl, pi, si], exp_dn[sl, pi, si] = nom * ku, nom * kd
            else:
                if float(v) != 1.0:
                    notes.append(f'{name}: shape scaled by {v} on {ch}/{proc} -- not compared')
                    continue
                up, dn = shp.get(proc, ch, name + 'Up'), shp.get(proc, ch, name + 'Down')
                if up is None or dn is None:
                    notes.append(f'{name}: Up/Down template missing for {ch}/{proc}')
                    continue
                exp_up[sl, pi, si], exp_dn[sl, pi, si] = up[0] * scale, dn[0] * scale
            active[sl, pi, si] = True

    k = args.rate_param_kappa
    for name, binpat, procpat in card['rateparams']:
        if name not in sidx:
            missing_systs.append(f'{name} (rateParam)')
            continue
        si = sidx[name]
        kind_of[name] = 'rateParam'
        for (ch, proc), (sl, pi, _) in col_by_key.items():
            if fnmatch.fnmatchcase(ch, binpat) and fnmatch.fnmatchcase(proc, procpat):
                nom = exp_nom[sl, pi]
                exp_up[sl, pi, si], exp_dn[sl, pi, si] = nom * k, nom / k
                active[sl, pi, si] = True
                lnN_sym[sl, pi, si] = True
                lnN_logk[sl, pi, si] = np.log(k)

    if missing_systs:
        n_fail += len(missing_systs)
        print(f'\n[systematics] in card but NOT in tensor ({len(missing_systs)}): {missing_systs}')
    extra = sorted(set(T['systs']) - set(kind_of))
    if extra:
        print(f'[systematics] in tensor but not in card ({len(extra)}): {extra}')
    for n in notes[:args.top]:
        print(f'    [note] {n}')

    # ---- choose the hlogk layout / sign convention by agreement with the card -------
    pos = (T['norm'][:, :, None] > 0) & active
    layouts = logk_layouts(T['logk'], nb, npr, ns)
    scores = []
    for lname, (avg, hd) in layouts.items():
        for sign in (+1, -1):
            if np.all(hd == 0) and sign == -1:
                continue
            tu, td = tensor_variations(T['norm'], avg, hd, sign)
            ok = pos & (exp_up > 0) & (exp_dn > 0)
            s_lnN = (np.median(np.abs(avg[lnN_sym] - lnN_logk[lnN_sym]))
                     if lnN_sym.any() else np.nan)
            s_all = (np.median(np.abs(np.log(tu[ok] / exp_up[ok])) +
                               np.abs(np.log(td[ok] / exp_dn[ok]))) if ok.any() else np.inf)
            scores.append((s_all, s_lnN, lname, sign))
            print(f'[layout] {lname:24s} halfdiff sign {sign:+d}:  '
                  f'median |log ratio| {s_all:.3g}   lnN-row check {s_lnN:.3g}')
    s_all, s_lnN, lname, sign = min(scores, key=lambda x: (x[0], x[1]))
    print(f'[layout] using {lname}, halfdiff sign {sign:+d}')
    avg, hd = layouts[lname]
    tu, td = tensor_variations(T['norm'], avg, hd, sign)

    # ---- variation checks ---------------------------------------------------------
    # 1) entries the log-kappa representation cannot hold
    unrep = active & (T['norm'][:, :, None] <= 0) & (
        (np.abs(exp_up - exp_nom[:, :, None]) > args.atol) |
        (np.abs(exp_dn - exp_nom[:, :, None]) > args.atol))
    if unrep.any():
        print(f'\n[unrepresentable] {unrep.sum()} active entries have nominal <= 0 but a '
              f'variation that differs from it (combine can morph these, a log-kappa tensor cannot):')
        for b, p, s in np.argwhere(unrep)[:args.top]:
            print(f'    bin {b} {T["procs"][p]} {T["systs"][s]}: nom {T["norm"][b, p]:.4g} '
                  f'card up {exp_up[b, p, s]:.4g} down {exp_dn[b, p, s]:.4g}')

    # 2) tensor carries a variation where the card has none
    ghost = (~active) & ((np.abs(avg) > 1e-9) | (np.abs(hd) > 1e-9))
    if ghost.any():
        n_fail += int(ghost.sum())
        print(f'\n[ghost] {ghost.sum()} entries carry a tensor variation where the card has "-":')
        for b, p, s in np.argwhere(ghost)[:args.top]:
            print(f'    bin {b} {T["procs"][p]} {T["systs"][s]}: avg {avg[b, p, s]:.3g} halfdiff {hd[b, p, s]:.3g}')

    # 3) the comparison itself, per systematic
    comp = pos
    du = np.where(comp, np.abs(tu - exp_up), 0.0)
    ddn = np.where(comp, np.abs(td - exp_dn), 0.0)
    badu = comp & (du > args.atol + args.rtol * np.abs(exp_up))
    badd = comp & (ddn > args.atol + args.rtol * np.abs(exp_dn))
    print(f'\n[variations] {comp.sum()} active entries compared; '
          f'{badu.sum()} Up and {badd.sum()} Down outside tolerance')
    rows = []
    for name, si in sidx.items():
        if name not in kind_of:
            continue
        na = int(comp[:, :, si].sum())
        relu = (du[:, :, si] / np.maximum(np.abs(exp_up[:, :, si]), 1e-12))[comp[:, :, si]]
        reld = (ddn[:, :, si] / np.maximum(np.abs(exp_dn[:, :, si]), 1e-12))[comp[:, :, si]]
        nbad = int(badu[:, :, si].sum() + badd[:, :, si].sum())
        rows.append((nbad, name, kind_of[name], na,
                     relu.max() if relu.size else 0.0, reld.max() if reld.size else 0.0))
    rows.sort(key=lambda r: (-r[0], -max(r[4], r[5])))
    print(f'    {"systematic":45s} {"kind":9s} {"active":>6s} {"max rel Up":>11s} {"max rel Dn":>11s} {"bad":>4s}')
    for nbad, name, kind, na, mu, md in rows:
        if nbad or args.all:
            print(f'    {name:45s} {kind:9s} {na:6d} {mu:11.3g} {md:11.3g} {nbad:4d}')
    n_fail += int(badu.sum() + badd.sum())
    if badu.any() or badd.any():
        worst = np.argwhere(badu | badd)
        mag = np.maximum(du, ddn)[badu | badd]
        print('    worst entries:')
        for k_ in np.argsort(-mag)[:args.top]:
            b, p, s = worst[k_]
            print(f'      bin {b} {T["procs"][p]} {T["systs"][s]}: '
                  f'Up tensor {tu[b, p, s]:.6g} card {exp_up[b, p, s]:.6g} | '
                  f'Down tensor {td[b, p, s]:.6g} card {exp_dn[b, p, s]:.6g}')

    # ---- MC statistics ------------------------------------------------------------
    if T['sumw2'] is not None:
        sw = T['sumw2']
        ref = exp_var.ravel() if sw.size == nb * npr else exp_var.sum(axis=1)
        if sw.size == ref.size:
            rd = np.abs(sw - ref) / np.maximum(np.abs(ref), 1e-12)
            print(f'\n[sumw2] max rel diff {rd.max():.3g} '
                  f'({(rd > args.rtol).sum()} of {rd.size} entries above rtol)')
        else:
            print(f'\n[sumw2] tensor has {sw.size} entries; not comparable to {nb}x{npr}')
    else:
        print('\n[sumw2] no hsumw2 dataset in the tensor (bin-by-bin stats not stored?)')

    print(f'\nRESULT: {"IDENTICAL within tolerance" if n_fail == 0 else f"{n_fail} discrepancies"}'
          f'{"" if not unrep.any() else f" (+{int(unrep.sum())} unrepresentable entries, see above)"}')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
