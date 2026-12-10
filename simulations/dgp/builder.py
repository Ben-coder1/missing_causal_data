"""Scenario builder: true nuisances in, a ready-to-run scenario out.

A scenario is defined by its true nuisances:

    covariates   p(U, L) as an ordered list of Var(name, role, dist). The
                 builder draws them in order, so each dist may use the
                 variables listed before it. Roles:
                     'U'    unmeasured: used to draw the data, then dropped
                     'L_O'  always observed
                     'L_M'  can be missing; list order is the TMLE-B order
    exposure     the true law of A given the covariates (a Bernoulli dist)
    outcome      the true law of Y given A and L (any dist with a mean)
    structure    which missingness structure, as in the paper:
                     'joint' (Scenario I, MAR):  one R for {A, L_M}
                     'A'     (Scenario II, I_A): R_L for all of L_M, then R_A
                     'B'     (Scenario III, I_B): R_L1, ..., R_Lq, then R_A
    missingness  {indicator name: Bernoulli dist}, P(observed = 1 | ...)

Every dist declares the variables it uses (`uses=`). At draw time a dist
can read only those, so the declarations are always true, and the builder
uses them to check the identifying assumption (see `check_identification`)
and to find which covariates the truth depends on.

    sc = Scenario('D1-I', covariates=[...], exposure=..., outcome=...,
                  structure='joint', missingness={'R': ...})
    data = sc.simulate(rng, n)     # ObservedData, as every method expects
    sc(rng, n)                     # same thing (scenarios are callables)
    sc.truth(target_exposure=1)    # E(Y^a): exact if the covariates the
                                   # outcome depends on are all discrete,
                                   # otherwise Monte Carlo
    sc.truth_details(target_exposure=1)  # value, method, Monte Carlo SE
    sc.diagnostics()               # missing shares, probability ranges

Draw order is covariates, A, missingness indicators (in structure order),
then Y. If an indicator uses Y (only possible with check=False, since ICE,
IPW and TMLE are not valid then), Y is drawn before the indicators.
"""

import itertools
from dataclasses import dataclass

import numpy as np

from .common import ObservedData

ROLES = ('U', 'L_O', 'L_M')
STRUCTURES = {'joint': 'joint', 'MAR': 'joint', 'I': 'joint',
              'A': 'A', 'I_A': 'A', 'B': 'B', 'I_B': 'B'}
RESERVED = ('A', 'Y', 'R', 'R_A', 'R_L')
EXACT_TRUTH_MAX_CELLS = 2 ** 22


class ScenarioError(ValueError):
    """A scenario definition that cannot be built."""


class IdentificationError(ScenarioError):
    """The declared dependencies break the structure's identifying assumption."""


class UndeclaredDependency(ScenarioError):
    """A dist read a variable it did not declare in `uses`."""


# ---------------------------------------------------------------- dists
class _View:
    """Read-only access to the declared variables: c.L_O or c['L_O']; c.n.

    Reading a variable outside `allowed` raises UndeclaredDependency, so a
    dist's `uses` declaration is always complete.

    Keyword arguments:
    data -- dict of drawn variables by name, each an (n,) array.
    allowed -- the names the reader declared in `uses`.
    owner -- the reader's name, for error messages (a covariate, 'A', an
        indicator or 'outcome').
    n -- number of rows; available as c.n.
    """

    def __init__(self, data, allowed, owner, n):
        self._data, self._allowed, self._owner, self.n = data, allowed, owner, n

    def __getitem__(self, name):
        if name not in self._allowed:
            raise UndeclaredDependency(
                f'{self._owner} reads {name!r} but declares uses={tuple(self._allowed)}.')
        return self._data[name]

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return self[name]


def _evaluate(value, view, n):
    """A dist parameter as an (n,) float array.

    Keyword arguments:
    value -- a number, an array that broadcasts to (n,), or a function of the
        view returning one.
    view -- the _View the function reads.
    n -- number of rows.

    Returns:
    (n,) read-only float array (np.broadcast_to); copy it before writing.
    """
    out = value(view) if callable(value) else value
    return np.broadcast_to(np.asarray(out, dtype=float), (n,))


class Dist:
    """Base class for a variable's law. `uses` names the variables it reads.

    Subclasses implement sample(rng, c) -> (c.n,) array and, to serve as an
    outcome, mean(c) -> (c.n,) array. `discrete` marks laws with a finite
    `support`, which the exact truth enumerates.

    Keyword arguments:
    uses -- a name or a tuple of names: the earlier variables this law may
        read (covariates, 'A', 'Y' or indicators). A single string is one
        name, not a sequence of characters (default ()).
    """
    discrete = False

    def __init__(self, uses=()):
        if isinstance(uses, str):
            uses = (uses,)
        self.uses = tuple(uses)

    def sample(self, rng, covariates):
        """Draw c.n values given the declared variables in view c."""
        raise NotImplementedError

    def mean(self, covariates):
        """E(variable | declared variables) for each row; raises if not closed-form."""
        raise NotImplementedError(f'{type(self).__name__} has no closed-form mean.')


class Bernoulli(Dist):
    """Ber(p): draws 0. or 1. (floats).

        Bernoulli(lambda c: expit(1 - 4 * c.U1 + c.U2), uses=('U1', 'U2'))

    Keyword arguments:
    p -- P(value = 1): a number, or a function of the view c returning an (n,)
        array. Values outside [0, 1] or non-finite raise ScenarioError when
        evaluated.
    uses -- the variables p reads (default ()).
    """
    discrete = True
    support = (0., 1.)

    def __init__(self, p, uses=()):
        super().__init__(uses)
        self.p = p

    def prob(self, covariates):
        """(c.n,) P(value = 1); raises ScenarioError outside [0, 1]."""
        p = _evaluate(self.p, covariates, covariates.n)
        if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
            raise ScenarioError('Bernoulli probabilities must lie in [0, 1]; '
                                f'got values from {np.min(p):.3g} to {np.max(p):.3g}.')
        return p

    def sample(self, rng, covariates):
        """(c.n,) draws, 0. or 1."""
        return (rng.random(covariates.n) < self.prob(covariates)).astype(float)

    def pmf(self, value, covariates):
        """(c.n,) P(variable = value) for value 0 or 1 (an array of 0/1 per row)."""
        p = self.prob(covariates)
        return np.where(value == 1, p, 1 - p)

    def mean(self, covariates):
        """(c.n,) mean, which is P(value = 1)."""
        return self.prob(covariates)


class Normal(Dist):
    """N(mean, sd^2), a continuous law (truths that depend on it are Monte Carlo).

    Keyword arguments:
    mean -- a number or a function of the view c returning (n,) means (default 0.).
    sd -- standard deviation (not variance): a number or a function of c (default 1.).
    uses -- the variables mean and sd read (default ()).
    """

    def __init__(self, mean=0., sd=1., uses=()):
        super().__init__(uses)
        self.mu, self.sd = mean, sd

    def sample(self, rng, covariates):
        """(c.n,) normal draws."""
        return _evaluate(self.mu, covariates, covariates.n) + _evaluate(
            self.sd, covariates, covariates.n
        ) * rng.standard_normal(covariates.n)

    def mean(self, covariates):
        """(c.n,) means."""
        return _evaluate(self.mu, covariates, covariates.n)


class Custom(Dist):
    """Any sampler, treated as continuous (truths that depend on it are Monte Carlo).

    Keyword arguments:
    sample -- function (rng, c) -> array of length c.n, where rng is a numpy
        Generator and c the view of the declared variables.
    uses -- the variables sample (and mean) read (default ()).
    mean -- E(variable | declared variables): a number or a function of c.
        Needed only to use the dist as an outcome (default None: no mean).
    """

    def __init__(self, sample, uses=(), mean=None):
        super().__init__(uses)
        self._sample, self._mean = sample, mean

    def sample(self, rng, covariates):
        """(c.n,) draws from the given sampler."""
        return np.asarray(self._sample(rng, covariates), dtype=float)

    def mean(self, covariates):
        """(c.n,) means from the given mean; raises NotImplementedError without one."""
        if self._mean is None:
            return super().mean(covariates)
        return _evaluate(self._mean, covariates, covariates.n)


@dataclass(frozen=True)
class Var:
    """One covariate: its name, its role ('U', 'L_O' or 'L_M') and its law."""
    name: str
    role: str
    dist: Dist


# ------------------------------------------------------------- scenario
class Scenario:
    """A data-generating process defined by its true nuisances (see the module docstring).

    Construction checks the definition and, with check=True, the
    identifying assumption (check_identification); positivity is checked on
    the first simulate call. A bad definition raises ScenarioError,
    IdentificationError or UndeclaredDependency.

    Keyword arguments:
    name -- the scenario's name, e.g. 'D2-IA'; stored in meta['scenario'].
    covariates -- ordered list of Var(name, role, dist), drawn in order. Needs
        at least one 'L_O' and one 'L_M'; names must be unique and may not be
        A, Y, R, R_A, R_L or start with R_L. L_M covariates become the L_M
        columns in list order (the TMLE-B order).
    exposure -- Bernoulli law of A; may use covariates only.
    outcome -- law of Y (any Dist with a mean); may use covariates and A.
    structure -- 'joint' (aliases 'MAR', 'I'), 'A' ('I_A') or 'B' ('I_B').
    missingness -- {indicator: Bernoulli}, the probability that the
        variable(s) are OBSERVED. Keys must be exactly: 'R' for 'joint';
        'R_L' and 'R_A' for 'A'; 'R_L1', ..., 'R_Lq' and 'R_A' for 'B', with
        q the number of L_M covariates and R_Lk for the k-th L_M. An
        indicator may use covariates, A, Y and indicators earlier in that
        order.
    meta -- extra entries merged into meta, e.g. family facts the working
        models read (default None).
    check -- check identification now and positivity at the first
        simulate; False builds a scenario that breaks them on purpose
        (default True).
    """

    def __init__(self, name, covariates, exposure, outcome, structure,
                 missingness, meta=None, check=True):
        self.name = name
        self.covariates = list(covariates)
        self.exposure, self.outcome = exposure, outcome
        if structure not in STRUCTURES:
            raise ScenarioError(f'Unknown structure {structure!r}; choose from {sorted(STRUCTURES)}.')
        self.structure = STRUCTURES[structure]
        self.missingness = dict(missingness)
        self.extra_meta = dict(meta or {})
        self._truth_cache = {}

        self._check_definition()
        self.order = self._indicator_order()
        self._check_indicator_uses()
        self.y_first = any('Y' in self.missingness[r].uses for r in self.order)
        self._positivity_pending = check
        if check:
            self.check_identification()

    # ---- names
    @property
    def names(self):
        """Covariate names in draw order (U's included)."""
        return [v.name for v in self.covariates]

    def _role(self, role):
        """Covariate names with this role ('U', 'L_O' or 'L_M'), in draw order."""
        return [v.name for v in self.covariates if v.role == role]

    @property
    def observed_confounder_names(self):
        """Names of the always-observed covariates (the L_O columns, in order)."""
        return self._role('L_O')

    @property
    def missing_confounder_names(self):
        """Names of the covariates that can be missing (the L_M columns, in order)."""
        return self._role('L_M')

    @property
    def unmeasured_names(self):
        """Names of the unmeasured covariates (dropped from ObservedData)."""
        return self._role('U')

    @property
    def confounder_names(self):
        """Names of every measured covariate (L_O and L_M), in draw order."""
        return [v.name for v in self.covariates if v.role != 'U']

    def _indicator_order(self):
        """The indicator names the structure needs, in draw order (R_A last)."""
        if self.structure == 'joint':
            return ['R']
        if self.structure == 'A':
            return ['R_L', 'R_A']
        return [f'R_L{k}' for k in range(1, len(self.missing_confounder_names) + 1)] + ['R_A']

    # ---- definition checks
    def _check_definition(self):
        """Raise ScenarioError for bad names, roles, dists, uses or indicator keys."""
        names = self.names
        if len(set(names)) != len(names):
            raise ScenarioError('Covariate names must be unique.')
        for v in self.covariates:
            if v.role not in ROLES:
                raise ScenarioError(f'{v.name}: role must be one of {ROLES}, not {v.role!r}.')
            if v.name in RESERVED or v.name.startswith('R_L'):
                raise ScenarioError(f'{v.name!r} is reserved for A, Y or an indicator.')
            if not isinstance(v.dist, Dist):
                raise ScenarioError(f'{v.name}: dist must be a Bernoulli, Normal or Custom.')
        if not self.observed_confounder_names or not self.missing_confounder_names:
            raise ScenarioError('Need at least one L_O and one L_M covariate.')
        seen = set()
        for v in self.covariates:
            unknown = set(v.dist.uses) - seen
            if unknown:
                raise ScenarioError(f'{v.name} uses {sorted(unknown)}, which are not listed before it.')
            seen.add(v.name)
        if not isinstance(self.exposure, Bernoulli):
            raise ScenarioError('exposure must be a Bernoulli (A is binary).')
        unknown = set(self.exposure.uses) - set(names)
        if unknown:
            raise ScenarioError(f'exposure uses {sorted(unknown)}; it may use covariates only.')
        expected = set(self._indicator_order())
        if set(self.missingness) != expected:
            raise ScenarioError(f"Structure {self.structure!r} needs indicators {sorted(expected)}, "
                                f'got {sorted(self.missingness)}.')
        for r, dist in self.missingness.items():
            if not isinstance(dist, Bernoulli):
                raise ScenarioError(f'{r} must be a Bernoulli.')

    def _check_indicator_uses(self):
        """Raise ScenarioError if an indicator or the outcome uses a variable not drawn before it."""
        allowed = set(self.names) | {'A', 'Y'}
        for r in self.order:
            bad = set(self.missingness[r].uses) - allowed
            if bad:
                raise ScenarioError(f'{r} uses {sorted(bad)}, which are not drawn before it.')
            allowed.add(r)
        bad = set(self.outcome.uses) - set(self.names) - {'A'}
        if bad:
            raise ScenarioError(f'outcome uses {sorted(bad)}; it may use covariates and A only.')

    def ancestors(self, name):
        """Covariates that `name` depends on, directly or through others.

        Keyword arguments:
        name -- a covariate name or 'A'; other names (Y, indicators) have no
            recorded parents here and give an empty set.

        Returns:
        set of covariate names (U's included), not including `name` itself.
        """
        parents = {v.name: v.dist.uses for v in self.covariates}
        parents['A'] = self.exposure.uses
        out, stack = set(), list(parents.get(name, ()))
        while stack:
            p = stack.pop()
            if p not in out:
                out.add(p)
                stack.extend(parents.get(p, ()))
        return out

    def _parents(self):
        """The declared DAG: {variable: the variables it uses}."""
        parents = {v.name: set(v.dist.uses) for v in self.covariates}
        parents['A'] = set(self.exposure.uses)
        parents['Y'] = set(self.outcome.uses)
        parents.update({r: set(self.missingness[r].uses) for r in self.order})
        return parents

    def d_separated(self, x, targets, given):
        """True if the declared DAG implies x independent of targets given `given`.

        Uses d-separation in the moralized ancestral graph, so unmeasured
        common causes (U's) are followed.

        Keyword arguments:
        x -- one variable name (covariate, 'A', 'Y' or an indicator).
        targets -- iterable of names; names also in `given` are ignored.
        given -- iterable of conditioning names.

        Returns:
        bool.
        """
        parents, given, targets = self._parents(), set(given), set(targets) - set(given)
        # Moralized graph on the ancestors of everything involved.
        keep, stack = set(), [x, *targets, *given]
        while stack:
            node = stack.pop()
            if node not in keep:
                keep.add(node)
                stack.extend(parents[node])
        neighbors = {node: set() for node in keep}
        for node in keep:
            family = [node, *parents[node]]
            for u, w in itertools.combinations(family, 2):
                neighbors[u].add(w)
                neighbors[w].add(u)
        reached, stack = set(), [x]
        while stack:
            node = stack.pop()
            if node not in reached and node not in given:
                reached.add(node)
                stack.extend(neighbors[node])
        return not (reached & targets)

    def check_identification(self):
        """Raise IdentificationError if the declared dependencies do not imply
        the structure's identifying assumption (as ICE, IPW and TMLE use it).

          outcome   may use A, L_O, L_M only (no U: no unmeasured confounding).
          every R   may not use Y. Under 'joint' the paper's MAR assumption
                    would allow it, but the ICE/IPW/TMLE formulas do not.
          joint     R independent of {A, L_M} given L_O.
          A (I_A)   R_L independent of L_M given L_O.
          B (I_B)   R_Lk independent of L_Mk..L_Mq given L_O, L_M1..L_M(k-1)
                    and R_L1..R_L(k-1).

        R_A may otherwise use anything. Independence is read off the declared
        DAG by d-separation, so shared unmeasured causes are followed.
        Positivity is checked separately (`check_positivity`).
        Pass check=False to build a scenario that breaks these on purpose.
        """
        observed_confounders, missing_confounders = (
            self.observed_confounder_names,
            self.missing_confounder_names,
        )
        bad = set(self.outcome.uses) - ({'A'} | set(self.confounder_names))
        if bad:
            raise IdentificationError(f'outcome may use A, L_O and L_M only; it uses {sorted(bad)}.')
        for r in self.order:
            if 'Y' in self.missingness[r].uses:
                raise IdentificationError(
                    f'{r} uses Y; ICE, IPW and TMLE are not valid for outcome-dependent missingness.')
        if self.structure == 'joint':
            conditions = [('R', ['A'] + missing_confounders, observed_confounders)]
        elif self.structure == 'A':
            conditions = [('R_L', missing_confounders, observed_confounders)]
        else:
            conditions = [
                (
                    f'R_L{k}',
                    missing_confounders[k - 1 :],
                    observed_confounders
                    + missing_confounders[: k - 1]
                    + [f'R_L{j}' for j in range(1, k)],
                )
                for k in range(1, len(missing_confounders) + 1)
            ]
        for r, targets, given in conditions:
            if not self.d_separated(r, targets, given):
                raise IdentificationError(
                    f'{r} is not independent of {targets} given {given}, which breaks the '
                    f'{self.structure!r} structure. See Scenario.check_identification.')

    def check_positivity(self, n=20_000, seed=0):
        """Raise IdentificationError if, in one draw, P(A = 1 | ...) is 0 or 1
        or an observation probability is 0. Probabilities are conditional on
        U too, so this is sufficient for, not necessary to, positivity.

        Keyword arguments:
        n -- rows in the check's draw (default 20,000).
        seed -- seed of the check's draw; independent of the study's seeds
            (default 0).

        Returns:
        None; raises IdentificationError on failure.
        """
        full = self.draw(np.random.default_rng(seed), n)
        for label, dist in {'A': self.exposure, **self.missingness}.items():
            p = dist.prob(_View(full, dist.uses, label, n))
            if (
                not np.isfinite(p).all()
                or p.min() <= 0
                or p.max() > 1
                or (label == 'A' and p.max() >= 1)
            ):
                raise IdentificationError(f'{label}: probabilities break positivity '
                                          f'(range {p.min():.3g} to {p.max():.3g}).')

    # ---- simulation
    def _draw(self, rng, data, name, dist, n):
        """Draw `name` from dist into data (in place), reading only dist.uses."""
        data[name] = dist.sample(rng, _View(data, dist.uses, name, n))

    def simulate(self, rng, n):
        """Draw one dataset; also callable as scenario(rng, n).

        The first call on a checked scenario runs check_positivity, with its
        own seed, so it does not change the draws.

        Keyword arguments:
        rng -- numpy Generator; the draw order is fixed (see the module
            docstring), so a seed gives the same dataset every time.
        n -- number of rows.

        Returns:
        ObservedData with A and L_M masked to NaN where not observed, full
        holding the complete data, and meta set from the scenario.
        """
        if self._positivity_pending:
            self.check_positivity()
            self._positivity_pending = False
        return self._package(self.draw(rng, n))

    __call__ = simulate

    def draw(self, rng, n):
        """Every drawn variable by name, before masking.

        Keyword arguments:
        rng -- numpy Generator.
        n -- number of rows.

        Returns:
        dict name -> (n,) float array: covariates (U's included), A, every
        indicator (0./1., 1 = observed) and Y.
        """
        data = {}
        for v in self.covariates:
            self._draw(rng, data, v.name, v.dist, n)
        self._draw(rng, data, 'A', self.exposure, n)
        if self.y_first:
            self._draw(rng, data, 'Y', self.outcome, n)
        for r in self.order:
            self._draw(rng, data, r, self.missingness[r], n)
        if not self.y_first:
            self._draw(rng, data, 'Y', self.outcome, n)
        return data

    def _package(self, data):
        """Turn draw()'s dict into ObservedData: indicators become R_A (n,) and
        R_L (n, q) masks (one indicator repeated across columns for 'joint'
        and 'A'), and A and L_M are set to NaN where not observed."""
        n_missing_confounders = len(self.missing_confounder_names)
        if self.structure == 'joint':
            exposure_observed = data['R'].astype(bool)
            each_confounder_observed = np.column_stack([exposure_observed] * n_missing_confounders)
        elif self.structure == 'A':
            exposure_observed = data['R_A'].astype(bool)
            each_confounder_observed = np.column_stack(
                [data['R_L'].astype(bool)] * n_missing_confounders
            )
        else:
            exposure_observed = data['R_A'].astype(bool)
            each_confounder_observed = np.column_stack(
                [data[f'R_L{k}'] for k in range(1, n_missing_confounders + 1)]).astype(bool)
        missing_confounders = np.column_stack(
            [data[name] for name in self.missing_confounder_names]
        )
        missing_confounders_with_nan = np.where(each_confounder_observed, missing_confounders,
                                                np.nan)
        exposure_with_nan = np.where(exposure_observed, data['A'], np.nan)
        observed_confounders = np.column_stack(
            [data[name] for name in self.observed_confounder_names]
        )
        full = dict(data, R_A=exposure_observed, R_L=each_confounder_observed)
        return ObservedData(outcome=data['Y'], exposure=exposure_with_nan,
                            observed_confounders=observed_confounders,
                            missing_confounders=missing_confounders_with_nan,
                            full=full, meta=self.meta)

    @property
    def meta(self):
        """Facts the methods and working models read.

        Returns:
        dict with 'scenario', 'identification' ('joint', 'A' or 'B'),
        'observed_confounder_names', 'missing_confounder_names', 'lm1_col'/'lm2_col' when the L_M
        names include the paper's L_M1/L_M2 (their column positions in L_M), and
        the extra meta given at construction (which overrides these keys).
        """
        meta = {'scenario': self.name, 'identification': self.structure,
                'observed_confounder_names': self.observed_confounder_names,
                'missing_confounder_names': self.missing_confounder_names}
        for k, name in enumerate(self.missing_confounder_names):
            if name in ('L_M1', 'L_M2'):
                meta[f'lm{name[-1]}_col'] = k
        meta.update(self.extra_meta)
        return meta

    # ---- truth
    def _truth_variables(self):
        """The covariates the outcome depends on, directly or through others, in draw order."""
        needed = set()
        for name in self.outcome.uses:
            if name != 'A':
                needed |= {name} | self.ancestors(name)
        return [v for v in self.covariates if v.name in needed]

    def truth_details(self, target_exposure=1, n_mc=10 ** 7, seed=20231201, chunk=10 ** 6):
        """E(Y^a) = E_L[E(Y | A = a, L)], with how it was computed.

        Exact by enumeration when every covariate the outcome depends on is
        discrete (and there are at most EXACT_TRUTH_MAX_CELLS cells),
        otherwise Monte Carlo over n_mc covariate draws (averaging
        E(Y | a, L), so the only error is from the covariate draws). Results
        are cached per (a, n_mc, seed).

        Keyword arguments:
        a -- the exposure level, 0 or 1 (default 1).
        n_mc -- Monte Carlo covariate draws; ignored when exact (default 10^7).
        seed -- Monte Carlo seed (default 20231201).
        chunk -- rows drawn at a time, to bound memory (default 10^6).

        Returns:
        dict with 'value' (float), 'method' ('exact' or 'monte_carlo'),
        'mc_se' (Monte Carlo standard error; 0. when exact) and 'n_mc'
        (0 when exact).
        """
        key = (target_exposure, n_mc, seed)
        if key in self._truth_cache:
            return self._truth_cache[key]
        variables = self._truth_variables()
        cells = 2 ** len(variables)
        if all(v.dist.discrete for v in variables) and cells <= EXACT_TRUTH_MAX_CELLS:
            out = self._exact_truth(target_exposure, variables)
        else:
            out = self._monte_carlo_truth(target_exposure, variables, n_mc, seed, chunk)
        self._truth_cache[key] = out
        return out

    def truth(self, target_exposure=1, **kwargs):
        """E(Y^a) as a float; keyword arguments as in truth_details."""
        return self.truth_details(target_exposure, **kwargs)['value']

    def _outcome_mean(self, data, target_exposure, n):
        """(n,) E(Y | A = a, covariates in data)."""
        data = dict(data, A=np.full(n, float(target_exposure)))
        return self.outcome.mean(_View(data, self.outcome.uses, 'outcome', n))

    def _exact_truth(self, target_exposure, variables):
        """E(Y^a) by summing over every cell of the (discrete) variables, weighted by their pmf."""
        grids = [v.dist.support for v in variables]
        rows = list(itertools.product(*grids))     # one empty cell if no variables
        cells = np.array(rows, dtype=float).reshape(len(rows), len(variables))
        n = len(cells)
        data, weight = {}, np.ones(n)
        for j, v in enumerate(variables):
            data[v.name] = cells[:, j]
            weight *= v.dist.pmf(cells[:, j], _View(data, v.dist.uses, v.name, n))
        value = float(np.sum(weight * self._outcome_mean(data, target_exposure, n)))
        return {'value': value, 'method': 'exact', 'mc_se': 0., 'n_mc': 0}

    def _monte_carlo_truth(self, target_exposure, variables, n_mc, seed, chunk):
        """E(Y^a) by averaging E(Y | a, L) over n_mc draws of the variables, in chunks."""
        rng = np.random.default_rng(seed)
        total = total_sq = 0.
        done = 0
        while done < n_mc:
            n = min(chunk, n_mc - done)
            data = {}
            for v in variables:
                self._draw(rng, data, v.name, v.dist, n)
            m = self._outcome_mean(data, target_exposure, n)
            total += m.sum()
            total_sq += (m ** 2).sum()
            done += n
        mean = total / n_mc
        var = max(total_sq / n_mc - mean ** 2, 0.)
        return {'value': float(mean), 'method': 'monte_carlo',
                'mc_se': float(np.sqrt(var / n_mc)), 'n_mc': n_mc}

    # ---- diagnostics
    def diagnostics(self, n=200_000, seed=0):
        """Missing shares and the range of each true probability, from one
        large draw. Small probabilities flag positivity problems.

        Keyword arguments:
        n -- rows in the draw (default 200,000).
        seed -- seed of the draw (default 0).

        Returns:
        dict with floats 'missing_A', 'complete_cases' (share with A and all
        of L_M observed), 'missing_<L_M name>' for each L_M column and
        'max_exposure_weight' (1 / min(pi_A, 1 - pi_A)); and for 'pi_A' and
        each indicator, a dict with 'min', 'q01', 'q99' and 'max' of the
        true probability (P(A = 1) for pi_A, P(observed) for an indicator).
        """
        full = self.draw(np.random.default_rng(seed), n)
        data = self._package(full)
        out = {'missing_A': 1 - data.exposure_observed.mean(),
               'complete_cases': (data.exposure_observed & data.each_confounder_observed.all(axis=1)).mean()}
        for k, name in enumerate(self.missing_confounder_names):
            out[f'missing_{name}'] = 1 - data.each_confounder_observed[:, k].mean()
        probabilities = {'pi_A': self.exposure, **self.missingness}
        for label, dist in probabilities.items():
            p = dist.prob(_View(full, dist.uses, label, n))
            out[label] = {'min': p.min(), 'q01': np.quantile(p, .01),
                          'q99': np.quantile(p, .99), 'max': p.max()}
        pi = out['pi_A']
        out['max_exposure_weight'] = 1 / min(pi['min'], 1 - pi['max'])
        return out

    def describe(self, **kwargs):
        """Diagnostics and the truth E(Y^1) as readable text; keyword arguments go to diagnostics."""
        d = self.diagnostics(**kwargs)
        truth = self.truth_details(1)
        lines = [f'Scenario {self.name} (structure {self.structure!r})',
                 f"  E(Y^1) = {truth['value']:.4f} ({truth['method']}"
                 + (f", MC SE {truth['mc_se']:.1e})" if truth['mc_se'] else ')')]
        for key, value in d.items():
            if isinstance(value, dict):
                lines.append(f"  {key:>6}: min {value['min']:.3f}, 1% {value['q01']:.3f}, "
                             f"99% {value['q99']:.3f}, max {value['max']:.3f}")
            else:
                lines.append(f'  {key}: {value:.3f}')
        return '\n'.join(lines)

    def __repr__(self):
        return f'Scenario({self.name!r}, structure={self.structure!r})'
