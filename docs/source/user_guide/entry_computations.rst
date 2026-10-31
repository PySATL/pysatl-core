Entry computations, plans and transformation snapshots
======================================================

``entry_computations`` is a public mapping from a characteristic to named
starting methods. Both mapping levels are read-only, and their contents are
copied and fixed at construction. Empty mappings and characteristics with no
variants are rejected. ``AnalyticalComputation`` remains a callable wrapper;
its historical name makes no claim about analytical ancestry or numerical error.

Every named entry has an ``EntryLoopEdgeMeta`` self-loop with kind
``entry_loop``. Two CDF variants give two separate CDF → CDF loops. A CDF → PDF
conversion is a separate edge. The graph describes topology, constraints and
option descriptors. Strategies choose, prepare and cache computations.

Choosing and explaining a method
--------------------------------

The following example uses the ordinary public query API::

    from pysatl_core import ComputationPolicy, DefaultComputationStrategy

    configured = mixture.with_computation_policy(
        ComputationPolicy(preferred_variants={"cdf": ("fit", "evaluate")})
    ).with_computation_strategy(DefaultComputationStrategy(enable_caching=True))

    plan = configured.explain_computation_path("cdf", domain=(-4, 4))
    options = plan.with_options(0, n_grid=513)
    cdf = configured.query_method("cdf", domain=(-4, 4), options=options)
    value = cdf(0.0)

``domain=(left, right)`` describes the argument domain of the requested method.
PDF and CDF arguments are positions; PPF arguments are probabilities in [0, 1].
It is a query parameter, separate from algorithm options. Pass the same domain
and options to explanation and execution to inspect exactly the same plan.
``plan.with_options`` still validates options against the selected step's
``EdgeOptionsDescriptor``. Changing options may change applicability; explain
the resulting request again when inspecting such changes.

A plan exposes ``variant_name``, the entry's execution ``mode``, ``domain``,
and ``dependencies``. Each dependency names its parent role, characteristic,
required domain, and the plan chosen by that parent's strategy. Conversion
plans retain their selected entry in ``source_plan``; conversion step indices
remain unchanged. Explanation does not bind methods, call factories or run fit.

``ComputationPolicy`` is an immutable proxy between a child strategy and its
parents' strategies. ``preferred_variants`` orders the distribution's own
variants. Child preferences do not select parent variant names: each parent
uses the policy captured in its snapshot. Without an applicable preference,
the strategy preserves the previous direct-entry/conversion order where
applicable, then tries the remaining variants. Built-in entries put evaluate
before fit. Missing plans and dependency cycles raise explicit errors.

``with_computation_policy`` returns a new distribution with the same parent
snapshots. Strategy replacement preserves policy. A policy subclass can override
``plan_parent(parent, characteristic, **request)`` and
``prepare_parent(parent, plan)`` to control request forwarding. Selection,
applicability, preparation and cache ownership stay with each strategy.

The named adapter is also public::

    mixture.entry_computations["cdf"]["evaluate"](0.0)
    configured.entry_computations["cdf"]["fit"](0.0, domain=(-4, 4))

A derived adapter asks its owning strategy for that exact own variant and
resolves its declared dependencies. Query parameters ``domain``, ``options``,
``characteristic_options`` and ``computation_defaults`` can be supplied to the
adapter; remaining keywords are evaluation arguments.

Evaluate and fit
----------------

Finite continuous mixtures expose CDF variants ``evaluate`` and ``fit``.
The evaluator sums weighted component CDFs at each invocation. The fitter
samples them on ``n_grid`` nodes (513 by default) and prepares a monotone PCHIP
representation. Both modes obtain component plans through policy delegation,
including conversions when a component only supplies PDF or PPF.

A finite preparation interval comes from ``domain`` or a known finite support.
If neither exists, a preferred fit is inapplicable and evaluate is tried.
Explicitly requesting only an inapplicable variant raises an error. A fitted
method rejects arguments outside its prepared interval, including NaN; it does
not extrapolate. Array shape is preserved. Equivalent requests reuse prepared
results when caching is enabled. Evaluator bindings are reusable without caching
computed values; every evaluator invocation still evaluates its sources.
Caching prepared parent conversions is controlled by each parent strategy.
Changing grid size, effective upstream options,
parent methods, or a preparation domain produces a different prepared result.

The fitter preserves sampled CDF bounds and monotonicity. Tests compare it to
the evaluator on stated grids and tolerances; these checks are empirical
accuracy evidence, not proven error bounds. Independently materialized PDF,
CDF and PPF approximations retain their existing separate contracts.

Existing PPF boundary conventions are preserved: the registry CDF → PPF
conversion returns -infinity and +infinity at probabilities 0 and 1;
operation-specific quantiles on finite supports may return support endpoints.
When numerical conversions inspect outside a known continuous support, their
prepared source interface supplies exact PDF=0 and CDF=0/1 boundary values
without evaluating a bounded fitted source there. This does not extend the
public fitted method's preparation interval.

Snapshots and dependency domains
--------------------------------

``LightweightDistribution`` remains the interface used by parent strategies.
Base snapshots retain entry data, support and strategies. Derived snapshots
also retain ``method_specs``, ``operation_state``, immutable parent-role
snapshots, and computation policy. They rebuild their own named adapters rather
than retaining adapters tied to original owners.

Built-in operation state explicitly stores scale/shift, binary operation or
mixture weights, supports and parent snapshots. Built-in factories retain this
data and chosen functions, allowing computation and sampling after original
base and derived objects are collected. ``ApproximatedDistribution`` remains
standalone: ``bases={}``, ready materialized entries, and no deferred dependency
on the original transformation tree.

Each specification declares dependency domains. For example, with
``X = 3Z + 1`` and ``Y = 2X + 10``, a PDF query for Y on [8, 12] asks X for
[-1, 1] and Z for [-2/3, 0]. Mixture CDF dependencies use the same argument
interval. Binary quadrature and finite mass tables require complete parent
characteristics. Binary operations assume independent operands, including when
the same distribution object supplies both roles. Conversion planning also
accounts for integration ranges,
finite-difference neighborhoods and the probability domain of PPF sources.
Coverage is validated before binding methods or invoking the consuming factory.

Extending transformations and strategies
----------------------------------------

``TransformationMethodSpec`` extends the existing requirements/factory pair.
The pair remains shorthand for an evaluate specification. The map supplies
``target`` and ``variant_name``; explicit values, if provided, must match its
keys. Other fields are:

* ``source_requirements``: parent roles mapped to required characteristics,
  or a construction-time resolver taking the explicitly saved operation state.
* ``factory(state, resolved_sources)``: receives the entire operation-state
  object intact and the selected functions indexed by role and characteristic.
* ``mode``: ``evaluate`` or ``fit``, independent of the variant's arbitrary name.
* ``dependency_domains(state, domain, role, characteristic)``: returns the
  required parent argument interval, or ``None`` for full coverage.
* ``dependency_options(state, domain, role, characteristic, effective_options)``:
  optionally returns explicit parent request keyword arguments. This can
  supply ``options``, ``characteristic_options`` and ``computation_defaults``
  for a particular dependency.
* ``options_descriptor``: the existing step-option contract for this own entry.
* ``coverage``: optional applicability bounds; ``requires_finite_domain``:
  whether preparation needs a finite interval.

For example, a custom affine PDF variant can declare its inverse domain::

    from pysatl_core import TransformationMethodSpec

    def parent_domain(state, domain, role, characteristic):
        if domain is None:
            return None
        bounds = [(x - state.shift) / state.scale for x in domain]
        return min(bounds), max(bounds)

    def factory(state, parents):
        parent_pdf = parents["base"]["pdf"]
        def evaluate(x, **options):
            return parent_pdf((x - state.shift) / state.scale, **options) / abs(state.scale)
        return evaluate

    methods = {"pdf": {"custom": TransformationMethodSpec(
        {"base": ("pdf",)}, factory, dependency_domains=parent_domain,
    )}}

Evaluate factories return a callable or ``EvaluatorMethod``. Fit factories
return ``FitterMethod``; its preparation receives the snapshot, ``domain`` and
resolved options and returns ``FittedComputationMethod``. Factories must use
explicitly saved data rather than reading an original owner. User closures
that capture original distributions do not provide the collection guarantee.

Custom strategies implement ``explain_computation_path``, ``prepare_plan`` and
``query_method`` over the snapshot interface. The first returns an unprepared
plan; the second prepares that exact plan. Subclassing
``DefaultComputationStrategy`` allows reuse of the existing machinery while
customizing selection or request handling. Parent dispatch uses these public
strategy operations, including when no custom policy was installed.

Shared characteristic options and computation defaults are forwarded explicitly;
parent strategies consume only options declared on their selected steps. Child
per-step indices are local to the child plan and are not implicitly applied to
parent plans. Use ``dependency_options`` or a policy override for scoped parent
per-step values. Cache keys include effective options of both option kinds,
domains, snapshot identities, selected variants and prepared dependency identities.

Migration and scope
-------------------

Replace the constructor argument and property ``analytical_computations`` with
``entry_computations``. There is no compatibility alias. ``AnalyticalComputation``
and the historical default-label constant remain available. Remove uses of
``is_analytical``, ``loop_is_analytical`` and ``analytical_variants``. Enumerate
entry loops with ``view.variants(characteristic, characteristic)`` and inspect
``edge_kind() == "entry_loop"`` instead. The two old loop metadata classes are
replaced by ``EntryLoopEdgeMeta``.

Transformation construction now checks roles and structural reachability only.
It may expose more entries than before because every required characteristic
can be reached through conversions even when no parent provides it directly.
Actual applicability and method binding move to request time. Custom factories
that read concrete distribution attributes must migrate to explicit saved
operation state. Custom strategies must support the plan/preparation contract.

This implements the current decisions for
`issue #147 <https://github.com/PySATL/pysatl-core/issues/147>`_ under
`epic #128 <https://github.com/PySATL/pysatl-core/issues/128>`_ and
`ADR-0001 <https://github.com/siwreienta/pysatl-core-report/blob/main/architecture/ADR-0001-entry-computations.md>`_.
The issue's earlier proposal to retain original parents is superseded by
extended snapshots. PR #148's analytical flags are removed. ``domain`` makes
the ADR's schematic ``interval`` explicit. Policy proxies strategy requests,
rather than selecting parents itself. A standalone approximation module,
PaCAL-inspired representations, cost models, automated benchmarks, solver
preferences and proven numerical-error bounds remain separate follow-up work.
