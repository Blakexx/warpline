"""LAYER 1, THE PROFILER'S EXPORTS: Nsight Compute's CSV text in, plain data out. A reader never runs the profiler.

    details_rules(text)   `ncu --import R --page details --csv`                   -> [RuleResult]
                          (the built-in rules' results: Rule Name / Type / Description / Estimated Speedup)
    details_metrics(text) the same page                                           -> [(ID, kernel, {metric: value})]
                          (every metric row a result, in base units: `--print-units base`; an instanced metric's aggregate)
    details_instances(text) the same page                                         -> [(ID, kernel, {metric: {key: value}})]
                          (an instanced metric's instances by their keys: `--print-metric-instances details`)
    source_rows(text)     `ncu --import R --page source --print-source sass --csv` -> SourceProfile
                          (one row an instruction: executed count, shared wavefronts, stall samples, all and by reason)
    profiles_of(texts)    the two exports of one profile, matched by kernel name  -> [Profile]

The two exports are told apart by their header: the source page starts with a `Kernel Name` line, the details page's header
names its results and metrics (`METRIC_COLUMNS`). THE RULE COLUMNS (`RULE_COLUMNS`) ARE A SECTION'S: Nsight Compute prints
them only where the profile collected a section, whose rules they report; a profile of metrics alone (`--metrics`, the
counters' profiled run) has a details page without them (seen with 2025.3 and 2026.4), which holds no rule result and is
read as one that ran no rule (`has_rules`), never refused and never read as rules that passed. THE EXPORTS ARE DECLARED
HERE ONCE: `PAGES` holds the flags each page is printed with, the one place the runner (`warpline run --profile`,
`runner.export`) and these readers agree on. A COLUMN A READER READS IS REQUIRED (`DETAILS_COLUMNS` where a page carries
rule results, `METRIC_COLUMNS`, `SOURCE_COLUMNS`): a page without one is refused, naming it, never read as 0. The source
page's columns are the metrics of the sections collected (a profile without `SOURCE_SECTION` exports no address space and
no wavefronts), so the refusal names that section. The shared-memory wavefronts (`SHARED_COLUMNS`) are required where an
instruction's address space is shared; a kernel with no shared-memory instruction has none to export, and its wavefronts
are 0 because no instruction takes one. A stall reason is a column too: the reasons a page exports are listed
(`SourceProfile.reasons`), so a reason it does not export is told apart from a reason that sampled nothing.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass

from .readers import ReaderError


@dataclass(frozen=True)
class RuleResult:
    """One result of a built-in rule: `type` is `OPT` (an optimization), `WRN` (a warning) or `INF` (information);
    `speedup` is the estimated speedup in percent, None where the rule gives none, `speedup_type` `global` or `local`."""
    kernel: str
    launch: str
    section: str
    name: str
    type: str
    description: str
    speedup_type: str
    speedup: float | None


@dataclass(frozen=True)
class SourceRow:
    """One instruction of the source page. `address` is the profiler's; `executed` the warp-level count of its executions;
    `wavefronts`, `ideal` and `excess` the shared-memory wavefronts the instruction took, the conflict-free count, and
    the difference as the profiler reports it; `stalls` the stall samples by reason (`long_sb`, `barrier`, ...); `samples` the
    warp state samples taken at the instruction, all of them (`Warp Stall Sampling (All Samples)`: issued or not)."""
    address: int
    source: str
    executed: int
    space: str
    wavefronts: int
    ideal: int
    excess: int
    stalls: dict[str, int]
    samples: int = 0

    @property
    def opcode(self) -> str:
        """The instruction's opcode with its modifiers, its predicate left off (`@!P0 LDS.U16 R2, [R1]` -> `LDS.U16`); `?` for a
        row whose source is empty."""
        words = [w for w in self.source.split() if not w.startswith("@")]
        return words[0] if words else "?"


@dataclass(frozen=True)
class SourceProfile:
    """One result's source page: the kernel, a row an instruction, and the stall reasons the page exports (a row's `stalls`
    leaves out a reason that sampled nothing; a reason not in `reasons` was not exported)."""
    kernel: str
    rows: tuple[SourceRow, ...]
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Profile:
    """What a profile says of one kernel: the rule results (all launches of the name) and the source rows."""
    kernel: str
    rules: tuple[RuleResult, ...] = ()
    source: tuple[SourceRow, ...] = ()
    has_details: bool = False
    has_source: bool = False
    #: the stall reasons the source page(s) export
    reasons: tuple[str, ...] = ()
    #: its details page carries the rule columns (the profile collected a section, whose rules ran); a details page of
    #: metrics alone does not, and a rule over the rule results is not run on it
    has_rules: bool = False


#: the flags `ncu --import REPORT` prints each page with: the one place the runner and the readers agree on the exports
PAGES = {
    #: base units, so a metric's value is a count or a byte count as collected (`details_metrics`), never auto-scaled; and an
    #: instanced metric's instances after its aggregate, each with its key (`details_instances`: `sass__inst_executed_per_opcode`
    #: by opcode), which the default (`none`) leaves out and `values` prints without their keys
    "details": ("--page", "details", "--csv", "--print-units", "base", "--print-metric-instances", "details"),
    "source": ("--page", "source", "--print-source", "sass", "--csv"),
    #: every sampled series' values, one a sample (`pmsampling:<metric>`: `<aggregate> (<v0>; <v1>; ...)`), as the recorder's
    #: sampled layer reads them (docs/specs/record/sampling.md)
    "raw": ("--page", "raw", "--print-metric-instances", "values", "--csv"),
}
#: the sections whose time-sampled series are the raw page's: a profile that collected one exports its raw page a result
SAMPLING_SECTIONS = ("PmSampling", "PmSampling_WarpStates")
#: the section whose metrics are the source page's columns: a profile that did not collect it has no source page to read
SOURCE_SECTION = "SourceCounters"
#: the columns of the details page's rule results, a section's: all of them where the profile collected a section, none
#: where it collected metrics alone (Nsight Compute 2025.3 and 2026.4 alike); a page with some of them is refused
RULE_COLUMNS = ("Rule Name", "Rule Type", "Rule Description", "Estimated Speedup Type", "Estimated Speedup")
#: the columns a details page with rule results must have: every one `details_rules` reads
DETAILS_COLUMNS = ("ID", "Kernel Name", "Section Name", *RULE_COLUMNS)
#: the columns the source page must have (the stall reasons are the `stall_*` columns present)
SOURCE_COLUMNS = ("Address", "Source", "Instructions Executed", "Address Space", "Warp Stall Sampling (All Samples)")
#: the columns of the shared-memory wavefronts, which the page must have where an instruction's address space is shared:
#: Nsight Compute exports none of them for a kernel with no shared-memory instruction (seen with 2025.3 and the full set)
SHARED_COLUMNS = ("L1 Wavefronts Shared", "L1 Wavefronts Shared Ideal", "L1 Wavefronts Shared Excessive")


def _missing(head, need) -> list[str]:
    return [n for n in need if n not in head]


def _count(value: str) -> int:
    value = value.replace(",", "").strip()
    if not value:
        return 0
    try:
        return int(float(value))
    except ValueError as e:
        raise ReaderError(f"a count was expected, found {value!r}") from e


def _table(text: str) -> list[list[str]]:
    return [row for row in csv.reader(io.StringIO(text)) if row]


def kind_of(text: str) -> str:
    """`source` or `details`: which export a CSV text is."""
    table = _table(text)
    if table and table[0][0] == "Kernel Name":
        return "source"
    if table and not _missing(table[0], METRIC_COLUMNS):
        return "details"
    raise ReaderError(f"not a Nsight Compute export this reader knows (the details page's header has the columns "
                      f"{', '.join(METRIC_COLUMNS)}; the source page starts with a Kernel Name line)")


def has_rules(text: str) -> bool:
    """Whether a details page carries the rule columns (`RULE_COLUMNS`, all of them: the profile collected a section) or
    none (metrics alone); a page with some of them is refused, naming the rest."""
    table = _table(text)
    head = table[0] if table else []
    present = [c for c in RULE_COLUMNS if c in head]
    if present and (missing := _missing(head, RULE_COLUMNS)):
        raise ReaderError(f"the details page lacks the column(s) {missing}: a profiler version that does not export them is "
                          f"refused, never read as empty")
    return bool(present)


def details_rules(text: str) -> list[RuleResult]:
    """The rule results of the details page: every row with a Rule Name, in file order; none on a page of metrics alone,
    which carries no rule column (`has_rules`)."""
    table = _table(text)
    if not table or _missing(table[0], ("ID", "Kernel Name")):
        raise ReaderError("the details page needs a header with ID and Kernel Name columns (`--page details --csv`)")
    if not has_rules(text):
        return []
    head = {name: i for i, name in enumerate(table[0])}
    if missing := _missing(head, DETAILS_COLUMNS):
        raise ReaderError(f"the details page lacks the column(s) {missing}: a profiler version that does not export them is "
                          f"refused, never read as empty")

    def cell(row, name):
        i = head[name]
        return row[i].strip() if i < len(row) else ""    # a metric's row ends before the rule's columns

    found = []
    for row in table[1:]:
        if cell(row, "Rule Name"):
            speed = cell(row, "Estimated Speedup")
            found.append(RuleResult(cell(row, "Kernel Name"), cell(row, "ID"), cell(row, "Section Name"),
                                    cell(row, "Rule Name"), cell(row, "Rule Type"), cell(row, "Rule Description"),
                                    cell(row, "Estimated Speedup Type"), float(speed) if speed else None))
    return found


def _blocks(table: list[list[str]]) -> list[list[list[str]]]:
    """The page's blocks: each from a `Kernel Name` line to the next."""
    blocks: list[list[list[str]]] = []
    for row in table:
        if row[0] == "Kernel Name":
            blocks.append([])
        if not blocks:
            raise ReaderError("the source page starts with a `Kernel Name` line")
        blocks[-1].append(row)
    return blocks


def source_rows(text: str) -> SourceProfile:
    """The source page of ONE result (`--page source --print-source sass --csv`, `--launch-skip I --launch-count 1` for
    result I of a report of several): its kernel's name and a row an instruction. Nsight Compute may print a result's block
    more than once: identical copies are read once, blocks that differ are refused (a page of several results)."""
    blocks = _blocks(_table(text))
    if not blocks:
        raise ReaderError("the source page starts with a `Kernel Name` line and an `Address,Source,...` header")
    if any(b != blocks[0] for b in blocks[1:]):
        raise ReaderError(f"the source page holds {len(blocks)} blocks that differ: a page is one result's (export result I "
                          f"with `--launch-skip I --launch-count 1`)")
    table = blocks[0]
    if len(table) < 2 or len(table[0]) < 2 or table[1][:2] != ["Address", "Source"]:
        raise ReaderError("the source page starts with a `Kernel Name` line and an `Address,Source,...` header")
    head = {name: i for i, name in enumerate(table[1])}
    if missing := _missing(head, SOURCE_COLUMNS):
        raise ReaderError(f"the source page lacks the column(s) {missing}: they are the metrics of the {SOURCE_SECTION} "
                          f"section (profile with it), and a page without them is refused, never read as 0")
    if short := [row[:2] for row in table[2:] if len(row) < len(head)]:
        raise ReaderError(f"a source row has fewer cells than the header's {len(head)}: {short[0]}")
    shared = any(row[head["Address Space"]].strip() == "Shared" for row in table[2:])
    if shared and (missing := _missing(head, SHARED_COLUMNS)):
        raise ReaderError(f"the source page has shared-memory instructions and lacks the column(s) {missing}: a page "
                          f"without them is refused, never read as 0")
    reasons = {name[len("stall_"):]: i for name, i in head.items() if name.startswith("stall_") and "(" not in name}
    rows = []
    for row in table[2:]:
        try:
            address = int(row[0], 16)
        except ValueError as e:
            raise ReaderError(f"an address was expected, found {row[0]!r}") from e
        # no shared-memory instruction: none takes a wavefront, and the page exports no wavefront column
        wave = [_count(row[head[name]]) if name in head else 0 for name in SHARED_COLUMNS]
        rows.append(SourceRow(address, row[1].strip(), _count(row[head["Instructions Executed"]]),
                              row[head["Address Space"]].strip(), *wave,
                              {r: _count(row[i]) for r, i in reasons.items() if _count(row[i])},
                              _count(row[head["Warp Stall Sampling (All Samples)"]])))
    return SourceProfile(table[0][1], tuple(rows), tuple(reasons))


def details_results(text: str) -> list[tuple[str, str]]:
    """The results a details page holds, `(ID, kernel name)` in the order they first appear (a result no rule fired on is
    still named): result I of the report is the I-th."""
    table = _table(text)
    if not table or _missing(table[0], ("ID", "Kernel Name")):
        raise ReaderError("the details page needs a header with ID and Kernel Name columns (`--page details --csv`)")
    i, k = table[0].index("ID"), table[0].index("Kernel Name")
    return list(dict.fromkeys((row[i], row[k]) for row in table[1:] if len(row) > max(i, k)))


#: the columns `details_metrics` reads
METRIC_COLUMNS = ("ID", "Kernel Name", "Metric Name", "Metric Value")


#: an instanced metric's value as the details page prints it with `--print-metric-instances details`: the aggregate, then
#: the instances in parentheses, `key: value` each, `; ` between (`381784 (IMAD: 58176; LDS: 52344)`, `42 (0: 42)`)
_INSTANCED = re.compile(r"^(?P<aggregate>[^()]*?)\s*\((?P<instances>.*)\)$", re.S)


def _number(text: str) -> float | None:
    """A metric's number (its thousands' commas left off), or None for one that is not (`n/a`, a text, empty)."""
    try:
        return float(text.replace(",", "").strip())
    except ValueError:
        return None


def metric_value(text: str) -> tuple[float | None, dict[str, float]]:
    """A Metric Value cell: its number (the aggregate, for an instanced metric; None where it is not a number) and its
    instances by key, in the page's order ({} for a metric with none). A number followed by `key: value` items in parentheses
    is an instanced metric's (an instance whose value is not a number is left out, never read as 0); a number followed by
    numbers and no key is the page printed with `--print-metric-instances values`, refused; any other text is a text."""
    text = text.strip()
    found = _INSTANCED.match(text)
    aggregate = _number(found["aggregate"]) if found else _number(text)
    if not found or (aggregate is None and found["aggregate"].strip()):
        return aggregate, {}
    items = [item.strip().rpartition(":") for item in found["instances"].split(";")]
    if all(sep and key.strip() for key, sep, _ in items):
        return aggregate, {key.strip(): n for key, _, value in items if (n := _number(value)) is not None}
    if not any(sep for _, sep, _ in items) and any(_number(value) is not None for _, _, value in items):
        raise ReaderError(f"instances with no keys, {text[:60]!r}: the details page is printed with "
                          f"`--print-metric-instances details` (`PAGES`), which names each instance")
    return aggregate, {}


def details_values(text: str) -> list[tuple[str, str, dict[str, float], dict[str, dict[str, float]]]]:
    """The details page's metric rows, `(ID, kernel name, metrics, instances)` a result in order: `details_metrics`'s and
    `details_instances`' of the result, read once."""
    table = _table(text)
    if not table or _missing(table[0], METRIC_COLUMNS):
        raise ReaderError(f"the details page needs the columns {', '.join(METRIC_COLUMNS)} (`--page details --csv`)")
    i, k, n, v = (table[0].index(c) for c in METRIC_COLUMNS)
    out: dict[tuple[str, str], tuple[dict, dict]] = {}
    for row in table[1:]:
        if len(row) <= max(i, k, n, v) or not row[n].strip():
            continue
        metrics, instanced = out.setdefault((row[i], row[k]), ({}, {}))
        value, instances = metric_value(row[v])
        if value is not None:
            metrics[row[n].strip()] = value
        if instances:
            instanced[row[n].strip()] = instances
    return [(rid, kernel, metrics, instanced) for (rid, kernel), (metrics, instanced) in out.items()]


def details_metrics(text: str) -> list[tuple[str, str, dict[str, float]]]:
    """The metrics of the details page, `(ID, kernel name, {metric name: value})` a result in order: every row with a metric
    name and a numeric value (a metric collected with `--metrics` is named as given; the page is printed in base units,
    `PAGES`), an instanced metric's its aggregate; a value that is not a number (`n/a`, a text) is left out, never read as 0."""
    return [(rid, kernel, metrics) for rid, kernel, metrics, _ in details_values(text)]


def details_instances(text: str) -> list[tuple[str, str, dict[str, dict[str, float]]]]:
    """The instanced metrics of the details page, `(ID, kernel name, {metric name: {instance key: value}})` a result in
    order, as `details_metrics` lists the results: each metric the page prints instances of, its instances by the
    profiler's key (an opcode, `IMAD`; a category, `Load/Store`; `0` for a launch-wide one) in the page's order."""
    return [(rid, kernel, instanced) for rid, kernel, _, instanced in details_values(text)]


def narrowed_details(text: str, keep) -> str:
    """The details page with only the rows of the results `keep(ID, kernel name)` holds, written as the profiler writes it
    (every cell quoted): a page of one launch where the report holds several."""
    table = _table(text)
    if not table or _missing(table[0], ("ID", "Kernel Name")):
        raise ReaderError("the details page needs a header with ID and Kernel Name columns (`--page details --csv`)")
    i, k = table[0].index("ID"), table[0].index("Kernel Name")
    out = io.StringIO()
    writer = csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(table[0])
    writer.writerows(row for row in table[1:] if len(row) > max(i, k) and keep(row[i], row[k]))
    return out.getvalue()


#: A CAST the profiler writes before a non-type template argument (`Build{(int)900}`, `(unsigned int)2`, `(bool)1`), which
#: `c++filt` does not (`Build{900}`, `2u`, `true`)
_CAST = re.compile(r"\((?:unsigned |signed )?(?:bool|char|short|int|long|long long|__int128)\)")
#: A NAMESPACE OR CLASS QUALIFIER (`fsla::carry_plan::detail::`): Nsight Compute 2026 names a kernel without them on some pages
#: (`carry_plan_kernel<BuildTag<Build{900}>, 2>`), where `c++filt` and the others print them
_QUALIFIER = re.compile(r"\b(?:\w+::)+")
#: an integer literal's suffix as `c++filt` prints it (`2u`, `5ul`)
_SUFFIX = re.compile(r"\b(\d+)[uUlL]+\b")


def kernel_key(name: str) -> str:
    """A kernel's name as the profiler's pages and `c++filt` all print it: the name before its parameter list, without the
    profiler's `void `, its casts before template arguments (`(bool)`, `(int)`), namespace qualifiers, an integer literal's
    suffix and spaces, a bool template argument as `1`/`0` (Nsight Compute 2026 prints `two_roles<1, 1>` on its details page,
    `two_roles<(bool)1, (bool)1>` on its source page, `k<Build{(int)900}, (int)2>` everywhere and some names without their
    namespaces; `c++filt` `two_roles<true, true>`, `ns::k<Build{900}, 2>`)."""
    name = _SUFFIX.sub(r"\1", _CAST.sub("", name.removeprefix("void "))).replace(" ", "").split("(")[0]
    name = _QUALIFIER.sub("", name)
    return re.sub(r"\bfalse\b", "0", re.sub(r"\btrue\b", "1", name))


def profiles_of(texts: list[str]) -> list[Profile]:
    """The exports of a profile, any number of either page: a Profile a kernel, its pages paired by `kernel_key` and named as
    the first page to name it does, in the order kernels first appear."""
    rules: dict[str, list[RuleResult]] = {}
    sources: dict[str, tuple[SourceRow, ...]] = {}
    reasons: dict[str, tuple[str, ...]] = {}
    named: dict[str, str] = {}
    detailed: set[str] = set()
    ruled: set[str] = set()
    for text in texts:
        if kind_of(text) == "details":
            for _, kernel in details_results(text):
                named.setdefault(kernel_key(kernel), kernel)
                detailed.add(kernel_key(kernel))
                if has_rules(text):
                    ruled.add(kernel_key(kernel))
            for result in details_rules(text):
                rules.setdefault(kernel_key(result.kernel), []).append(result)
        else:
            sp = source_rows(text)
            key = kernel_key(sp.kernel)
            named.setdefault(key, sp.kernel)
            sources[key] = sources.get(key, ()) + sp.rows
            reasons[key] = tuple(dict.fromkeys([*reasons.get(key, ()), *sp.reasons]))
    return [Profile(name, tuple(rules.get(key, ())), sources.get(key, ()), key in detailed, key in sources,
                    reasons.get(key, ()), key in ruled)
            for key, name in named.items()]
