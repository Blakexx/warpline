// include/warpline/pricing.hpp -- THE PRICING PRIMITIVE (docs/specs/floor/floor.md#the-pricing-primitive): a kernel's usage of a
// card's resources, each usage tagged with the situation it runs in, priced at the card's facts, and what binds. One
// implementation: header-only, callable on the host and the device, no allocation, no standard library; a kernel library's
// planning pass calls it with the card's generated facts header (`warpline_card_header`, `warpline/cards/<slug>.hpp`), and
// warpline's Python floor binds the same functions (`warpline/pricing.py` over `warpline/pricing.cc`).
//
//   constexpr auto k = warpline::cards::h100_80gb_hbm3::card();     // the card's facts, a value
//   const warpline::pricing::Usage use[] = {{warpline::pricing::kUseTensor, "m64n8k16", "bf16.f32", nullptr, 0, {1, 1}, steps * 4}};
//   const warpline::pricing::Price p = warpline::pricing::price(k.view(), use, 1, k.sms, 1.0, 1.8);
//   // p.cycles, p.ns, p.binding (the row that binds), p.refused (-1, or the first usage no row prices)
//
// THE MODEL (the facts' schema, warpline/facts/schema.json): a ROW prices one STREAM (`Stream`) at its key (a tensor row's
// shape and dtype, an issue row's class, a shared L2 row's footprint) on the SMs it was measured on, its POINTS each a rate in
// its stream's native unit (an SM's own stream's work a cycle an SM; a device's, work a nanosecond, the row's SMs at once) in
// a SITUATION: the SM clock its launches ran at (0: every clock's) and the stream's situation keys (`Situation`). A USAGE is
// an amount of one KIND of work (`Kind`) at its key, in the situation the design runs it in; every row whose stream covers
// its kind prices it (`covers`), a shared L2 usage at footprint F the shared row of the largest footprint at most F (a footprint below the smallest row's:
// the smallest row), at the
// row's rate in that situation (`rate_at`: of each of its situations the declared one matches, the faster of its two points
// nearest the clock, and the fastest of those), a row of two streams at the best of its own and its parts' (`speed`).
#pragma once

#if defined(__CUDACC__)
#define WARPLINE_PRICING_FN __host__ __device__
#else
#define WARPLINE_PRICING_FN
#endif

namespace warpline::pricing {

//: THE STREAMS a row prices, the facts' schema's, in its order (`stream_name`)
enum Stream : int {
  kHbmRead = 0,
  kHbmWrite,
  kHbm,
  kL2Own,
  kL2Shared,
  kSharedRead,
  kSharedWrite,
  kShared,
  kTensor,
  kIssue,
  kSharedPort,   //: a COST, not a measured rate: an async copy's landing at the shared-memory port (`op`), its cycles a 128 bytes
  kGlobalReduce, //: a COST: fp32 reductions into global memory (`op`, `rows`), the cycles an SM takes a 128 bytes
  kStreams
};

//: THE KINDS of work a usage declares (the floor's quantities, `warpline-work/1`)
enum Kind : int {
  kUseHbmRead = 0,
  kUseHbmWrite,
  kUseL2Own,
  kUseL2Shared,
  kUseSharedRead,
  kUseSharedWrite,
  kUseTensor,
  kUseIssue,
  kUseSharedPort,   //: bytes a load that hit the L2 lands at the shared-memory port (`Usage::op`: `cp.async.cg`, ...)
  kUseGlobalReduce, //: bytes of fp32 reductions into global memory (`Usage::op`, `Usage::rows`: `own` or `spread`)
  kKinds
};

//: WHY a usage is refused: no row of its family prices it (a stream with no probe is a gap, never a zero), or its row holds no
//: point at its situation (a situation no probe measured is a gap, never another's rate)
enum Refusal : int { kPriced = 0, kNoRow = 1, kNoSituation = 2 };

//: A SITUATION past the clock (the schema's `situations`): the warpgroups of an SM issuing at once (0: not stated) and
//: whether the steps form a dependent chain (-1: not stated, 0, 1) and whether the MMA's A operand comes from registers
//: (1) or from shared memory (0; -1: not stated, the default). A key a point does not state matches any declared; a key a
//: usage does not declare matches any point
struct Situation {
  int warpgroups;
  int chain;
  int a_registers = -1;
};

//: A POINT of a row: its rate in the stream's native unit, the SM clock it ran at (0: every clock's), its situation
struct Point {
  double rate;
  double clock_ghz;
  Situation situation;
};

//: A ROW: its stream, its key (a tensor row's `shape` and `dtype`, an issue row's `klass`, null where unkeyed; a shared L2
//: row's `footprint`, bytes), the SMs it was measured on, its points (`count` of the card's `points` from `first`), its label
struct Row {
  int stream;
  const char* shape;
  const char* dtype;
  const char* klass;
  long long footprint;
  int sms;
  int first;
  int count;
  const char* label;
  //: the key of a COST's row (`kSharedPort`: `op`; `kGlobalReduce`: `op` and `rows`), null on a measured row
  const char* op = nullptr;
  const char* rows = nullptr;
};

//: A CARD'S FACTS as the primitive reads them: a view of its rows and their points (a generated facts header's `card().view()`,
//: or the Python binding's arrays)
struct Card {
  const char* device;
  int sms;
  const Row* rows;
  int n_rows;
  const Point* points;
};

//: A USAGE: an amount of one kind of work (bytes, MMA warp instructions, warp instructions) at its key, in its situation
struct Usage {
  int kind;
  const char* shape;
  const char* dtype;
  const char* klass;
  long long footprint;
  Situation situation;
  double amount;
  //: the key of a cost's kind (`kUseSharedPort`: `op`; `kUseGlobalReduce`: `op` and `rows`); null on the others
  const char* op = nullptr;
  const char* rows = nullptr;
};

//: A PRICE: on every row, on the SM's own streams, on the device's: the cycles (the largest row's) and nanoseconds (the
//: binding row's) and the BINDING row (the largest in nanoseconds; -1 where no work); `refused` the first usage no row prices
//: (-1: none) and `why` (`Refusal`)
struct Price {
  double cycles, ns;
  int binding;
  double own_cycles, own_ns;
  int own_binding;
  double device_cycles, device_ns;
  int device_binding;
  int refused, why;
};

//: no situation declared: any point's
WARPLINE_PRICING_FN constexpr Situation any_situation() { return Situation{0, -1, -1}; }

WARPLINE_PRICING_FN constexpr bool same_text(const char* a, const char* b) {
  if (a == nullptr || b == nullptr) return a == b;
  while (*a != 0 && *a == *b) ++a, ++b;
  return *a == *b;
}

//: a stream's name, the schema's
WARPLINE_PRICING_FN constexpr const char* stream_name(int s) {
  return s == kHbmRead ? "hbm.read" : s == kHbmWrite ? "hbm.write" : s == kHbm ? "hbm" : s == kL2Own ? "l2.own"
       : s == kL2Shared ? "l2.shared" : s == kSharedRead ? "shared.read" : s == kSharedWrite ? "shared.write"
       : s == kShared ? "shared" : s == kTensor ? "tensor" : s == kIssue ? "issue" : s == kSharedPort ? "shared.port"
       : s == kGlobalReduce ? "global.reduce" : "";
}

//: a kind's name, the floor's quantity's
WARPLINE_PRICING_FN constexpr const char* kind_name(int k) {
  return k == kUseHbmRead ? "hbm.read" : k == kUseHbmWrite ? "hbm.write" : k == kUseL2Own ? "l2.own"
       : k == kUseL2Shared ? "l2.shared" : k == kUseSharedRead ? "shared.read" : k == kUseSharedWrite ? "shared.write"
       : k == kUseTensor ? "tensor" : k == kUseIssue ? "issue" : k == kUseSharedPort ? "shared.port"
       : k == kUseGlobalReduce ? "global.reduce" : "";
}

//: whether a stream is the DEVICE's (every SM's at once: its rate a nanosecond) rather than an SM's own (a cycle an SM)
WARPLINE_PRICING_FN constexpr bool device_scope(int s) { return s <= kL2Shared; }

//: a stream's FAMILY (what is busy or idle in a phase): hbm 0, l2 1, shared 2, tensor 3, issue 4. The reduce drain is the
//: L2's (its lines are the L2's), the shared port's the shared memory's
WARPLINE_PRICING_FN constexpr int stream_family(int s) {
  return s <= kHbm ? 0 : s <= kL2Shared ? 1 : s <= kShared ? 2 : s == kTensor ? 3 : s == kIssue ? 4 : s == kSharedPort ? 2 : 1;
}

WARPLINE_PRICING_FN constexpr int kind_family(int k) {
  return k <= kUseHbmWrite ? 0 : k <= kUseL2Shared ? 1 : k <= kUseSharedWrite ? 2 : k == kUseTensor ? 3 : k == kUseIssue ? 4
       : k == kUseSharedPort ? 2 : 1;
}

//: whether a stream's rate covers a kind of work, the schema's `covers` (the unkeyed issue stream covers the MMAs too: an
//: MMA is a warp instruction issued)
WARPLINE_PRICING_FN constexpr bool stream_covers(int s, int k) {
  return (s == kHbmRead && k == kUseHbmRead) || (s == kHbmWrite && k == kUseHbmWrite) ||
         (s == kHbm && (k == kUseHbmRead || k == kUseHbmWrite)) || (s == kL2Own && k == kUseL2Own) ||
         (s == kL2Shared && k == kUseL2Shared) || (s == kSharedRead && k == kUseSharedRead) ||
         (s == kSharedWrite && k == kUseSharedWrite) || (s == kShared && (k == kUseSharedRead || k == kUseSharedWrite)) ||
         (s == kTensor && k == kUseTensor) || (s == kIssue && (k == kUseIssue || k == kUseTensor)) ||
         (s == kSharedPort && k == kUseSharedPort) || (s == kGlobalReduce && k == kUseGlobalReduce);
}

//: whether a stream covers two kinds (a copy's `hbm`, `shared`): its unkeyed row prices at the best of its own and its parts'
//: (`part_of`: the streams of each kind alone)
WARPLINE_PRICING_FN constexpr bool covers_two(int s) { return s == kHbm || s == kShared; }

WARPLINE_PRICING_FN constexpr bool part_of(int whole, int part) {
  return (whole == kHbm && (part == kHbmRead || part == kHbmWrite)) ||
         (whole == kShared && (part == kSharedRead || part == kSharedWrite));
}

//: whether a point holds in a declared situation: every key it states is the declared one's, where declared
WARPLINE_PRICING_FN constexpr bool matches(const Situation& point, const Situation& declared) {
  return (point.warpgroups == 0 || declared.warpgroups == 0 || point.warpgroups == declared.warpgroups) &&
         (point.chain < 0 || declared.chain < 0 || point.chain == declared.chain) &&
         (point.a_registers < 0 || declared.a_registers < 0 || point.a_registers == declared.a_registers);
}

WARPLINE_PRICING_FN constexpr bool same_situation(const Situation& a, const Situation& b) {
  return a.warpgroups == b.warpgroups && a.chain == b.chain && a.a_registers == b.a_registers;
}

WARPLINE_PRICING_FN constexpr double distance(double a, double b) { return a > b ? a - b : b - a; }

//: A ROW'S RATE at the SM clock `clock_ghz` in the declared situation, in its native unit: of each of its situations the
//: declared one matches, the faster of its two points nearest the clock (its rate of no clock), and the fastest of those;
//: 0 where no situation matches (a gap)
WARPLINE_PRICING_FN constexpr double rate_at(const Card& card, const Row& row, double clock_ghz, Situation declared) {
  double best = 0;
  for (int i = 0; i < row.count; ++i) {
    const Point& p = card.points[row.first + i];
    bool seen = false;
    for (int j = 0; j < i; ++j) seen = seen || same_situation(card.points[row.first + j].situation, p.situation);
    if (seen || !matches(p.situation, declared)) continue;
    //: THE SITUATION'S TWO NEAREST: the point nearest the clock and the next (ties by the lower clock), the faster of them
    int a = -1, b = -1;
    for (int j = i; j < row.count; ++j) {
      const Point& q = card.points[row.first + j];
      if (!same_situation(q.situation, p.situation)) continue;
      const auto nearer = [&](int x) {
        const Point& o = card.points[row.first + x];
        const double dq = q.clock_ghz == 0 ? 0 : distance(q.clock_ghz, clock_ghz);
        const double dox = o.clock_ghz == 0 ? 0 : distance(o.clock_ghz, clock_ghz);
        return dq < dox || (dq == dox && q.clock_ghz < o.clock_ghz);
      };
      if (a < 0 || nearer(a)) {
        b = a;
        a = j;
      } else if (b < 0 || nearer(b)) {
        b = j;
      }
    }
    double r = card.points[row.first + a].rate;
    if (b >= 0 && card.points[row.first + b].rate > r) r = card.points[row.first + b].rate;
    if (r > best) best = r;
  }
  return best;
}

//: a row's work a cycle an SM and a nanosecond an SM at its rate `rate` (its native unit) at the SM clock `clock_ghz`
WARPLINE_PRICING_FN constexpr double per_cycle(const Row& row, double rate, double clock_ghz) {
  return device_scope(row.stream) ? rate / row.sms / clock_ghz : rate;
}

WARPLINE_PRICING_FN constexpr double per_ns(const Row& row, double rate, double clock_ghz) {
  return device_scope(row.stream) ? rate / row.sms : rate * clock_ghz;
}

//: A ROW'S SPEED as it prices: its work a cycle an SM (`cycle`) and a nanosecond an SM (`ns`) at the SM clock in the declared
//: situation; an unkeyed row of two streams (`covers_two`) at the best of its own and its parts' rows' on its SMs; 0 where no
//: point matches
struct Speed {
  double cycle, ns;
};

WARPLINE_PRICING_FN constexpr Speed speed(const Card& card, int r, double clock_ghz, Situation declared) {
  const Row& row = card.rows[r];
  const double own = rate_at(card, row, clock_ghz, declared);
  Speed s{own > 0 ? per_cycle(row, own, clock_ghz) : 0, own > 0 ? per_ns(row, own, clock_ghz) : 0};
  if (own <= 0 || !covers_two(row.stream)) return s;
  for (int j = 0; j < card.n_rows; ++j) {
    const Row& part = card.rows[j];
    if (part.sms != row.sms || !part_of(row.stream, part.stream)) continue;
    const double rate = rate_at(card, part, clock_ghz, declared);
    if (rate <= 0) continue;
    if (per_cycle(part, rate, clock_ghz) > s.cycle) s.cycle = per_cycle(part, rate, clock_ghz);
    if (per_ns(part, rate, clock_ghz) > s.ns) s.ns = per_ns(part, rate, clock_ghz);
  }
  return s;
}

//: whether row `r` (on `sms` SMs) prices the usage: its stream covers the usage's kind at its key (a tensor row its shape
//: and dtype; an issue row of a class only that class's warp instructions, the unkeyed one every one and the MMAs), a shared
//: L2 usage at footprint F only the shared row of the largest footprint at most F (below the smallest row's, the smallest
//: row); a COST's row (`kSharedPort`, `kGlobalReduce`) the usage of its `op` (and `rows`)
WARPLINE_PRICING_FN constexpr bool prices(const Card& card, int r, const Usage& u, int sms) {
  const Row& row = card.rows[r];
  if (row.sms != sms || !stream_covers(row.stream, u.kind)) return false;
  if (row.stream == kTensor) return same_text(row.shape, u.shape) && same_text(row.dtype, u.dtype);
  if (row.stream == kIssue) return u.kind == kUseTensor ? row.klass == nullptr : row.klass == nullptr || same_text(row.klass, u.klass);
  if (row.stream == kSharedPort) return same_text(row.op, u.op);
  if (row.stream == kGlobalReduce) return same_text(row.op, u.op) && same_text(row.rows, u.rows);
  if (row.stream != kL2Shared) return true;
  //: THE FOOTPRINT RULE: the shared row of the largest footprint at most the usage's; a footprint below the smallest row's
  //: (a table the card's probes sized smaller than any row) is priced at the smallest row (a smaller footprint reads no
  //: slower, so the smallest row's rate is still a lower bound), never refused
  bool below = true;
  for (int j = 0; j < card.n_rows; ++j) {
    const Row& o = card.rows[j];
    if (o.sms == sms && o.stream == kL2Shared && o.footprint <= u.footprint) below = false;
  }
  if (below) {
    for (int j = 0; j < card.n_rows; ++j) {
      const Row& o = card.rows[j];
      if (o.sms == sms && o.stream == kL2Shared && o.footprint < row.footprint) return false;
    }
    return true;
  }
  if (row.footprint > u.footprint) return false;
  for (int j = 0; j < card.n_rows; ++j) {
    const Row& o = card.rows[j];
    if (o.sms == sms && o.stream == kL2Shared && o.footprint > row.footprint && o.footprint <= u.footprint) return false;
  }
  return true;
}

//: the situation a row prices a usage at: the usage's where the row's stream is situated by it (the tensor rows), else any
WARPLINE_PRICING_FN constexpr Situation situation_for(const Row& row, const Usage& u) {
  return row.stream == kTensor ? u.situation : any_situation();
}

//: THE PRICE of `count` usages on the card's rows measured on `sms` SMs, the work spread over `spread` SMs (the launch's work
//: over its SMs; a CTA's own work, 1), at the SM clock `clock_ghz`: each row's cycles (the work it prices over its speed a
//: cycle an SM x the SMs) and nanoseconds, summed over the usages it prices, written to `row_cycles` and `row_ns` (the card's
//: `n_rows` each; null: not written; `row_used` the usages each prices), and the largest of every row's, the SM's own and the
//: device's, a tie the first row's. A usage no row of its family prices, or whose row holds no point at its situation,
//: refuses the price (`refused`, `why`): no row is summed.
WARPLINE_PRICING_FN constexpr Price price(const Card& card, const Usage* use, int count, int sms, double spread,
                                          double clock_ghz, double* row_cycles = nullptr, double* row_ns = nullptr,
                                          int* row_used = nullptr) {
  Price out{0, 0, -1, 0, 0, -1, 0, 0, -1, -1, kPriced};
  for (int u = 0; u < count && out.refused < 0; ++u) {
    bool family = false;
    for (int r = 0; r < card.n_rows; ++r) {
      if (!prices(card, r, use[u], sms)) continue;
      family = family || stream_family(card.rows[r].stream) == kind_family(use[u].kind);
      if (speed(card, r, clock_ghz, situation_for(card.rows[r], use[u])).cycle <= 0) {
        out.refused = u;
        out.why = kNoSituation;
      }
    }
    if (!family && out.refused < 0) {
      out.refused = u;
      out.why = kNoRow;
    }
  }
  for (int r = 0; r < card.n_rows; ++r) {
    double cycles = 0, ns = 0;
    int used = 0;
    for (int u = 0; u < count && out.refused < 0; ++u) {
      if (!prices(card, r, use[u], sms)) continue;
      const Speed s = speed(card, r, clock_ghz, situation_for(card.rows[r], use[u]));
      cycles += use[u].amount / (s.cycle * spread);
      ns += use[u].amount / (s.ns * spread);
      ++used;
    }
    if (row_cycles != nullptr) row_cycles[r] = cycles;
    if (row_ns != nullptr) row_ns[r] = ns;
    if (row_used != nullptr) row_used[r] = used;
    if (ns <= 0) continue;
    const bool device = device_scope(card.rows[r].stream);
    if (cycles > out.cycles) out.cycles = cycles;
    if (out.binding < 0 || ns > out.ns) out.ns = ns, out.binding = r;
    double& c = device ? out.device_cycles : out.own_cycles;
    double& n = device ? out.device_ns : out.own_ns;
    int& b = device ? out.device_binding : out.own_binding;
    if (cycles > c) c = cycles;
    if (b < 0 || ns > n) n = ns, b = r;
  }
  return out;
}

//: AN SM'S LIMITS, the architecture's facts a CTA's residency reads (a generated facts header's `max_ctas_per_sm`, ...)
struct Limits {
  long long max_ctas_per_sm, max_threads_per_sm, max_threads_per_cta, regs_per_sm, regs_per_cta, regs_per_thread, smem_per_sm,
      smem_per_cta_optin;
};

//: THE CTAS AN SM HOLDS AT ONCE of a FOOTPRINT (a CTA's threads, its registers a thread, its shared memory's bytes): the
//: least of the SM's CTAs, threads, registers and shared memory over the CTA's, the registers unrounded to their allocation's
//: granularity (never fewer CTAs than the hardware holds: the floor stays a lower bound); 0 where one CTA does not fit
WARPLINE_PRICING_FN constexpr long long resident(long long threads, long long registers, long long shared, const Limits& at) {
  if (threads <= 0 || registers < 0 || shared < 0 || threads > at.max_threads_per_cta || registers > at.regs_per_thread ||
      threads * registers > at.regs_per_cta || shared > at.smem_per_cta_optin)
    return 0;
  long long n = at.max_ctas_per_sm;
  if (at.max_threads_per_sm / threads < n) n = at.max_threads_per_sm / threads;
  if (registers > 0 && at.regs_per_sm / (threads * registers) < n) n = at.regs_per_sm / (threads * registers);
  if (shared > 0 && at.smem_per_sm / shared < n) n = at.smem_per_sm / shared;
  return n;
}

//: A CTA CLASS: `count` CTAs of one work (in a persistent launch, `count` units its resident CTAs pull): a CTA's CYCLES alone
//: on an SM, its own floor at the situations it declares (its phases' chain), and its PEAK, its cycles on each of the card's
//: rows at the fastest situation, the pipe's (`n_rows` values; an SM's own rows are read, a device row's are not: the device's
//: streams are the launch's, priced over its whole work). The SMs it runs on (SMs per role): `sms` SMs from SM `first_sm` (0:
//: every SM of the launch, the default); its CTAs are placed only on slots of those SMs, and the device's streams price its work
//: over them (the caller's `price` of it takes `spread` = `sms`). A range past the launch's SMs is cut at them.
struct CtaClass {
  double cycles;
  const double* peak;
  long long count;
  int first_sm = 0;
  int sms = 0;
};

//: A SCHEDULE: the BUSIEST SM's cycles (`cycles`, the SM `busiest`), what binds it (its last slot's end, `slot_cycles`, or its
//: CTAs' summed work on one row, `peak_cycles` on `peak_row`), the CTAs placed, the slots and the waves (CTAs over slots,
//: rounded up)
struct Schedule {
  double cycles;
  int busiest;
  double slot_cycles, peak_cycles;
  int peak_row;
  long long ctas;
  int slots;
  long long waves;
};

//: the scratch `schedule` takes: a double a slot (its end) and an SM's work on each row, an int a slot (the heap)
WARPLINE_PRICING_FN constexpr long long schedule_doubles(int slots, int sms, int n_rows) {
  return slots + static_cast<long long>(sms) * n_rows;
}

//: whether a class runs on every SM of a launch of `sms` (no range, or one that covers them all)
WARPLINE_PRICING_FN constexpr bool on_every_sm(const CtaClass& c, int sms) { return c.sms <= 0 || (c.first_sm <= 0 && c.sms >= sms); }

//: the heap's order: the slot that ends first, a tie the lower slot (the first wave fills one slot of every SM, then the next)
WARPLINE_PRICING_FN constexpr bool before(const double* ends, int a, int b) {
  return ends[a] < ends[b] || (ends[a] == ends[b] && a < b);
}

WARPLINE_PRICING_FN constexpr void sift_down(const double* ends, int* heap, int n, int i) {
  for (;;) {
    int least = i;
    const int l = 2 * i + 1, r = 2 * i + 2;
    if (l < n && before(ends, heap[l], heap[least])) least = l;
    if (r < n && before(ends, heap[r], heap[least])) least = r;
    if (least == i) return;
    const int t = heap[i];
    heap[i] = heap[least];
    heap[least] = t;
    i = least;
  }
}

//: THE LIST SCHEDULER: the classes' CTAs, in their order, each to the SLOT that frees first (a tie the lower slot), slot i on
//: SM i mod `sms`: a fixed grid's slots are its SMs x the CTAs an SM holds at once (its footprint's), a persistent launch's its
//: resident CTAs. A CTA's slot is busy its `cycles`; an SM's work on a row sums its CTAs' `peak` there (CTAs resident at once
//: share the SM's pipes). An SM takes the larger of its last slot's end and its largest row's summed work, and the launch's SM
//: side the busiest SM's: the waves, the tail and the CTAs' unevenness in one number. `ends_and_peaks` holds
//: `schedule_doubles(slots, sms, card.n_rows)` doubles and `heap` `slots` ints, the caller's (no allocation).
WARPLINE_PRICING_FN constexpr Schedule schedule(const Card& card, const CtaClass* classes, int n, int sms, int slots,
                                                double* ends_and_peaks, int* heap) {
  Schedule out{0, -1, 0, 0, -1, 0, slots, 0};
  double* ends = ends_and_peaks;
  double* peaks = ends_and_peaks + slots;
  for (int i = 0; i < slots; ++i) ends[i] = 0, heap[i] = i;
  for (long long i = 0; i < static_cast<long long>(sms) * card.n_rows; ++i) peaks[i] = 0;
  bool dirty = false;  // a class on some SMs moved a slot the heap did not: the heap is rebuilt before it is read again
  for (int c = 0; c < n; ++c) {
    const bool every = on_every_sm(classes[c], sms);
    const int lo = classes[c].first_sm < 0 ? 0 : classes[c].first_sm;
    const int hi = classes[c].sms <= 0 || lo + classes[c].sms > sms ? sms : lo + classes[c].sms;
    for (long long k = 0; k < classes[c].count; ++k) {
      int slot = -1;
      if (every) {
        if (dirty) {
          for (int i = slots / 2 - 1; i >= 0; --i) sift_down(ends, heap, slots, i);
          dirty = false;
        }
        if (slots > 0) slot = heap[0];
      } else {
        //: the slot of the class's SMs that frees first (a tie the lower slot)
        for (int i = 0; i < slots; ++i)
          if (i % sms >= lo && i % sms < hi && (slot < 0 || before(ends, i, slot))) slot = i;
        dirty = true;
      }
      if (slot < 0) continue;  // no slot on its SMs: the caller refuses it (`ctas` counts the CTAs placed)
      const int sm = slot % sms;
      ends[slot] += classes[c].cycles;
      for (int r = 0; r < card.n_rows; ++r)
        if (!device_scope(card.rows[r].stream)) peaks[static_cast<long long>(sm) * card.n_rows + r] += classes[c].peak[r];
      if (every) sift_down(ends, heap, slots, 0);
      ++out.ctas;
    }
  }
  out.waves = slots > 0 ? (out.ctas + slots - 1) / slots : 0;
  for (int sm = 0; sm < sms; ++sm) {
    double slot_end = 0, peak = 0;
    int row = -1;
    for (int i = sm; i < slots; i += sms)
      if (ends[i] > slot_end) slot_end = ends[i];
    for (int r = 0; r < card.n_rows; ++r)
      if (peaks[static_cast<long long>(sm) * card.n_rows + r] > peak) peak = peaks[static_cast<long long>(sm) * card.n_rows + r], row = r;
    const double t = slot_end > peak ? slot_end : peak;
    if (out.busiest < 0 || t > out.cycles) {
      out.cycles = t;
      out.busiest = sm;
      out.slot_cycles = slot_end;
      out.peak_cycles = peak;
      out.peak_row = row;
    }
  }
  return out;
}

}  // namespace warpline::pricing
