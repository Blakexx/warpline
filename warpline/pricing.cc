// warpline/pricing.cc -- THE PRICING PRIMITIVE'S C ENTRY POINTS (docs/specs/floor/floor.md#the-pricing-primitive): the header's
// functions (`include/warpline/pricing.hpp`) as a shared library's, for warpline's Python floor (`warpline/pricing.py`, by ctypes):
// one implementation, the header's; nothing here prices.
#include "warpline/pricing.hpp"

namespace p = warpline::pricing;

extern "C" {

//: the entry points' version: the Python binding refuses a library of another
int warpline_pricing_version() { return 2; }

const char* warpline_pricing_stream_name(int s) { return p::stream_name(s); }
const char* warpline_pricing_kind_name(int k) { return p::kind_name(k); }
int warpline_pricing_device_scope(int s) { return p::device_scope(s) ? 1 : 0; }
int warpline_pricing_covers(int s, int k) { return p::stream_covers(s, k) ? 1 : 0; }

int warpline_pricing_prices(const p::Card* card, int r, const p::Usage* u, int sms) {
  return p::prices(*card, r, *u, sms) ? 1 : 0;
}

double warpline_pricing_rate_at(const p::Card* card, int r, double clock_ghz, p::Situation situation) {
  return p::rate_at(*card, card->rows[r], clock_ghz, situation);
}

void warpline_pricing_speed(const p::Card* card, int r, double clock_ghz, p::Situation situation, p::Speed* out) {
  *out = p::speed(*card, r, clock_ghz, situation);
}

void warpline_pricing_price(const p::Card* card, const p::Usage* use, int count, int sms, double spread, double clock_ghz,
                            double* row_cycles, double* row_ns, int* row_used, p::Price* out) {
  *out = p::price(*card, use, count, sms, spread, clock_ghz, row_cycles, row_ns, row_used);
}

long long warpline_pricing_resident(long long threads, long long registers, long long shared, const p::Limits* at) {
  return p::resident(threads, registers, shared, *at);
}

void warpline_pricing_schedule(const p::Card* card, const p::CtaClass* classes, int n, int sms, int slots,
                               double* ends_and_peaks, int* heap, p::Schedule* out) {
  *out = p::schedule(*card, classes, n, sms, slots, ends_and_peaks, heap);
}

}  // extern "C"
