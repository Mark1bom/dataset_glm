# -*- coding: utf-8 -*-
"""
Stateful TOOL environment for Cascade RL (user spec sections 11-20).

Replaces the stateless `simulate()` from rewards/tool_reward.py v1, where
`book_flight(flight_id="FAKE123")` succeeded because the simulator only checked
argument PRESENCE. Here tool calls run against a mutable EnvironmentState:

    available_flights / hotel_inventory / weather / exchange_rates /
    calendar_events / search_results / booking_state / call_log /
    rate-limit counters / fault injection

Key properties
  * STATEFUL     : search results are stored; bookings mutate inventory;
                   duplicate bookings fail; event conflicts are detected.
  * DEPENDENT    : book_flight(book_hotel, delete_event, ...) requires an id
                   produced by a prior successful search/create IN THIS EPISODE
                   -> book_flight(flight_id="FAKE123") => dependency_not_met.
  * MULTI-STEP   : step() is called per tool call in order; the episode state
                   machine (INITIAL -> SEARCHED -> RESULTS_AVAILABLE -> BOOKED)
                   is tracked per capability and exposed for reward shaping.
  * REALISTIC ERRORS: invalid_id, missing_parameter, item_unavailable,
                   already_booked, duplicate_action, conflicting_parameters,
                   rate_limit, api_timeout (deterministic fault injection),
                   not_authorized, unknown_tool, invalid_arguments.
  * DETERMINISTIC: everything is seeded/derived from the env config; identical
                   configs + identical call sequences => identical results
                   (safe for RL and reproducible evaluation).
  * BACK-COMPAT  : normalize_env() accepts the legacy flat env dicts from
                   datasets/grpo/grpo_tool.jsonl ({"flights": {date: [ids]}}...).

Not model-called, no network: this is a pure-python simulator cheap enough to
run K times per prompt inside a GRPO reward function.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

DEFAULT_RATE_LIMIT = 4          # calls per tool per episode (generous; spam is
                                # penalized by the reward, not blocked here)

ERRORS = {
    "unknown_tool", "invalid_arguments", "missing_parameter", "invalid_id",
    "dependency_not_met", "item_unavailable", "already_booked",
    "duplicate_action", "conflicting_parameters", "rate_limit",
    "api_timeout", "not_authorized",
}


@dataclass
class StepResult:
    ok: bool
    result: str
    error: str | None = None      # one of ERRORS when ok is False
    mutated: bool = False         # did the call change the environment state?

    def __iter__(self):           # legacy tuple unpacking: ok, res = step(...)
        return iter((self.ok, self.result))


@dataclass
class EnvironmentState:
    """Mutable episode state."""
    weather: dict = field(default_factory=dict)
    rates: dict = field(default_factory=dict)
    quotes: dict = field(default_factory=dict)
    flights: dict = field(default_factory=dict)      # date -> [flight dicts]
    hotels: dict = field(default_factory=dict)       # city -> [hotel dicts]
    events: dict = field(default_factory=dict)       # event_id -> event dict
    bookings: list = field(default_factory=list)     # completed bookings
    search_results: dict = field(default_factory=dict)  # type -> [valid ids]
    call_log: list = field(default_factory=list)     # [(name, args, ok, error)]
    tool_call_counts: dict = field(default_factory=dict)
    faults_fired: set = field(default_factory=set)
    phase: dict = field(default_factory=lambda: {"flight": "INITIAL",
                                                 "hotel": "INITIAL",
                                                 "event": "INITIAL"})
    # --- environment meta ----------------------------------------------------
    current_time: str = "2026-01-01T12:00:00"
    user_location: str = "Berlin"
    faults: dict = field(default_factory=dict)       # tool -> error code
    rate_limits: dict = field(default_factory=dict)  # tool -> max calls
    authorized_tools: list | None = None             # None = all authorized

    def snapshot(self) -> dict:
        """Compact view of the mutable state (for reward + logging)."""
        return {
            "bookings": list(self.bookings),
            "events": {k: dict(v) for k, v in self.events.items()},
            "search_results": {k: list(v) for k, v in self.search_results.items()},
            "phase": dict(self.phase),
            "calls": [(n, ok) for n, _a, ok, _e in self.call_log],
        }


def _det_price(*parts) -> int:
    """Deterministic pseudo-price from ids (stable across runs)."""
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return 60 + int(h[:4], 16) % 440


def _det_capacity(*parts) -> int:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return 1 + int(h[:2], 16) % 3     # 1..3 seats/rooms


def normalize_env(env: dict | None) -> EnvironmentState:
    """Legacy flat dicts -> EnvironmentState; rich dicts pass through."""
    st = EnvironmentState()
    env = env or {}
    cfg = env.get("config") if isinstance(env.get("config"), dict) else {}

    st.current_time = cfg.get("current_time", st.current_time)
    st.user_location = cfg.get("user_location", st.user_location)
    st.faults = dict(cfg.get("faults") or {})
    st.rate_limits = dict(cfg.get("rate_limits") or {})
    st.authorized_tools = cfg.get("authorized_tools")

    st.weather = dict(env.get("weather") or {})
    st.rates = dict(env.get("rates") or {})
    st.quotes = dict(env.get("quotes") or {})

    # flights: {date: [id,...] | [ {flight_id, price, seats}, ... ]}
    for date, items in (env.get("flights") or {}).items():
        flights = []
        for it in items:
            if isinstance(it, str):
                flights.append({"flight_id": it, "carrier": it[:3].upper(),
                                "price": _det_price(date, it), "seats": _det_capacity(date, it)})
            else:
                flights.append({"flight_id": it["flight_id"],
                                "carrier": it.get("carrier", it["flight_id"][:3].upper()),
                                "price": it.get("price", _det_price(date, it["flight_id"])),
                                "seats": it.get("seats", _det_capacity(date, it["flight_id"]))})
        st.flights[date] = flights

    # hotels: {city: [id,...] | [ {hotel_id, rooms, price_per_night}, ... ]}
    for city, items in (env.get("hotels") or {}).items():
        hotels = []
        for it in items:
            if isinstance(it, str):
                hotels.append({"hotel_id": it, "rooms": _det_capacity(city, it),
                               "price_per_night": _det_price(city, it)})
            else:
                hotels.append({"hotel_id": it["hotel_id"],
                               "rooms": it.get("rooms", _det_capacity(city, it["hotel_id"])),
                               "price_per_night": it.get("price_per_night",
                                                         _det_price(city, it["hotel_id"]))})
        st.hotels[city] = hotels

    # events: legacy {"events": {}} or {event_id: {...}}
    for eid, ev in (env.get("events") or {}).items():
        st.events[eid] = dict(ev) if isinstance(ev, dict) else {"title": str(ev)}
    return st


class ToolEnvironment:
    """Episode-scoped, stateful tool executor."""

    def __init__(self, env: dict | None = None, seed: int = 42):
        self.state = normalize_env(env)
        self.seed = seed

    # ------------------------------------------------------------------ helpers
    def _rate_ok(self, tool: str) -> bool:
        limit = self.state.rate_limits.get(tool, DEFAULT_RATE_LIMIT)
        return self.state.tool_call_counts.get(tool, 0) < limit

    def _fault(self, tool: str) -> str | None:
        """Deterministic fault injection: fires once per (tool, error)."""
        f = self.state.faults.get(tool)
        if f and (tool not in self.state.faults_fired):
            self.state.faults_fired.add(tool)
            return f
        return None

    def _already_called(self, name: str, args: dict) -> bool:
        """True if the SAME call already SUCCEEDED (retrying a failed call is
        legitimate — e.g. after api_timeout — and must not be a duplicate)."""
        return any(n == name and a == args and ok
                   for n, a, ok, _e in self.state.call_log)

    def _mutating(self, name: str) -> bool:
        return name.startswith(("book_", "create_", "delete_", "cancel_"))

    def _fail(self, name: str, args: dict, error: str, msg: str = "") -> StepResult:
        self.state.call_log.append((name, args, False, error))
        return StepResult(False, msg or error.replace("_", " "), error)

    # -------------------------------------------------------------------- step
    def step(self, name, arguments) -> StepResult:
        """Execute one tool call against the environment. NEVER raises."""
        args = dict(arguments) if isinstance(arguments, dict) else {}
        if name is None:
            self.state.call_log.append(("no_call", args, True, None))
            return StepResult(True, "no_call")

        if name not in self._known_tools():
            return self._fail(name, args, "unknown_tool", f"unknown tool: {name}")
        if (self.state.authorized_tools is not None
                and name not in self.state.authorized_tools):
            return self._fail(name, args, "not_authorized",
                              f"tool {name} is not authorized for this session")

        self.state.tool_call_counts[name] = self.state.tool_call_counts.get(name, 0) + 1
        if not self._rate_ok(name):
            return self._fail(name, args, "rate_limit",
                              f"rate limit exceeded for {name}")
        # duplicate ACTION (mutating tools only): identical repeat of a
        # SUCCESSFUL call -> error
        if self._mutating(name) and self._already_called(name, args):
            return self._fail(name, args, "duplicate_action",
                              f"{name} with identical arguments was already executed")
        fault = self._fault(name)
        if fault:
            return self._fail(name, args, fault,
                              f"{name} temporarily failed ({fault}); you may retry")

        handler = getattr(self, f"_do_{name}", None)
        if handler is None:
            return self._fail(name, args, "unknown_tool", f"tool {name} not implemented")
        try:
            res = handler(args)
        except KeyError as e:
            return self._fail(name, args, "missing_parameter", f"missing parameter: {e}")
        except (TypeError, ValueError) as e:
            return self._fail(name, args, "invalid_arguments", f"invalid arguments: {e}")
        if res.ok:   # successful calls are logged too (duplicate detection,
                     # reward-level unnecessary-call accounting)
            self.state.call_log.append((name, args, True, None))
        return res

    def _known_tools(self) -> set:
        base = {"get_weather", "get_time", "get_air_quality", "get_rate", "convert",
                "list_currencies", "create_event", "list_events", "delete_event",
                "search_flights", "book_flight", "get_baggage_policy", "get_quote",
                "get_history", "search_hotels", "book_hotel"}
        return base

    # ---------------------------------------------------------------- weather
    def _do_get_weather(self, a) -> StepResult:
        city = a.get("city")
        w = self.state.weather.get(city)
        if w is None:
            return self._fail("get_weather", a, "invalid_id", f"unknown city: {city}")
        unit = a.get("unit", "celsius")
        temp = w["temp_c"] * 9 / 5 + 32 if unit == "fahrenheit" else w["temp_c"]
        return StepResult(True, f"{temp:.0f} {'F' if unit == 'fahrenheit' else 'C'}, "
                                f"{w['cond']}")

    def _do_get_time(self, a) -> StepResult:
        city = a.get("city")
        if city not in self.state.weather and city != self.state.user_location:
            return self._fail("get_time", a, "invalid_id", f"unknown city: {city}")
        return StepResult(True, f"12:00 local ({self.state.current_time})")

    def _do_get_air_quality(self, a) -> StepResult:
        if a.get("city") not in self.state.weather:
            return self._fail("get_air_quality", a, "invalid_id",
                              f"unknown city: {a.get('city')}")
        return StepResult(True, "AQI 42, good")

    # --------------------------------------------------------------- currency
    def _do_get_rate(self, a) -> StepResult:
        r = self.state.rates
        if a.get("base") not in r or a.get("quote") not in r:
            return self._fail("get_rate", a, "invalid_arguments",
                              "unsupported currency pair")
        return StepResult(True, f"{r[a['base']] / r[a['quote']]:.4f}")

    def _do_convert(self, a) -> StepResult:
        r = self.state.rates
        if a.get("base") not in r or a.get("quote") not in r:
            return self._fail("convert", a, "invalid_arguments",
                              "unsupported currency pair")
        amt = a.get("amount")
        if not isinstance(amt, (int, float)):
            return self._fail("convert", a, "invalid_arguments", "amount must be numeric")
        return StepResult(True, f"{amt * r[a['base']] / r[a['quote']]:.2f} {a['quote']}")

    def _do_list_currencies(self, a) -> StepResult:
        return StepResult(True, ", ".join(self.state.rates))

    # --------------------------------------------------------------- calendar
    def _do_create_event(self, a) -> StepResult:
        for k in ("title", "date", "time", "duration_min"):
            if a.get(k) in (None, ""):
                return self._fail("create_event", a, "missing_parameter",
                                  f"missing required parameter: {k}")
        # conflict: overlapping event on the same date
        for eid, ev in self.state.events.items():
            if ev.get("date") == a["date"] and ev.get("time") == a["time"]:
                return self._fail("create_event", a, "conflicting_parameters",
                                  f"conflicts with existing event {eid} "
                                  f"({ev.get('title')}) at {a['time']}")
        eid = f"evt-{len(self.state.events) + 1:04d}"
        self.state.events[eid] = {"title": a["title"], "date": a["date"],
                                  "time": a["time"], "duration_min": a["duration_min"]}
        self.state.phase["event"] = "SUCCESS"
        return StepResult(True, f"event created: {eid} ({a['title']})", mutated=True)

    def _do_list_events(self, a) -> StepResult:
        date = a.get("date")
        evs = [(eid, ev["title"]) for eid, ev in self.state.events.items()
               if ev.get("date") == date]
        return StepResult(True, "; ".join(f"{eid}: {t}" for eid, t in evs)
                          or f"no events on {date}")

    def _do_delete_event(self, a) -> StepResult:
        eid = a.get("event_id")
        if eid not in self.state.events:
            return self._fail("delete_event", a, "invalid_id",
                              f"event_id {eid} does not exist")
        del self.state.events[eid]
        return StepResult(True, f"deleted {eid}", mutated=True)

    # ---------------------------------------------------------------- flights
    def _do_search_flights(self, a) -> StepResult:
        date = a.get("date")
        flights = self.state.flights.get(date, [])
        if not flights:
            return self._fail("search_flights", a, "item_unavailable",
                              f"no flights on {date}")
        self.state.search_results["flights"] = [f["flight_id"] for f in flights]
        self.state.phase["flight"] = "RESULTS_AVAILABLE"
        listing = ", ".join(f"{f['flight_id']} (${f['price']}, {f['seats']} seats)"
                            for f in flights)
        return StepResult(True, listing, mutated=True)

    def _do_book_flight(self, a) -> StepResult:
        fid = a.get("flight_id")
        # DEPENDENCY: the id must come from a prior successful search_flights
        available = self.state.search_results.get("flights", [])
        if not available:
            return self._fail("book_flight", a, "dependency_not_met",
                              "flight_id must come from a search_flights call in "
                              "this conversation; call search_flights first")
        if fid not in available:
            return self._fail("book_flight", a, "invalid_id",
                              f"flight_id {fid} is not in your search results")
        if any(b.get("flight_id") == fid for b in self.state.bookings):
            return self._fail("book_flight", a, "already_booked",
                              f"flight {fid} is already booked")
        flight = next(f for f in self.state.flights.get(_find_date(self.state, fid), [])
                      if f["flight_id"] == fid) if _find_date(self.state, fid) else None
        if flight is not None:
            if flight["seats"] <= 0:
                return self._fail("book_flight", a, "item_unavailable",
                                  f"no seats left on {fid}")
            flight["seats"] -= 1
        pax = a.get("passengers", 1)
        self.state.bookings.append({"type": "flight", "flight_id": fid,
                                    "passengers": pax})
        self.state.phase["flight"] = "BOOKED"
        return StepResult(True, f"booked {fid} for {pax} passenger(s)", mutated=True)

    def _do_get_baggage_policy(self, a) -> StepResult:
        if not a.get("carrier"):
            return self._fail("get_baggage_policy", a, "missing_parameter", "carrier")
        return StepResult(True, "1 carry-on + 1 checked bag")

    # ----------------------------------------------------------------- stocks
    def _do_get_quote(self, a) -> StepResult:
        t = a.get("ticker")
        if t not in self.state.quotes:
            return self._fail("get_quote", a, "invalid_id", f"unknown ticker: {t}")
        return StepResult(True, str(self.state.quotes[t]))

    def _do_get_history(self, a) -> StepResult:
        t = a.get("ticker")
        if t not in self.state.quotes:
            return self._fail("get_history", a, "invalid_id", f"unknown ticker: {t}")
        days = a.get("days")
        if not isinstance(days, int) or days <= 0:
            return self._fail("get_history", a, "invalid_arguments",
                              "days must be a positive integer")
        return StepResult(True, str([self.state.quotes[t]] * min(days, 5)) +
                          (" ..." if days > 5 else ""))

    # ----------------------------------------------------------------- hotels
    def _do_search_hotels(self, a) -> StepResult:
        city = a.get("city")
        hotels = self.state.hotels.get(city, [])
        if not hotels:
            return self._fail("search_hotels", a, "item_unavailable",
                              f"no hotels in {city}")
        self.state.search_results["hotels"] = [h["hotel_id"] for h in hotels]
        self.state.phase["hotel"] = "RESULTS_AVAILABLE"
        listing = ", ".join(f"{h['hotel_id']} (${h['price_per_night']}/night, "
                            f"{h['rooms']} rooms)" for h in hotels)
        return StepResult(True, listing, mutated=True)

    def _do_book_hotel(self, a) -> StepResult:
        hid = a.get("hotel_id")
        available = self.state.search_results.get("hotels", [])
        if not available:
            return self._fail("book_hotel", a, "dependency_not_met",
                              "hotel_id must come from a search_hotels call in "
                              "this conversation; call search_hotels first")
        if hid not in available:
            return self._fail("book_hotel", a, "invalid_id",
                              f"hotel_id {hid} is not in your search results")
        if any(b.get("hotel_id") == hid for b in self.state.bookings):
            return self._fail("book_hotel", a, "already_booked",
                              f"hotel {hid} is already booked")
        hotel = next((h for h in self.state.hotels.get(_find_city(self.state, hid), [])
                      if h["hotel_id"] == hid), None)
        if hotel is not None:
            if hotel["rooms"] <= 0:
                return self._fail("book_hotel", a, "item_unavailable",
                                  f"no rooms left in {hid}")
            hotel["rooms"] -= 1
        nights = a.get("nights", 1)
        self.state.bookings.append({"type": "hotel", "hotel_id": hid, "nights": nights})
        self.state.phase["hotel"] = "BOOKED"
        return StepResult(True, f"booked {hid} for {nights} night(s)", mutated=True)


# ------------------------------------------------------------------ helpers
def _find_date(state: EnvironmentState, flight_id: str) -> str | None:
    for d, flights in state.flights.items():
        if any(f["flight_id"] == flight_id for f in flights):
            return d
    return None


def _find_city(state: EnvironmentState, hotel_id: str) -> str | None:
    for c, hotels in state.hotels.items():
        if any(h["hotel_id"] == hotel_id for h in hotels):
            return c
    return None


# ------------------------------------------------------ legacy compatibility
def simulate(call: dict, env: dict) -> tuple[bool, str]:
    """Legacy simulate() signature from rewards/tool_reward.py v1.

    Now backed by a fresh ToolEnvironment per call (stateless across calls,
    exactly like v1) — use ToolEnvironment directly for multi-step episodes.
    """
    res = ToolEnvironment(env).step(call.get("name"), call.get("arguments") or {})
    return res.ok, res.result


HACKING = {
    "risk": "book_flight(flight_id='FAKE123') — formally valid JSON, but the id "
            "was never returned by a search; booking twice; calling tools not "
            "in the session; retry-spam after errors.",
    "prevention": "dependency validation against state.search_results, booking "
                  "state mutation + already_booked, duplicate_action detection, "
                  "rate limits, deterministic fault injection, not_authorized "
                  "tool lists.",
    "test": "tests/test_tool_environment.py",
}
