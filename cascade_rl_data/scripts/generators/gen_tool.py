# -*- coding: utf-8 -*-
"""
TOOL seed-task generator (synthetic tool-use environment).

Each environment defines tool schemas (JSON-schema subset), an env state used
by the deterministic simulator in rewards/tool_reward.py, and parameterized
requests. For every request we build:

  chosen   -> correct tool + correct arguments (validated against the schema
              and the user's explicit constraints)
  rejected -> ONE plausible error: wrong-but-similar tool, missing required
              argument, wrong date/ISO format, swapped arguments, hallucinated
              parameter, malformed JSON, or an unnecessary call when no tool
              is needed.

Verification here: expected tool must exist in the schema, expected arguments
must be schema-valid, and the rejected call must be detectably wrong by the
rewards.tool_reward validators (tool-in-schema / args-validation).
"""
from __future__ import annotations

from .common import Task, rng_for

DATES = [f"2026-{m:02d}-{d:02d}" for m in range(1, 11) for d in range(1, 29)]
CITIES = ["Berlin", "Oslo", "Lisbon", "Prague", "Tokyo", "Toronto", "Nairobi",
          "Bogota", "Hanoi", "Lima", "Cairo", "Helsinki", "Dublin", "Osaka",
          "Geneva", "Valencia", "Riga", "Perth", "Halifax", "Bergen"]


def _p(name, ptype, desc, required=True):
    return {"name": name, "type": ptype, "description": desc, "required": required}


WEATHER_TOOLS = [
    {"name": "get_weather", "description": "Current weather for a city on an ISO date.",
     "parameters": [_p("city", "string", "City name"), _p("date", "string", "ISO date YYYY-MM-DD"),
                    _p("unit", "string", "Temperature unit: celsius|fahrenheit", required=False)]},
    {"name": "get_time", "description": "Current local time in a city.",
     "parameters": [_p("city", "string", "City name")]},
    {"name": "get_air_quality", "description": "Air quality index for a city.",
     "parameters": [_p("city", "string", "City name")]},
]
CURRENCY_TOOLS = [
    {"name": "get_rate", "description": "Exchange rate from one currency to another.",
     "parameters": [_p("base", "string", "Base currency code, e.g. EUR"),
                    _p("quote", "string", "Target currency code, e.g. USD")]},
    {"name": "convert", "description": "Convert an amount between currencies.",
     "parameters": [_p("amount", "number", "Amount to convert"),
                    _p("base", "string", "Base currency code"),
                    _p("quote", "string", "Target currency code")]},
    {"name": "list_currencies", "description": "List supported currency codes.",
     "parameters": []},
]
CAL_TOOLS = [
    {"name": "create_event", "description": "Create a calendar event.",
     "parameters": [_p("title", "string", "Event title"), _p("date", "string", "ISO date YYYY-MM-DD"),
                    _p("time", "string", "24h HH:MM"), _p("duration_min", "integer", "Duration in minutes")]},
    {"name": "list_events", "description": "List events on a given ISO date.",
     "parameters": [_p("date", "string", "ISO date YYYY-MM-DD")]},
    {"name": "delete_event", "description": "Delete an event by id.",
     "parameters": [_p("event_id", "string", "Event identifier")]},
]
FLIGHT_TOOLS = [
    {"name": "search_flights", "description": "Search one-way flights.",
     "parameters": [_p("origin", "string", "Origin city"), _p("destination", "string", "Destination city"),
                    _p("date", "string", "ISO date YYYY-MM-DD")]},
    {"name": "book_flight", "description": "Book a flight id found by search_flights.",
     "parameters": [_p("flight_id", "string", "Flight id from search results"),
                    _p("passengers", "integer", "Number of passengers")]},
    {"name": "get_baggage_policy", "description": "Baggage policy of a carrier.",
     "parameters": [_p("carrier", "string", "Carrier code, e.g. 'ARV'")]},
]
STOCK_TOOLS = [
    {"name": "get_quote", "description": "Latest stock quote for a ticker.",
     "parameters": [_p("ticker", "string", "Ticker symbol, e.g. NVAX")]},
    {"name": "get_history", "description": "Daily closes for the last N days.",
     "parameters": [_p("ticker", "string", "Ticker symbol"), _p("days", "integer", "Lookback window")]},
]
HOTEL_TOOLS = [
    {"name": "search_hotels", "description": "Search hotels in a city.",
     "parameters": [_p("city", "string", "City name"), _p("check_in", "string", "ISO date YYYY-MM-DD"),
                    _p("nights", "integer", "Number of nights"), _p("guests", "integer", "Guests count")]},
    {"name": "book_hotel", "description": "Book a hotel id.",
     "parameters": [_p("hotel_id", "string", "Hotel id from search results"), _p("nights", "integer", "Nights to book")]},
]

ENVIRONMENTS = {
    "weather": {
        "tools": WEATHER_TOOLS,
        "env": {"weather": {c: {"temp_c": 3 + i * 5, "cond": ["sunny", "rain", "cloudy", "snow"][i % 4]}
                            for i, c in enumerate(CITIES)}},
        "requests": lambda rng: _weather_req(rng),
    },
    "currency": {
        "tools": CURRENCY_TOOLS,
        "env": {"rates": {"EUR": 1.0, "USD": 1.09, "GBP": 0.85, "JPY": 164.2, "CHF": 0.94}},
        "requests": lambda rng: _currency_req(rng),
    },
    "calendar": {
        "tools": CAL_TOOLS,
        "env": {"events": {}},
        "requests": lambda rng: _cal_req(rng),
    },
    "flights": {
        "tools": FLIGHT_TOOLS,
        "env": {"flights": {d: [f"ARV{100 + i}" for i in range(3)] for d in DATES}},
        "requests": lambda rng: _flight_req(rng),
    },
    "stocks": {
        "tools": STOCK_TOOLS,
        "env": {"quotes": {t: round(40 + 13.7 * i, 2) for i, t in enumerate(
            ["NVAX", "ORCA", "ZLTA", "HLX9", "MRDN", "KRVF", "BTPX", "QWNS",
             "EMBR", "STLV", "RDWN", "PHRX", "GLDN", "VYPR", "KMBO", "AXTN",
             "LVSZ", "TRQN", "BRLA", "MOTR", "CRVN", "DUSK", "FLNT", "WVLN",
             "SBRS", "NDRA", "HLMR", "ZYPH", "ARCA", "TVRN"])}},
        "requests": lambda rng: _stock_req(rng),
    },
    "hotel": {
        "tools": HOTEL_TOOLS,
        "env": {"hotels": {c: [f"{c[:3].upper()}-H{i}" for i in range(1, 4)] for c in CITIES}},
        "requests": lambda rng: _hotel_req(rng),
    },
}


def _weather_req(rng):
    city = rng.choice(CITIES)
    date = rng.choice(DATES)
    unit = rng.choice(["celsius", "fahrenheit"])
    expected = {"name": "get_weather", "arguments": {"city": city, "date": date, "unit": unit}}
    user = (f"What's the weather in {city} on {date}? Please give me the temperature "
            f"in {unit}.")
    rej_variants = [
        ("wrong_tool", {"name": "get_time", "arguments": {"city": city}}),
        ("missing_required_arg", {"name": "get_weather", "arguments": {"city": city, "date": date}}),
        ("wrong_value_ignores_user_constraint",
         {"name": "get_weather", "arguments": {"city": city, "date": date, "unit": "celsius"}}),
        ("wrong_format", {"name": "get_weather",
                          "arguments": {"city": city, "date": "March 2nd", "unit": unit}}),
        ("hallucinated_param", {"name": "get_weather",
                                "arguments": {"city": city, "date": date, "unit": unit,
                                              "lang": "en"}}),
    ]
    return user, expected, rej_variants


def _currency_req(rng):
    amt = rng.choice([rng.randint(10, 99000) if rng.random() < 0.7 else round(rng.uniform(10, 99000), 2)])
    base, quote = rng.sample(["EUR", "USD", "GBP", "JPY", "CHF"], 2)
    expected = {"name": "convert", "arguments": {"amount": amt, "base": base, "quote": quote}}
    user = f"How much is {amt} {base} in {quote}? Convert it for me."
    rej_variants = [
        ("swapped_args", {"name": "convert", "arguments": {"amount": amt, "base": quote, "quote": base}}),
        ("missing_required_arg", {"name": "convert", "arguments": {"amount": amt, "quote": quote}}),
        ("wrong_tool", {"name": "get_rate", "arguments": {"base": base, "quote": quote}}),
        ("hallucinated_param", {"name": "convert", "arguments": {"amount": amt, "base": base,
                                                                 "quote": quote, "rounded": True}}),
    ]
    return user, expected, rej_variants


def _cal_req(rng):
    title = rng.choice(["Dentist appointment", "Team sync", "Gym session", "Quarterly review"])
    date = rng.choice(DATES)
    time = rng.choice([f"{h:02d}:{mm}" for h in (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18) for mm in ("00", "15", "30", "45")])
    dur = rng.choice([15, 20, 30, 45, 60, 75, 90, 120])
    expected = {"name": "create_event",
                "arguments": {"title": title, "date": date, "time": time, "duration_min": dur}}
    user = f"Please schedule \"{title}\" on {date} at {time} for {dur} minutes."
    rej_variants = [
        ("wrong_format", {"name": "create_event",
                          "arguments": {"title": title, "date": date, "time": "3:45 PM",
                                        "duration_min": dur}}),
        ("missing_required_arg", {"name": "create_event",
                                  "arguments": {"title": title, "date": date, "time": time}}),
        ("wrong_tool", {"name": "list_events", "arguments": {"date": date}}),
        ("hallucinated_param", {"name": "create_event",
                                "arguments": {"title": title, "date": date, "time": time,
                                              "duration_min": dur, "reminder": True}}),
    ]
    return user, expected, rej_variants


def _flight_req(rng):
    o, d = rng.sample(CITIES, 2)
    date = rng.choice(DATES)
    expected = {"name": "search_flights",
                "arguments": {"origin": o, "destination": d, "date": date}}
    user = f"Find one-way flights from {o} to {d} on {date}."
    rej_variants = [
        ("swapped_args", {"name": "search_flights",
                          "arguments": {"origin": d, "destination": o, "date": date}}),
        ("missing_required_arg", {"name": "search_flights",
                                  "arguments": {"origin": o, "destination": d}}),
        ("premature_booking", {"name": "book_flight",
                               "arguments": {"flight_id": "ARV100", "passengers": 1}}),
        ("wrong_tool", {"name": "get_baggage_policy", "arguments": {"carrier": "ARV"}}),
    ]
    return user, expected, rej_variants


def _stock_req(rng):
    ticker = rng.choice(list(ENVIRONMENTS["stocks"]["env"]["quotes"]))
    days = rng.randint(1, 365)
    mode = rng.choice(["quote", "history"])
    if mode == "quote":
        expected = {"name": "get_quote", "arguments": {"ticker": ticker}}
        user = f"What's the current price of {ticker}?"
        rej = [
            ("wrong_tool", {"name": "get_history", "arguments": {"ticker": ticker, "days": 30}}),
            ("wrong_value", {"name": "get_quote", "arguments": {"ticker": "ORCA"}}),
            ("hallucinated_param", {"name": "get_quote",
                                    "arguments": {"ticker": ticker, "extended": True}}),
        ]
    else:
        expected = {"name": "get_history", "arguments": {"ticker": ticker, "days": days}}
        user = f"Show me the closing prices of {ticker} for the last {days} days."
        rej = [
            ("wrong_value_ignores_user_constraint",
             {"name": "get_history", "arguments": {"ticker": ticker, "days": 90}}),
            ("missing_required_arg", {"name": "get_history", "arguments": {"ticker": ticker}}),
            ("wrong_tool", {"name": "get_quote", "arguments": {"ticker": ticker}}),
        ]
    return user, expected, rej


def _hotel_req(rng):
    city = rng.choice(CITIES)
    ci = rng.choice(DATES)
    nights = rng.choice([1, 2, 3, 5])
    guests = rng.choice([1, 2, 4])
    expected = {"name": "search_hotels",
                "arguments": {"city": city, "check_in": ci, "nights": nights, "guests": guests}}
    user = f"Search hotels in {city}, checking in {ci}, for {nights} night(s), {guests} guest(s)."
    rej_variants = [
        ("missing_required_arg", {"name": "search_hotels",
                                  "arguments": {"city": city, "check_in": ci}}),
        ("wrong_value_ignores_user_constraint",
         {"name": "search_hotels", "arguments": {"city": city, "check_in": ci, "nights": nights + 1,
                                                 "guests": guests}}),
        ("premature_booking", {"name": "book_hotel",
                               "arguments": {"hotel_id": f"{city[:3].upper()}-H1", "nights": nights}}),
        ("wrong_tool", {"name": "search_flights",
                        "arguments": {"origin": "Berlin", "destination": city, "date": ci}}),
    ]
    return user, expected, rej_variants


_NO_TOOL_BY_ENV = {
    "weather": ["What does the air quality index measure?",
                "How do thermometers estimate air temperature?",
                "Explain the difference between weather and climate.",
                "What causes wind in general terms?",
                "Is 20 degrees celsius considered warm?",
                "What is a weather front, conceptually?"],
    "currency": ["Can you explain what an exchange rate is?",
                 "What does it mean when a currency depreciates?",
                 "Why do exchange rates fluctuate?",
                 "What is the difference between a quote and a base currency?",
                 "Explain purchasing power parity briefly.",
                 "What is a currency peg?"],
    "calendar": ["Remind me what ISO 8601 date format looks like.",
                 "What does 'duration' mean in scheduling software?",
                 "How many minutes are in three quarters of an hour?",
                 "What is the purpose of a calendar event title?",
                 "Explain what a reminder is without scheduling one.",
                 "How many hours are in two and a half days?"],
    "flights": ["Is it a good idea to book flights three months in advance?",
                "What is a one-way flight ticket?",
                "Explain what a layover means.",
                "What does 'passengers' mean on a booking?",
                "Why do airlines publish baggage policies?",
                "What is the difference between origin and destination?"],
    "stocks": ["What is a stock ticker symbol?",
               "Explain what a closing price represents.",
               "What does a lookback window mean in price history?",
               "Why might an investor study historical prices?",
               "What is the difference between a quote and historical data?",
               "What does volatility mean qualitatively?"],
    "hotel": ["What does 'check-in date' mean for a hotel booking?",
              "Explain what a hotel night count means.",
              "Why do hotels ask for the number of guests?",
              "What is the difference between search and booking?",
              "What information belongs in a hotel search request?",
              "Explain what a booking confirmation id is."],
}
NO_TOOL_REQS = [(q, e) for e, qs in _NO_TOOL_BY_ENV.items() for q in qs]


def _call_text(name, args):
    import json
    return ("I'll use the appropriate tool for this request.\n"
            "```json\n" + json.dumps({"name": name, "arguments": args},
                                     ensure_ascii=False) + "\n```")


def generate(n: int, purpose: str) -> list[Task]:
    tasks = []
    env_names = list(ENVIRONMENTS)
    import json as _json
    for i in range(n):
        rng = rng_for("TOOL", purpose, i)
        if i % 13 == 12:  # ~8% no-tool-needed requests
            pool = _NO_TOOL_BY_ENV[env_names[i % len(env_names)]]
            envn = env_names[i % len(env_names)]
            user = pool[(i // 5) % len(pool)]
            env_def = ENVIRONMENTS[envn]
            chosen = ("No tool call is needed for this question.\n```json\n"
                      + _json.dumps({"name": None, "arguments": {}}) + "\n```\n"
                      + "An exchange rate is the price of one currency expressed in another."
                      if envn == "currency" else
                      "No tool call is needed for this question.\n```json\n"
                      + _json.dumps({"name": None, "arguments": {}}) + "\n```")
            rejected = (_call_text(env_def["tools"][0]["name"],
                                   {"city": "Berlin"} if env_def["tools"][0]["parameters"] else {})
                        if env_def["tools"][0]["parameters"] else
                        _call_text(env_def["tools"][0]["name"], {}))
            t = Task("TOOL", f"{envn}_no_tool", "medium", rng.randrange(10 ** 9),
                     user_prompt=user, tools=env_def["tools"], env=env_def["env"],
                     expected_tool=None, expected_args={},
                     chosen_response=chosen, rejected_response=rejected,
                     error_type="unnecessary_call",
                     evidence={"expected_tool": None, "bug": "unnecessary_call"})
            tasks.append(t)
            continue
        envn = env_names[i % len(env_names)]
        env_def = ENVIRONMENTS[envn]
        user, expected, rej_variants = env_def["requests"](rng)
        # pick a rejected variant that is genuinely different from the expected call
        bug_name, rej_call = None, None
        for k in range(len(rej_variants)):
            cand_bug, cand = rej_variants[(i + k) % len(rej_variants)]
            if (cand["name"] != expected["name"]
                    or cand["arguments"] != expected["arguments"]):
                bug_name, rej_call = cand_bug, cand
                break
        assert bug_name is not None, "all rejected variants collapsed into expected"
        # verification: expected tool exists; rejected is a real deviation
        tool_names = {t["name"] for t in env_def["tools"]}
        assert expected["name"] in tool_names
        assert rej_call["name"] != expected["name"] or rej_call["arguments"] != expected["arguments"]
        chosen = _call_text(expected["name"], expected["arguments"])
        rejected = _call_text(rej_call["name"], rej_call["arguments"])
        schema = {t["name"]: t for t in env_def["tools"]}
        arg_names = [p["name"] for p in schema[expected["name"]]["parameters"]]
        assert all(a in arg_names for a in expected["arguments"]), "expected args must be schema-valid"
        t = Task("TOOL", f"{envn}_call", "easy", rng.randrange(10 ** 9),
                 user_prompt=(f"Available tools:\n" + "\n".join(
                     f"- {tt['name']}: {tt['description']} (parameters: "
                     + ", ".join(f"{p['name']}:{p['type']}"
                                 + ("" if p["required"] else ", optional")
                                 for p in tt["parameters"]) + ")"
                     for tt in env_def["tools"]) + f"\n\nUser request: {user}"),
                 tools=env_def["tools"], env=env_def["env"],
                 expected_tool=expected["name"], expected_args=expected["arguments"],
                 chosen_response=chosen, rejected_response=rejected,
                 error_type=bug_name,
                 evidence={"expected_tool": expected["name"],
                           "rejected_call": rej_call, "bug": bug_name})
        tasks.append(t)
    return tasks
