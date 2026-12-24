"""Live smoke test against OilPriceAPI's no-auth demo endpoints.

This hits the public demo endpoints (no API key required):
    GET /v1/demo/prices
    GET /v1/demo/commodities

so you can confirm connectivity and response shape before wiring up a real key
and the LangChain tools.

Run:
    python examples/demo_smoke_test.py
"""

import sys

import httpx

BASE_URL = "https://api.oilpriceapi.com"


def fetch(path: str) -> dict:
    resp = httpx.get(f"{BASE_URL}{path}", timeout=30.0)
    resp.raise_for_status()
    return resp.json()


def main() -> int:
    print(f"OilPriceAPI demo smoke test against {BASE_URL}\n")

    prices = fetch("/v1/demo/prices")
    rows = prices.get("data", {}).get("prices", [])
    print(f"GET /v1/demo/prices -> {len(rows)} prices")
    for row in rows[:5]:
        print(f"  {row['code']:<18} {row['price']:>10} {row['currency']}")
    if len(rows) > 5:
        print(f"  ... and {len(rows) - 5} more")

    commodities = fetch("/v1/demo/commodities")
    data = commodities.get("data", {})
    cats = data.get("commodities", {})
    meta = data.get("meta", {})
    total = meta.get("total", sum(len(v) for v in cats.values()))
    free = meta.get("free_commodities", [])
    print(
        f"\nGET /v1/demo/commodities -> {len(cats)} categories, "
        f"{total} commodities total"
    )
    print("  categories:", ", ".join(sorted(cats)))
    if free:
        print(f"  free commodities ({len(free)}):", ", ".join(free))

    if not rows:
        print("\nFAIL: demo prices endpoint returned no data")
        return 1

    print("\nOK: demo endpoints returned live data.")
    print(
        "\nFor the full agent tools (latest/historical/futures/all/"
        "commodities) set OILPRICEAPI_KEY and use OilPriceAPIToolkit. "
        "See README.md."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
