# langchain-oilpriceapi

[![CI](https://github.com/OilpriceAPI/langchain-oilpriceapi/actions/workflows/ci.yml/badge.svg)](https://github.com/OilpriceAPI/langchain-oilpriceapi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official LangChain integration for [OilPriceAPI](https://www.oilpriceapi.com) — give your LangChain & LangGraph agents **zero-hallucination, cryptographically verifiable energy prices**, batch quotes, carrier fuel surcharge receipts, ICE futures curves, and instant HTTP `402` `$9` credit-pack recovery.

## Why OilPriceAPI for AI Agents?

1. **Ed25519 Zero-Hallucination Cryptographic Provenance**: OilPriceAPI signs responses with Ed25519 keys published at `https://api.oilpriceapi.com/.well-known/jwks.json`. Every agent tool can capture the signed receipt (`include_receipt=True`) and verify it offline with `OilPriceVerifySignatureTool` — proving the price came directly from OilPriceAPI without tampering or hallucination.
2. **1-Request Batch Quotes**: `OilPriceBatchTool` calls `POST /v1/prices/batch` for up to 50 commodities in a single API call.
3. **Freight Fuel Surcharge Receipts**: `OilPriceFuelSurchargeTool` fetches official LTL & parcel carrier fuel surcharge rates (available on all plans including free) with provenance receipt metadata.
4. **Actionable `402` `$9` Credit-Pack Recovery**: When an autonomous agent hits quota (`HTTP 402`), the client raises `OilPricePaymentRequiredError` with structured recovery fields pointing directly to the one-time `$9` credit pack (`https://www.oilpriceapi.com/pricing#credits` / `POST /billing/credit_purchases`).

## Installation

```bash
pip install langchain-oilpriceapi
```

Get a free API key at <https://www.oilpriceapi.com> and export it:

```bash
export OILPRICEAPI_KEY=your_key_here
```

## Tools

| Tool | `name` | Endpoint / Capability |
| ---- | ------ | --------------------- |
| `OilPriceLatestTool` | `oilprice_latest_price` | `GET /v1/prices/latest` (supports `include_receipt=True`) |
| `OilPriceBatchTool` | `oilprice_batch_prices` | `POST /v1/prices/batch` (up to 50 codes in 1 request) |
| `OilPriceFuelSurchargeTool` | `oilprice_fuel_surcharge` | `GET /v1/fuel-surcharge[/parcel][/{carrier}/{latest\|history}]` |
| `OilPriceVerifySignatureTool` | `oilprice_verify_signature` | Offline / JWKS Ed25519 cryptographic receipt verification |
| `OilPriceHistoricalTool` | `oilprice_historical_prices` | `GET /v1/prices/{period}` (with point-in-time `as_of`) or `/v1/prices/historical` |
| `ListCommoditiesTool` | `oilprice_list_commodities` | `GET /v1/commodities` |
| `FuturesTool` | `oilprice_futures` | `GET /v1/futures/{ice-brent\|ice-wti\|ice-gasoil\|nbp-gas\|irish-power}` |
| `FuturesCurveTool` | `oilprice_futures_curve` | `GET /v1/futures/{...}/curve` |
| `MarketOverviewTool` | `oilprice_market_overview` | `GET /v1/prices/all` |

`nbp-gas` is UK NBP gas in pence per therm; its quarters, seasons and years are averages derived from the months. `irish-power` is Irish SEM baseload power in EUR per MWh; it is thinly traded, so a settlement may be an exchange estimate. Both tools return the daily settlement curve for them.

> `OilPriceLatestPriceTool` is preserved as an alias for `OilPriceLatestTool`.

## Quickstart

### Full Toolkit in a LangGraph / LangChain Agent

```python
import os
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_oilpriceapi import OilPriceAPIToolkit

# Set verify_signatures=True to enforce Ed25519 verification on every response
toolkit = OilPriceAPIToolkit(
    api_key=os.environ["OILPRICEAPI_KEY"],
    verify_signatures=False,
)
agent = create_react_agent(ChatOpenAI(model="gpt-4o-mini", temperature=0), toolkit.get_tools())

result = agent.invoke(
    {"messages": [("user", "Fetch Brent, WTI, and Henry Hub in one batch call and check FedEx Freight fuel surcharge.")]}
)
print(result["messages"][-1].content)
```

### Offline Ed25519 Signature Verification

OilPriceAPI signs canonical UTF-8 `${X-OilPriceAPI-Signature-Timestamp}.${X-OilPriceAPI-Content-SHA256}` using Ed25519 (`X-OilPriceAPI-Signature: v1=<base64url>`) with keys from `https://api.oilpriceapi.com/.well-known/jwks.json`:

```python
from langchain_oilpriceapi import OilPriceLatestTool, OilPriceVerifySignatureTool

latest = OilPriceLatestTool()
quote = latest.invoke({"commodity": "BRENT_CRUDE_USD", "include_receipt": True})

verifier = OilPriceVerifySignatureTool()
check = verifier.invoke({
    "raw_body": quote["provenance"]["raw_body"],
    "headers": quote["provenance"]["headers"],
})
assert check["verified"] is True
```

### Handling HTTP `402` with `$9` Credit-Pack Recovery

```python
from langchain_oilpriceapi import OilPriceLatestTool, OilPricePaymentRequiredError

try:
    OilPriceLatestTool().invoke({"commodity": "BRENT_CRUDE_USD"})
except OilPricePaymentRequiredError as exc:
    print(f"Quota reached. Top up with a ${exc.credit_pack_price_usd} credit pack:")
    print(f"  Checkout: {exc.credit_pack_url}")
    print(f"  API:      {exc.credit_pack_endpoint}")
```

## Development

```bash
pip install -e ".[test]"
pytest -v
```

Tests use real Ed25519 keypairs and mocked HTTP — no network access or API key required.

## License

MIT — see [LICENSE](LICENSE).
