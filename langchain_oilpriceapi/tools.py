"""LangChain tools wrapping OilPriceAPI with Ed25519 cryptographic provenance.

Each tool is a ``langchain_core.tools.BaseTool`` subclass with a Pydantic
``args_schema``.

Headline tools:
    OilPriceLatestTool          -> GET  /v1/prices/latest (alias: OilPriceLatestPriceTool)
    OilPriceBatchTool           -> POST /v1/prices/batch (up to 50 codes in 1 request)
    OilPriceFuelSurchargeTool   -> GET  /v1/fuel-surcharge[/parcel][/{carrier}/{latest|history}]
    OilPriceVerifySignatureTool -> Offline/JWKS Ed25519 receipt verification

Additional market tools:
    OilPriceHistoricalTool      -> GET  /v1/prices/{period} (with as_of) or /v1/prices/historical
    ListCommoditiesTool         -> GET  /v1/commodities
    FuturesTool                 -> GET  /v1/futures/{ice-brent|ice-wti|ice-gasoil|nbp-gas|irish-power}
    FuturesCurveTool            -> GET  /v1/futures/{...}/curve
    MarketOverviewTool          -> GET  /v1/prices/all
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from langchain_oilpriceapi.client import (
    DEFAULT_BASE_URL,
    SETTLEMENT_CURVES,
    OilPriceAPIClient,
    OilPriceAPIError,
)
from langchain_oilpriceapi.provenance import (
    DEFAULT_JWKS_URL,
    HEADER_CONTENT_SHA256,
    HEADER_KEY_ID,
    HEADER_SIGNATURE,
    HEADER_TIMESTAMP,
    verify_price_signature,
)

HISTORICAL_PERIODS = {"past_day", "past_week", "past_month", "past_year"}
MAX_BATCH_CODES = 50


class _BaseOilPriceTool(BaseTool):
    """Shared base: holds an ``OilPriceAPIClient`` and constructor wiring."""

    _client: OilPriceAPIClient = PrivateAttr()

    def __init__(
        self,
        client: Optional[OilPriceAPIClient] = None,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        verify_signatures: bool = False,
        jwks: Optional[Dict[str, Any]] = None,
        jwks_url: str = DEFAULT_JWKS_URL,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._client = client or OilPriceAPIClient(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            verify_signatures=verify_signatures,
            jwks=jwks,
            jwks_url=jwks_url,
        )

    @property
    def client(self) -> OilPriceAPIClient:
        return self._client


def _attach_receipt(data: Any, receipt: Dict[str, Any]) -> Dict[str, Any]:
    """Attach cryptographic receipt metadata without mutating nested structures."""
    if isinstance(data, dict):
        result = dict(data)
        result["provenance"] = receipt
        return result
    return {"data": data, "provenance": receipt}


# --------------------------------------------------------------------------- #
# 1. Latest spot price
# --------------------------------------------------------------------------- #
class LatestPriceInput(BaseModel):
    commodity: str = Field(
        ...,
        description=(
            "Commodity code, e.g. BRENT_CRUDE_USD, WTI_USD, NATURAL_GAS_USD, "
            "GOLD_USD, EUR_USD. Use oilprice_list_commodities if unsure."
        ),
    )
    include_receipt: bool = Field(
        False,
        description=(
            "When True, include Ed25519 provenance receipt headers and raw body "
            "for downstream cryptographic verification."
        ),
    )


class OilPriceLatestTool(_BaseOilPriceTool):
    name: str = "oilprice_latest_price"
    description: str = (
        "Get the latest source-timestamped spot price for a single commodity "
        "(e.g. BRENT_CRUDE_USD, WTI_USD, NATURAL_GAS_USD). Set include_receipt=True "
        "to return the Ed25519 signed receipt metadata for zero-hallucination verification."
    )
    args_schema: Type[BaseModel] = LatestPriceInput

    def _run(
        self, commodity: str, include_receipt: bool = False
    ) -> Dict[str, Any]:
        if not commodity or not commodity.strip():
            raise OilPriceAPIError("commodity code is required")
        payload, receipt = self.client.get_with_receipt(
            "/v1/prices/latest", params={"by_code": commodity.strip()}
        )
        data = self.client.unwrap(payload)
        return _attach_receipt(data, receipt) if include_receipt else data


# Backwards-compatible alias
OilPriceLatestPriceTool = OilPriceLatestTool


# --------------------------------------------------------------------------- #
# 2. Batch prices (up to 50 codes in 1 request)
# --------------------------------------------------------------------------- #
class BatchPricesInput(BaseModel):
    codes: List[str] = Field(
        ...,
        description=(
            "List of 1 to 50 commodity codes to fetch in a single API request "
            "(counts as 1 request against quota), e.g. ['BRENT_CRUDE_USD', 'WTI_USD', 'NATURAL_GAS_USD']."
        ),
    )
    include_receipt: bool = Field(
        False,
        description=(
            "When True, include Ed25519 provenance receipt headers and raw body."
        ),
    )


class OilPriceBatchTool(_BaseOilPriceTool):
    name: str = "oilprice_batch_prices"
    description: str = (
        "Fetch latest prices for up to 50 commodities in ONE API request via "
        "POST /v1/prices/batch (counts as 1 request against quota). Ideal for "
        "comparing spreads like Brent vs WTI or pulling a portfolio snapshot."
    )
    args_schema: Type[BaseModel] = BatchPricesInput

    def _run(
        self, codes: List[str], include_receipt: bool = False
    ) -> Dict[str, Any]:
        cleaned = [c.strip().upper() for c in (codes or []) if c and c.strip()]
        if not cleaned:
            raise OilPriceAPIError("provide at least one commodity code")
        if len(cleaned) > MAX_BATCH_CODES:
            raise OilPriceAPIError(
                f"too many codes ({len(cleaned)}); maximum per batch is {MAX_BATCH_CODES}"
            )
        payload, receipt = self.client.post_with_receipt(
            "/v1/prices/batch", json_body={"codes": cleaned}
        )
        data = self.client.unwrap(payload)
        return _attach_receipt(data, receipt) if include_receipt else data


# --------------------------------------------------------------------------- #
# 3. Fuel surcharge receipt tool (LTL & Parcel)
# --------------------------------------------------------------------------- #
class FuelSurchargeInput(BaseModel):
    carrier: Optional[str] = Field(
        None,
        description=(
            "Optional carrier slug (e.g. 'fedex-freight', 'ups', 'xpo', 'odfl', 'saia'). "
            "Omit to list the latest fuel surcharge across all covered carriers."
        ),
    )
    mode: str = Field(
        "ltl",
        description="Freight mode: 'ltl' (default) or 'parcel'.",
    )
    service_level: Optional[str] = Field(
        None,
        description="Optional parcel service level (e.g. 'ground', 'express') when mode='parcel'.",
    )
    history: bool = Field(
        False,
        description="When True (requires carrier), return the weekly historical fuel surcharge series.",
    )
    include_receipt: bool = Field(
        True,
        description="Include Ed25519 cryptographic provenance receipt metadata (default True).",
    )


class OilPriceFuelSurchargeTool(_BaseOilPriceTool):
    name: str = "oilprice_fuel_surcharge"
    description: str = (
        "Get official carrier fuel surcharge percentages (LTL or parcel, latest or "
        "weekly history) with Ed25519 provenance receipt metadata for freight audit "
        "and invoice verification. Available on all tiers including free."
    )
    args_schema: Type[BaseModel] = FuelSurchargeInput

    def _run(
        self,
        carrier: Optional[str] = None,
        mode: str = "ltl",
        service_level: Optional[str] = None,
        history: bool = False,
        include_receipt: bool = True,
    ) -> Dict[str, Any]:
        normalized_mode = (mode or "ltl").strip().lower()
        if normalized_mode not in {"ltl", "parcel"}:
            raise OilPriceAPIError("mode must be 'ltl' or 'parcel'")

        slug = carrier.strip().lower() if carrier else None
        if history and not slug:
            raise OilPriceAPIError("carrier slug is required when history=True")

        params: Dict[str, Any] = {}
        if normalized_mode == "parcel":
            if slug:
                suffix = "history" if history else "latest"
                path = f"/v1/fuel-surcharge/parcel/{slug}/{suffix}"
                if service_level:
                    params["service_level"] = service_level.strip().lower()
            else:
                path = "/v1/fuel-surcharge/parcel"
        else:
            if slug:
                suffix = "history" if history else "latest"
                path = f"/v1/fuel-surcharge/{slug}/{suffix}"
            else:
                path = "/v1/fuel-surcharge"

        payload, receipt = self.client.get_with_receipt(
            path, params=params or None
        )
        data = self.client.unwrap(payload)
        return _attach_receipt(data, receipt) if include_receipt else data


# --------------------------------------------------------------------------- #
# 4. Ed25519 cryptographic signature verification tool
# --------------------------------------------------------------------------- #
class VerifySignatureInput(BaseModel):
    raw_body: str = Field(
        ...,
        description="Exact raw HTTP response body string returned by OilPriceAPI.",
    )
    headers: Optional[Dict[str, str]] = Field(
        None,
        description=(
            "Response headers dict containing X-OilPriceAPI-Key-Id, "
            "X-OilPriceAPI-Signature-Timestamp, X-OilPriceAPI-Content-SHA256, "
            "and X-OilPriceAPI-Signature."
        ),
    )
    key_id: Optional[str] = Field(
        None, description="Explicit X-OilPriceAPI-Key-Id header value (optional override)."
    )
    timestamp: Optional[str] = Field(
        None,
        description="Explicit X-OilPriceAPI-Signature-Timestamp header value (optional override).",
    )
    content_sha256: Optional[str] = Field(
        None,
        description="Explicit X-OilPriceAPI-Content-SHA256 header value (optional override).",
    )
    signature: Optional[str] = Field(
        None,
        description="Explicit X-OilPriceAPI-Signature header value (v1=<base64url>, optional override).",
    )
    jwks: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional JWKS dict for 100% offline Ed25519 verification.",
    )
    jwks_url: str = Field(
        DEFAULT_JWKS_URL,
        description="JWKS URL used when jwks is not supplied (default: OilPriceAPI production JWKS).",
    )


class OilPriceVerifySignatureTool(_BaseOilPriceTool):
    name: str = "oilprice_verify_signature"
    description: str = (
        "Verify an OilPriceAPI Ed25519 signed price receipt offline against JWKS "
        "to prove zero-hallucination cryptographic provenance. Checks raw body "
        "SHA-256 and Ed25519 signature over canonical '{timestamp}.{content_sha256}'."
    )
    args_schema: Type[BaseModel] = VerifySignatureInput

    def _run(
        self,
        raw_body: str,
        headers: Optional[Dict[str, str]] = None,
        key_id: Optional[str] = None,
        timestamp: Optional[str] = None,
        content_sha256: Optional[str] = None,
        signature: Optional[str] = None,
        jwks: Optional[Dict[str, Any]] = None,
        jwks_url: str = DEFAULT_JWKS_URL,
    ) -> Dict[str, Any]:
        merged_headers: Dict[str, str] = dict(headers or {})
        if key_id:
            merged_headers[HEADER_KEY_ID] = key_id
        if timestamp:
            merged_headers[HEADER_TIMESTAMP] = timestamp
        if content_sha256:
            merged_headers[HEADER_CONTENT_SHA256] = content_sha256
        if signature:
            merged_headers[HEADER_SIGNATURE] = signature

        return verify_price_signature(
            raw_body=raw_body,
            headers=merged_headers,
            jwks=jwks if jwks is not None else self.client.jwks,
            jwks_url=jwks_url or self.client.jwks_url,
            timeout=self.client.timeout,
        )


# --------------------------------------------------------------------------- #
# Historical prices (with point-in-time vintage as_of support)
# --------------------------------------------------------------------------- #
class HistoricalInput(BaseModel):
    commodity: str = Field(
        ..., description="Commodity code, e.g. WTI_USD or BRENT_CRUDE_USD."
    )
    period: str = Field(
        "past_year",
        description=(
            "Time window when no explicit dates are given. One of past_day, "
            "past_week, past_month, past_year (default)."
        ),
    )
    start: Optional[str] = Field(
        None,
        description=(
            "Optional start date (YYYY-MM-DD). When set with 'end', a custom "
            "historical date range is queried instead of 'period'."
        ),
    )
    end: Optional[str] = Field(
        None, description="Optional end date (YYYY-MM-DD) for a custom range."
    )
    as_of: Optional[str] = Field(
        None,
        description=(
            "Optional point-in-time vintage timestamp (YYYY-MM-DD or ISO-8601 UTC) "
            "for lookahead-free backtesting on past_day/past_week/past_month/past_year."
        ),
    )


class OilPriceHistoricalTool(_BaseOilPriceTool):
    name: str = "oilprice_historical_prices"
    description: str = (
        "Get historical prices for a commodity over a period or custom date "
        "range, with optional point-in-time vintage 'as_of' support for "
        "lookahead-free backtesting."
    )
    args_schema: Type[BaseModel] = HistoricalInput

    def _run(
        self,
        commodity: str,
        period: str = "past_year",
        start: Optional[str] = None,
        end: Optional[str] = None,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not commodity:
            raise OilPriceAPIError("commodity code is required")

        if start or end:
            params: Dict[str, Any] = {"by_code": commodity}
            if start:
                params["start_date"] = start
            if end:
                params["end_date"] = end
            if as_of:
                params["as_of"] = as_of
            payload = self.client.get("/v1/prices/historical", params=params)
            return self.client.unwrap(payload)

        if period not in HISTORICAL_PERIODS:
            raise OilPriceAPIError(
                f"period must be one of {sorted(HISTORICAL_PERIODS)} or pass start/end"
            )
        params = {"by_code": commodity}
        if as_of:
            params["as_of"] = as_of
        payload = self.client.get(f"/v1/prices/{period}", params=params)
        return self.client.unwrap(payload)


# --------------------------------------------------------------------------- #
# List commodities
# --------------------------------------------------------------------------- #
class ListCommoditiesInput(BaseModel):
    """No arguments: returns the catalog of available commodities."""


class ListCommoditiesTool(_BaseOilPriceTool):
    name: str = "oilprice_list_commodities"
    description: str = (
        "List all commodities available from OilPriceAPI, grouped by category "
        "(oil, natural gas, metals, forex, coal, etc.). Call this to discover "
        "valid commodity codes before calling latest or historical tools."
    )
    args_schema: Type[BaseModel] = ListCommoditiesInput

    def _run(self) -> Dict[str, Any]:
        payload = self.client.get("/v1/commodities")
        return self.client.unwrap(payload)


# --------------------------------------------------------------------------- #
# Futures quote & curve
# --------------------------------------------------------------------------- #
class FuturesInput(BaseModel):
    contract: str = Field(
        "ice-brent",
        description=(
            "Futures contract: ice-brent (or brent), ice-wti (or wti), or "
            "ice-gasoil (or gasoil), nbp-gas (or nbp), irish-power (or isem). "
            "Defaults to ice-brent."
        ),
    )


class FuturesTool(_BaseOilPriceTool):
    name: str = "oilprice_futures"
    description: str = (
        "Get the latest front-month futures quote for an ICE energy contract. "
        "Valid contracts: ice-brent, ice-wti, ice-gasoil. nbp-gas (UK NBP gas, "
        "pence per therm) and irish-power (Irish SEM baseload power, EUR per "
        "MWh) return the full daily settlement curve instead."
    )
    args_schema: Type[BaseModel] = FuturesInput

    def _run(self, contract: str = "ice-brent") -> Dict[str, Any]:
        slug = self.client.resolve_contract(contract)
        payload = self.client.get(f"/v1/futures/{slug}")
        return self.client.unwrap(payload)


class FuturesCurveTool(_BaseOilPriceTool):
    name: str = "oilprice_futures_curve"
    description: str = (
        "Get the full forward futures curve (term structure) for an ICE energy "
        "contract (contango/backwardation). Valid contracts: ice-brent, ice-wti, "
        "ice-gasoil. Also nbp-gas (UK NBP gas, pence per therm) and irish-power "
        "(Irish SEM baseload power, EUR per MWh), which return daily settlements. "
        "Quarters, seasons and years of nbp-gas are averages derived "
        "from the months. Irish power is thinly traded, so a settlement may be "
        "an exchange estimate."
    )
    args_schema: Type[BaseModel] = FuturesInput

    def _run(self, contract: str = "ice-brent") -> Dict[str, Any]:
        slug = self.client.resolve_contract(contract)
        suffix = "" if slug in SETTLEMENT_CURVES else "/curve"
        payload = self.client.get(f"/v1/futures/{slug}{suffix}")
        return self.client.unwrap(payload)


# --------------------------------------------------------------------------- #
# Market overview (all prices)
# --------------------------------------------------------------------------- #
class MarketOverviewInput(BaseModel):
    """No arguments: returns a snapshot of all current prices."""


class MarketOverviewTool(_BaseOilPriceTool):
    name: str = "oilprice_market_overview"
    description: str = (
        "Get a one-call snapshot of all current commodity prices ('One Call, All Prices')."
    )
    args_schema: Type[BaseModel] = MarketOverviewInput

    def _run(self) -> Dict[str, Any]:
        payload = self.client.get("/v1/prices/all")
        return self.client.unwrap(payload)


__all__ = [
    "OilPriceLatestTool",
    "OilPriceLatestPriceTool",
    "OilPriceBatchTool",
    "OilPriceFuelSurchargeTool",
    "OilPriceVerifySignatureTool",
    "OilPriceHistoricalTool",
    "ListCommoditiesTool",
    "FuturesTool",
    "FuturesCurveTool",
    "MarketOverviewTool",
    "LatestPriceInput",
    "BatchPricesInput",
    "FuelSurchargeInput",
    "VerifySignatureInput",
    "HistoricalInput",
    "ListCommoditiesInput",
    "FuturesInput",
    "MarketOverviewInput",
]
