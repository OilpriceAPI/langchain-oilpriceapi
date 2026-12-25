"""Unit tests for langchain-oilpriceapi (real Ed25519 vectors + mocked HTTP)."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Dict, Optional, Tuple

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from langchain_core.tools import BaseTool

from langchain_oilpriceapi import (
    FuturesCurveTool,
    FuturesTool,
    ListCommoditiesTool,
    MarketOverviewTool,
    OilPriceAPIClient,
    OilPriceAPIError,
    OilPriceAPIToolkit,
    OilPriceBatchTool,
    OilPriceFuelSurchargeTool,
    OilPriceHistoricalTool,
    OilPriceLatestPriceTool,
    OilPriceLatestTool,
    OilPricePaymentRequiredError,
    OilPriceVerifySignatureTool,
    verify_price_signature,
)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _make_signed_fixture(
    body_obj: Dict[str, Any],
    *,
    kid: str = "opa-ed25519-test-v1",
    timestamp: str = "2026-12-24T02:00:00Z",
) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
    """Generate a real Ed25519 keypair, JWKS, and signed OilPriceAPI receipt."""
    private_key = Ed25519PrivateKey.generate()
    public_bytes = private_key.public_key().public_bytes(
        encoding=Encoding.Raw, format=PublicFormat.Raw
    )
    jwks = {
        "keys": [
            {
                "kty": "OKP",
                "crv": "Ed25519",
                "alg": "EdDSA",
                "use": "sig",
                "kid": kid,
                "x": _b64url(public_bytes),
            }
        ]
    }
    raw_body = json.dumps(body_obj, separators=(",", ":"))
    content_sha256 = hashlib.sha256(raw_body.encode("utf-8")).hexdigest()
    canonical = f"{timestamp}.{content_sha256}".encode("utf-8")
    sig_bytes = private_key.sign(canonical)
    headers = {
        "X-OilPriceAPI-Key-Id": kid,
        "X-OilPriceAPI-Signature-Timestamp": timestamp,
        "X-OilPriceAPI-Content-SHA256": content_sha256,
        "X-OilPriceAPI-Signature": f"v1={_b64url(sig_bytes)}",
    }
    return raw_body, headers, jwks


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        json_data: Any = None,
        text: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.status_code = status_code
        self._json = json_data
        if text is not None:
            self.text = text
        elif json_data is not None:
            self.text = json.dumps(json_data, separators=(",", ":"))
        else:
            self.text = ""
        self.content = self.text.encode("utf-8")
        self.headers = headers or {}

    def json(self) -> Any:
        if self._json is None:
            raise ValueError("not json")
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=httpx.Request("GET", "https://api.oilpriceapi.com"),
                response=httpx.Response(self.status_code),
            )


def _patch_get(monkeypatch: pytest.MonkeyPatch, capture: dict, response: _FakeResponse) -> None:
    def fake_get(url: str, headers=None, params=None, timeout=None):
        capture["url"] = url
        capture["headers"] = headers
        capture["params"] = params
        capture["timeout"] = timeout
        return response

    monkeypatch.setattr(httpx, "get", fake_get)


def _patch_post(monkeypatch: pytest.MonkeyPatch, capture: dict, response: _FakeResponse) -> None:
    def fake_post(url: str, headers=None, json=None, params=None, timeout=None):
        capture["url"] = url
        capture["headers"] = headers
        capture["json"] = json
        capture["params"] = params
        capture["timeout"] = timeout
        return response

    monkeypatch.setattr(httpx, "post", fake_post)


@pytest.fixture
def client() -> OilPriceAPIClient:
    return OilPriceAPIClient(api_key="test-key")


# --------------------------------------------------------------------------- #
# Toolkit & schema wiring
# --------------------------------------------------------------------------- #
def test_toolkit_exposes_all_tools(client: OilPriceAPIClient) -> None:
    toolkit = OilPriceAPIToolkit(client=client)
    tools = toolkit.get_tools()
    assert len(tools) == 9
    assert all(isinstance(t, BaseTool) for t in tools)
    names = {t.name for t in tools}
    assert {
        "oilprice_latest_price",
        "oilprice_batch_prices",
        "oilprice_fuel_surcharge",
        "oilprice_verify_signature",
        "oilprice_historical_prices",
        "oilprice_list_commodities",
        "oilprice_futures",
        "oilprice_futures_curve",
        "oilprice_market_overview",
    } == names
    for t in tools:
        assert t.description
        assert t.args_schema is not None


def test_latest_tool_backwards_compatible_alias() -> None:
    assert OilPriceLatestPriceTool is OilPriceLatestTool


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OILPRICEAPI_KEY", raising=False)
    tool = OilPriceLatestTool()
    with pytest.raises(OilPriceAPIError, match="OILPRICEAPI_KEY"):
        tool.invoke({"commodity": "BRENT_CRUDE_USD"})


# --------------------------------------------------------------------------- #
# 1. OilPriceLatestTool
# --------------------------------------------------------------------------- #
def test_latest_price_tool(monkeypatch: pytest.MonkeyPatch, client: OilPriceAPIClient) -> None:
    capture: dict = {}
    body = {"status": "success", "data": {"code": "BRENT_CRUDE_USD", "price": 90.48, "currency": "USD"}}
    raw_body, sig_headers, _ = _make_signed_fixture(body)
    _patch_get(monkeypatch, capture, _FakeResponse(200, body, text=raw_body, headers=sig_headers))

    tool = OilPriceLatestTool(client=client)
    out = tool.invoke({"commodity": "BRENT_CRUDE_USD", "include_receipt": True})
    assert out["price"] == 90.48
    assert out["provenance"]["signed"] is True
    assert out["provenance"]["headers"]["X-OilPriceAPI-Key-Id"] == "opa-ed25519-test-v1"
    assert capture["url"].endswith("/v1/prices/latest")
    assert capture["params"] == {"by_code": "BRENT_CRUDE_USD"}
    assert capture["headers"]["Authorization"] == "Token test-key"


def test_latest_price_empty_raises(client: OilPriceAPIClient) -> None:
    tool = OilPriceLatestTool(client=client)
    with pytest.raises(OilPriceAPIError):
        tool.invoke({"commodity": "   "})


# --------------------------------------------------------------------------- #
# 2. OilPriceBatchTool
# --------------------------------------------------------------------------- #
def test_batch_tool_posts_codes(monkeypatch: pytest.MonkeyPatch, client: OilPriceAPIClient) -> None:
    capture: dict = {}
    body = {
        "status": "success",
        "data": {
            "prices": [
                {"code": "BRENT_CRUDE_USD", "price": 90.48},
                {"code": "WTI_USD", "price": 86.12},
            ]
        },
    }
    _patch_post(monkeypatch, capture, _FakeResponse(200, body))

    tool = OilPriceBatchTool(client=client)
    out = tool.invoke({"codes": ["brent_crude_usd", "wti_usd"]})
    assert len(out["prices"]) == 2
    assert capture["url"].endswith("/v1/prices/batch")
    assert capture["json"] == {"codes": ["BRENT_CRUDE_USD", "WTI_USD"]}
    assert capture["headers"]["Content-Type"] == "application/json"


def test_batch_tool_validates_limits(client: OilPriceAPIClient) -> None:
    tool = OilPriceBatchTool(client=client)
    with pytest.raises(OilPriceAPIError, match="at least one"):
        tool.invoke({"codes": []})
    with pytest.raises(OilPriceAPIError, match="maximum per batch is 50"):
        tool.invoke({"codes": [f"CODE_{i}" for i in range(51)]})


# --------------------------------------------------------------------------- #
# 3. OilPriceFuelSurchargeTool
# --------------------------------------------------------------------------- #
def test_fuel_surcharge_ltl_carrier_with_receipt(
    monkeypatch: pytest.MonkeyPatch, client: OilPriceAPIClient
) -> None:
    capture: dict = {}
    body = {
        "status": "success",
        "data": {
            "carrier": "fedex-freight",
            "mode": "ltl",
            "rate_pct": 28.5,
            "effective_date": "2026-12-21",
        },
    }
    raw_body, sig_headers, _ = _make_signed_fixture(body)
    _patch_get(monkeypatch, capture, _FakeResponse(200, body, text=raw_body, headers=sig_headers))

    tool = OilPriceFuelSurchargeTool(client=client)
    out = tool.invoke({"carrier": "fedex-freight"})
    assert out["rate_pct"] == 28.5
    assert out["provenance"]["signed"] is True
    assert capture["url"].endswith("/v1/fuel-surcharge/fedex-freight/latest")


def test_fuel_surcharge_parcel_history(
    monkeypatch: pytest.MonkeyPatch, client: OilPriceAPIClient
) -> None:
    capture: dict = {}
    body = {"status": "success", "data": {"history": [{"rate_pct": 18.25}]}}
    _patch_get(monkeypatch, capture, _FakeResponse(200, body))

    tool = OilPriceFuelSurchargeTool(client=client)
    out = tool.invoke(
        {
            "carrier": "ups",
            "mode": "parcel",
            "service_level": "ground",
            "history": True,
            "include_receipt": False,
        }
    )
    assert out["history"][0]["rate_pct"] == 18.25
    assert capture["url"].endswith("/v1/fuel-surcharge/parcel/ups/history")
    assert capture["params"] == {"service_level": "ground"}


def test_fuel_surcharge_validation(client: OilPriceAPIClient) -> None:
    tool = OilPriceFuelSurchargeTool(client=client)
    with pytest.raises(OilPriceAPIError, match="mode must be"):
        tool.invoke({"mode": "air"})
    with pytest.raises(OilPriceAPIError, match="carrier slug is required"):
        tool.invoke({"history": True})


# --------------------------------------------------------------------------- #
# 4. OilPriceVerifySignatureTool & Ed25519 provenance
# --------------------------------------------------------------------------- #
def test_verify_signature_tool_valid_and_tamper_rejected(client: OilPriceAPIClient) -> None:
    body = {"status": "success", "data": {"code": "BRENT_CRUDE_USD", "price": 90.48}}
    raw_body, headers, jwks = _make_signed_fixture(body)

    tool = OilPriceVerifySignatureTool(client=client)
    ok = tool.invoke({"raw_body": raw_body, "headers": headers, "jwks": jwks})
    assert ok["verified"] is True
    assert ok["algorithm"] == "Ed25519"
    assert ok["key_id"] == "opa-ed25519-test-v1"
    assert ok["reason"] == "ok"

    # Tamper 1 digit in the price -> SHA-256 mismatch
    tampered_body = raw_body.replace("90.48", "99.48")
    bad_body = tool.invoke({"raw_body": tampered_body, "headers": headers, "jwks": jwks})
    assert bad_body["verified"] is False
    assert bad_body["reason"] == "CONTENT_SHA256_MISMATCH"

    # Tamper timestamp -> Ed25519 signature invalid
    tampered_headers = dict(headers)
    tampered_headers["X-OilPriceAPI-Signature-Timestamp"] = "2026-12-24T02:00:01Z"
    bad_ts = tool.invoke({"raw_body": raw_body, "headers": tampered_headers, "jwks": jwks})
    assert bad_ts["verified"] is False
    assert bad_ts["reason"] == "INVALID_SIGNATURE"

    # Missing v1= prefix
    bad_fmt_headers = dict(headers)
    bad_fmt_headers["X-OilPriceAPI-Signature"] = headers["X-OilPriceAPI-Signature"][3:]
    bad_fmt = tool.invoke({"raw_body": raw_body, "headers": bad_fmt_headers, "jwks": jwks})
    assert bad_fmt["verified"] is False
    assert "INVALID_SIGNATURE_FORMAT" in bad_fmt["reason"]

    # Unknown kid
    unknown_kid_headers = dict(headers)
    unknown_kid_headers["X-OilPriceAPI-Key-Id"] = "opa-ed25519-unknown"
    bad_kid = tool.invoke({"raw_body": raw_body, "headers": unknown_kid_headers, "jwks": jwks})
    assert bad_kid["verified"] is False
    assert "KEY_NOT_FOUND" in bad_kid["reason"]


def test_verify_signature_fetches_jwks_when_not_inline(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"status": "success", "data": {"code": "WTI_USD", "price": 86.12}}
    raw_body, headers, jwks = _make_signed_fixture(body)
    capture: dict = {}
    _patch_get(monkeypatch, capture, _FakeResponse(200, jwks))

    res = verify_price_signature(raw_body=raw_body, headers=headers)
    assert res["verified"] is True
    assert capture["url"] == "https://api.oilpriceapi.com/.well-known/jwks.json"


def test_client_auto_verify_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"status": "success", "data": {"code": "WTI_USD", "price": 86.12}}
    raw_body, headers, jwks = _make_signed_fixture(body)

    strict_client = OilPriceAPIClient(api_key="test-key", verify_signatures=True, jwks=jwks)
    _patch_get(monkeypatch, {}, _FakeResponse(200, body, text=raw_body, headers=headers))
    out = OilPriceLatestTool(client=strict_client).invoke({"commodity": "WTI_USD"})
    assert out["price"] == 86.12

    # Tampered body fails closed
    tampered = raw_body.replace("86.12", "10.00")
    _patch_get(monkeypatch, {}, _FakeResponse(200, body, text=tampered, headers=headers))
    with pytest.raises(OilPriceAPIError, match="Ed25519 signature verification failed"):
        OilPriceLatestTool(client=strict_client).invoke({"commodity": "WTI_USD"})


# --------------------------------------------------------------------------- #
# 5. Historical (with as_of), Commodities, Futures, Overview
# --------------------------------------------------------------------------- #
def test_historical_with_as_of(monkeypatch: pytest.MonkeyPatch, client: OilPriceAPIClient) -> None:
    capture: dict = {}
    _patch_get(monkeypatch, capture, _FakeResponse(200, {"data": {"prices": [{"price": 82.0}]}}))
    tool = OilPriceHistoricalTool(client=client)
    out = tool.invoke({"commodity": "WTI_USD", "period": "past_month", "as_of": "2026-10-01"})
    assert out["prices"][0]["price"] == 82.0
    assert capture["url"].endswith("/v1/prices/past_month")
    assert capture["params"] == {"by_code": "WTI_USD", "as_of": "2026-10-01"}


def test_other_tools(monkeypatch: pytest.MonkeyPatch, client: OilPriceAPIClient) -> None:
    capture: dict = {}
    _patch_get(monkeypatch, capture, _FakeResponse(200, {"data": {"ok": True}}))
    ListCommoditiesTool(client=client).invoke({})
    assert capture["url"].endswith("/v1/commodities")

    FuturesTool(client=client).invoke({"contract": "brent"})
    assert capture["url"].endswith("/v1/futures/ice-brent")

    FuturesCurveTool(client=client).invoke({"contract": "wti"})
    assert capture["url"].endswith("/v1/futures/ice-wti/curve")

    MarketOverviewTool(client=client).invoke({})
    assert capture["url"].endswith("/v1/prices/all")


# --------------------------------------------------------------------------- #
# 6. HTTP 402 $9 credit-pack recovery & error handling
# --------------------------------------------------------------------------- #
def test_402_raises_credit_pack_recovery_error(
    monkeypatch: pytest.MonkeyPatch, client: OilPriceAPIClient
) -> None:
    payload_402 = {
        "error": {
            "code": "FREE_TIER_QUOTA_EXCEEDED",
            "message": "Monthly free-tier quota exhausted.",
        },
        "options": {
            "purchase_credits": {
                "message": "Buy one-time credit packs for temporary overages",
                "url": "https://www.oilpriceapi.com/pricing#credits",
                "endpoint": "POST /billing/credit_purchases",
            }
        },
    }
    _patch_get(monkeypatch, {}, _FakeResponse(402, payload_402))
    tool = OilPriceLatestTool(client=client)
    with pytest.raises(OilPricePaymentRequiredError) as exc_info:
        tool.invoke({"commodity": "BRENT_CRUDE_USD"})

    err = exc_info.value
    assert isinstance(err, OilPriceAPIError)
    assert err.status_code == 402
    assert err.credit_pack_price_usd == 9
    assert err.credit_pack_url == "https://www.oilpriceapi.com/pricing#credits"
    assert err.credit_pack_endpoint == "POST /billing/credit_purchases"
    assert "$9" in str(err)
    assert "pricing#credits" in str(err)


def test_401_429_and_network_errors(
    monkeypatch: pytest.MonkeyPatch, client: OilPriceAPIClient
) -> None:
    tool = MarketOverviewTool(client=client)
    _patch_get(monkeypatch, {}, _FakeResponse(401, None, text="unauthorized"))
    with pytest.raises(OilPriceAPIError, match="401"):
        tool.invoke({})

    _patch_get(monkeypatch, {}, _FakeResponse(429, None, text="rate limited"))
    with pytest.raises(OilPriceAPIError, match="429"):
        tool.invoke({})

    def boom(*args, **kwargs):
        raise httpx.ConnectError("connection failed")

    monkeypatch.setattr(httpx, "get", boom)
    with pytest.raises(OilPriceAPIError, match="connection failed"):
        tool.invoke({})


@pytest.mark.parametrize("tool", [FuturesTool, FuturesCurveTool])
@pytest.mark.parametrize(
    "contract,slug",
    [
        ("nbp-gas", "nbp-gas"),
        ("NBP", "nbp-gas"),
        ("irish-power", "irish-power"),
        ("isem", "irish-power"),
    ],
)
def test_settlement_curves_use_the_base_route(
    monkeypatch: pytest.MonkeyPatch, client: OilPriceAPIClient, tool, contract, slug
) -> None:
    body = {"unit": "pence per therm", "contracts": [{"contract": "2027-01", "settlement": 163.2}]}
    capture: dict = {}
    _patch_get(monkeypatch, capture, _FakeResponse(200, body))
    assert tool(client=client).invoke({"contract": contract}) == body
    assert capture["url"].endswith(f"/v1/futures/{slug}")
