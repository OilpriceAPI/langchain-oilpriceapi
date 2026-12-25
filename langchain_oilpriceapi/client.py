"""Thin HTTP client shared by all OilPriceAPI LangChain tools.

Supports:
    - Real-time & historical prices, batch lookups, futures curves, and fuel surcharges
    - Ed25519 cryptographic provenance receipt extraction & optional verification
    - Actionable HTTP 402 recovery with instant $9 one-time credit packs

API reference: https://docs.oilpriceapi.com
Base URL: https://api.oilpriceapi.com
Auth: ``Authorization: Token <key>`` (get a key at https://www.oilpriceapi.com)
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import httpx

from langchain_oilpriceapi.provenance import (
    DEFAULT_JWKS_URL,
    extract_signature_headers,
    verify_price_signature,
)

DEFAULT_BASE_URL = "https://api.oilpriceapi.com"
CREDIT_PACK_URL = "https://www.oilpriceapi.com/pricing#credits"
CREDIT_PACK_ENDPOINT = "POST /billing/credit_purchases"
CREDIT_PACK_PRICE_USD = 9

# Map the supported futures contracts to their URL slugs,
# accepting a few common aliases so the LLM does not have to be exact.
FUTURES_CONTRACTS = {
    "ice-brent": "ice-brent",
    "brent": "ice-brent",
    "ice-wti": "ice-wti",
    "wti": "ice-wti",
    "ice-gasoil": "ice-gasoil",
    "gasoil": "ice-gasoil",
    "nbp-gas": "nbp-gas",
    "nbp": "nbp-gas",
    "irish-power": "irish-power",
    "isem": "irish-power",
}

# Daily settlement curves: the base route returns the whole curve, and there is
# no /curve route.
SETTLEMENT_CURVES = {"nbp-gas", "irish-power"}


class OilPriceAPIError(RuntimeError):
    """Raised when OilPriceAPI returns an error or is unreachable."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        error_code: Optional[str] = None,
        remediation_url: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.remediation_url = remediation_url


class OilPricePaymentRequiredError(OilPriceAPIError):
    """Raised on HTTP 402 Payment Required with $9 credit-pack recovery metadata."""

    def __init__(
        self,
        message: str,
        *,
        error_code: Optional[str] = "PAYMENT_REQUIRED",
        remediation_url: Optional[str] = None,
        credit_pack_url: str = CREDIT_PACK_URL,
        credit_pack_endpoint: str = CREDIT_PACK_ENDPOINT,
        credit_pack_price_usd: int = CREDIT_PACK_PRICE_USD,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=402,
            error_code=error_code,
            remediation_url=remediation_url or credit_pack_url,
        )
        self.credit_pack_url = credit_pack_url
        self.credit_pack_endpoint = credit_pack_endpoint
        self.credit_pack_price_usd = credit_pack_price_usd
        self.payload = payload or {}


class OilPriceAPIClient:
    """Small ``httpx``-backed client for the OilPriceAPI REST endpoints.

    An API key is required for the production endpoints. Provide it via the
    ``api_key`` argument or the ``OILPRICEAPI_KEY`` environment variable. Get a
    key at https://www.oilpriceapi.com.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        verify_signatures: bool = False,
        jwks: Optional[Dict[str, Any]] = None,
        jwks_url: str = DEFAULT_JWKS_URL,
    ) -> None:
        self.api_key = api_key or os.environ.get("OILPRICEAPI_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.verify_signatures = verify_signatures
        self.jwks = jwks
        self.jwks_url = jwks_url

    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            raise OilPriceAPIError(
                "No API key configured. Pass api_key=... or set the "
                "OILPRICEAPI_KEY environment variable. Get a key at "
                "https://www.oilpriceapi.com."
            )
        return {
            "Authorization": f"Token {self.api_key}",
            "Accept": "application/json",
            "X-SDK-Name": "langchain-oilpriceapi",
        }

    def _build_402_error(self, resp: httpx.Response, url: str) -> OilPricePaymentRequiredError:
        payload: Dict[str, Any] = {}
        try:
            parsed = resp.json()
            if isinstance(parsed, dict):
                payload = parsed
        except ValueError:
            payload = {}

        options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
        purchase_credits = (
            options.get("purchase_credits")
            if isinstance(options.get("purchase_credits"), dict)
            else {}
        )
        credit_url = purchase_credits.get("url") or CREDIT_PACK_URL
        credit_endpoint = purchase_credits.get("endpoint") or CREDIT_PACK_ENDPOINT
        remediation_url = (
            payload.get("upgrade_url")
            or payload.get("remediation_url")
            or credit_url
        )

        err_obj = payload.get("error")
        if isinstance(err_obj, dict):
            detail = err_obj.get("message") or str(err_obj)
            err_code = err_obj.get("code") or "PAYMENT_REQUIRED"
        else:
            detail = (
                payload.get("message")
                or (str(err_obj) if err_obj else "")
                or resp.text[:250]
            )
            err_code = payload.get("code") or "PAYMENT_REQUIRED"

        msg = (
            f"Payment Required (402) for {url}: {detail or 'Quota or plan limit reached'}. "
            f"Recover immediately with a one-time ${CREDIT_PACK_PRICE_USD} credit pack at "
            f"{credit_url} (or via {credit_endpoint})."
        )
        return OilPricePaymentRequiredError(
            msg,
            error_code=str(err_code),
            remediation_url=str(remediation_url),
            credit_pack_url=str(credit_url),
            credit_pack_endpoint=str(credit_endpoint),
            credit_pack_price_usd=CREDIT_PACK_PRICE_USD,
            payload=payload,
        )

    def _handle_response(
        self, resp: httpx.Response, url: str
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if resp.status_code == 401:
            raise OilPriceAPIError(
                "Authentication failed (401). Check your OilPriceAPI key.",
                status_code=401,
                error_code="UNAUTHORIZED",
            )
        if resp.status_code == 402:
            raise self._build_402_error(resp, url)
        if resp.status_code == 429:
            raise OilPriceAPIError(
                "Rate limit exceeded (429). Slow down, batch requests via "
                "POST /v1/prices/batch, or add a $9 credit pack at "
                f"{CREDIT_PACK_URL}.",
                status_code=429,
                error_code="RATE_LIMIT_EXCEEDED",
                remediation_url=CREDIT_PACK_URL,
            )
        if resp.status_code >= 400:
            raise OilPriceAPIError(
                f"OilPriceAPI returned HTTP {resp.status_code} for {url}: "
                f"{resp.text[:300]}",
                status_code=resp.status_code,
            )

        try:
            parsed = resp.json()
        except ValueError as exc:
            raise OilPriceAPIError(
                f"Could not parse JSON from {url}: {resp.text[:300]}"
            ) from exc

        raw_body = getattr(resp, "content", None)
        if raw_body is None:
            raw_body = getattr(resp, "text", "").encode("utf-8")
        resp_headers = getattr(resp, "headers", None) or {}
        sig_headers = extract_signature_headers(resp_headers)

        receipt: Dict[str, Any] = {
            "signed": len(sig_headers) == 4,
            "headers": sig_headers,
            "raw_body": raw_body.decode("utf-8", errors="replace")
            if isinstance(raw_body, (bytes, bytearray))
            else str(raw_body),
        }

        if self.verify_signatures:
            verification = verify_price_signature(
                raw_body=raw_body,
                headers=resp_headers,
                jwks=self.jwks,
                jwks_url=self.jwks_url,
                timeout=self.timeout,
            )
            receipt["verification"] = verification
            if not verification["verified"]:
                raise OilPriceAPIError(
                    f"Ed25519 signature verification failed for {url}: "
                    f"{verification['reason']}",
                    error_code="INVALID_SIGNATURE",
                )

        return parsed, receipt

    def get_with_receipt(
        self, path: str, params: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """GET ``path`` and return ``(parsed_json, provenance_receipt)``."""
        url = f"{self.base_url}{path}"
        try:
            resp = httpx.get(
                url,
                headers=self._headers(),
                params=params,
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise OilPriceAPIError(f"Request to {url} failed: {exc}") from exc
        return self._handle_response(resp, url)

    def post_with_receipt(
        self,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """POST ``path`` with JSON body and return ``(parsed_json, provenance_receipt)``."""
        url = f"{self.base_url}{path}"
        headers = self._headers()
        headers["Content-Type"] = "application/json"
        try:
            resp = httpx.post(
                url,
                headers=headers,
                json=json_body,
                params=params,
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise OilPriceAPIError(f"Request to {url} failed: {exc}") from exc
        return self._handle_response(resp, url)

    def get(
        self, path: str, params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """GET ``path`` and return the parsed JSON body."""
        parsed, _ = self.get_with_receipt(path, params=params)
        return parsed

    def post(
        self,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """POST ``path`` with a JSON payload and return the parsed JSON body."""
        parsed, _ = self.post_with_receipt(path, json_body=json_body, params=params)
        return parsed

    @staticmethod
    def unwrap(payload: Dict[str, Any]) -> Any:
        """Return the ``data`` envelope OilPriceAPI wraps responses in."""
        if isinstance(payload, dict) and "data" in payload:
            return payload["data"]
        return payload

    def resolve_contract(self, contract: str) -> str:
        """Resolve a futures contract alias to its API slug."""
        slug = FUTURES_CONTRACTS.get((contract or "").lower().strip())
        if not slug:
            raise OilPriceAPIError(
                f"Unknown contract {contract!r}. Valid: "
                f"{sorted(set(FUTURES_CONTRACTS.values()))}"
            )
        return slug


__all__ = [
    "CREDIT_PACK_ENDPOINT",
    "CREDIT_PACK_PRICE_USD",
    "CREDIT_PACK_URL",
    "DEFAULT_BASE_URL",
    "FUTURES_CONTRACTS",
    "OilPriceAPIClient",
    "OilPriceAPIError",
    "OilPricePaymentRequiredError",
]
