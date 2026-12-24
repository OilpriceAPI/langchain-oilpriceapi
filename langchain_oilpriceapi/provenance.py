"""Ed25519 cryptographic provenance verification for OilPriceAPI receipts.

OilPriceAPI signs price responses with Ed25519 keys published as a standard
JSON Web Key Set (JWKS) at:

    https://api.oilpriceapi.com/.well-known/jwks.json

Canonical signing specification:
    Headers:
        X-OilPriceAPI-Key-Id              -> JWK ``kid``
        X-OilPriceAPI-Signature-Timestamp -> Timestamp string included in signature
        X-OilPriceAPI-Content-SHA256      -> Lowercase hex SHA-256 of raw body bytes
        X-OilPriceAPI-Signature           -> ``v1=<base64url(ed25519_sig)>``

    Canonical UTF-8 message:
        ``{timestamp}.{content_sha256_hex}``
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from typing import Any, Dict, Mapping, Optional, Union

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

DEFAULT_JWKS_URL = "https://api.oilpriceapi.com/.well-known/jwks.json"

HEADER_KEY_ID = "X-OilPriceAPI-Key-Id"
HEADER_TIMESTAMP = "X-OilPriceAPI-Signature-Timestamp"
HEADER_CONTENT_SHA256 = "X-OilPriceAPI-Content-SHA256"
HEADER_SIGNATURE = "X-OilPriceAPI-Signature"

SIGNATURE_VERSION_PREFIX = "v1="
ED25519_SIGNATURE_LENGTH = 64
ED25519_PUBLIC_KEY_LENGTH = 32


def _b64url_decode(value: str) -> bytes:
    """Decode an unpadded or padded base64url string."""
    padded = value + "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def extract_signature_headers(headers: Mapping[str, str]) -> Dict[str, str]:
    """Extract canonical OilPriceAPI signature headers case-insensitively."""
    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    mapping = {
        HEADER_KEY_ID: lowered.get(HEADER_KEY_ID.lower(), ""),
        HEADER_TIMESTAMP: lowered.get(HEADER_TIMESTAMP.lower(), ""),
        HEADER_CONTENT_SHA256: lowered.get(HEADER_CONTENT_SHA256.lower(), ""),
        HEADER_SIGNATURE: lowered.get(HEADER_SIGNATURE.lower(), ""),
    }
    return {k: v for k, v in mapping.items() if v}


def fetch_jwks(
    jwks_url: str = DEFAULT_JWKS_URL, timeout: float = 15.0
) -> Dict[str, Any]:
    """Fetch OilPriceAPI's public JWKS document over HTTPS."""
    resp = httpx.get(
        jwks_url,
        headers={"Accept": "application/json"},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
        raise ValueError(f"Invalid JWKS document returned from {jwks_url}")
    return data


def _find_ed25519_public_key(
    jwks: Mapping[str, Any], key_id: str
) -> Optional[Ed25519PublicKey]:
    keys = jwks.get("keys")
    if not isinstance(keys, list):
        return None
    for jwk in keys:
        if not isinstance(jwk, Mapping):
            continue
        if (
            jwk.get("kid") == key_id
            and jwk.get("kty") == "OKP"
            and jwk.get("crv") == "Ed25519"
            and isinstance(jwk.get("x"), str)
        ):
            raw_pub = _b64url_decode(jwk["x"])
            if len(raw_pub) != ED25519_PUBLIC_KEY_LENGTH:
                return None
            return Ed25519PublicKey.from_public_bytes(raw_pub)
    return None


def verify_price_signature(
    raw_body: Union[bytes, str],
    headers: Mapping[str, str],
    jwks: Optional[Union[Dict[str, Any], str]] = None,
    jwks_url: str = DEFAULT_JWKS_URL,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Verify an Ed25519-signed OilPriceAPI HTTP response receipt.

    Args:
        raw_body: Exact raw HTTP response body bytes or UTF-8 string.
        headers: HTTP response headers containing the four
            ``X-OilPriceAPI-*`` signature headers (case-insensitive).
        jwks: Optional parsed JWKS dict or raw JWKS JSON string for 100%
            offline verification. When omitted, fetches ``jwks_url``.
        jwks_url: Public JWKS endpoint used when ``jwks`` is not supplied.
        timeout: HTTP timeout in seconds when fetching ``jwks_url``.

    Returns:
        Dict with keys ``verified`` (bool), ``key_id``, ``timestamp``,
        ``content_sha256``, ``algorithm``, and ``reason``.
    """
    body_bytes = (
        raw_body.encode("utf-8") if isinstance(raw_body, str) else bytes(raw_body)
    )
    computed_sha256 = hashlib.sha256(body_bytes).hexdigest()

    sig_headers = extract_signature_headers(headers)
    key_id = sig_headers.get(HEADER_KEY_ID, "")
    timestamp = sig_headers.get(HEADER_TIMESTAMP, "")
    declared_sha256 = sig_headers.get(HEADER_CONTENT_SHA256, "").lower()
    signature_header = sig_headers.get(HEADER_SIGNATURE, "")

    def _result(verified: bool, reason: str) -> Dict[str, Any]:
        return {
            "verified": verified,
            "key_id": key_id or None,
            "timestamp": timestamp or None,
            "content_sha256": computed_sha256,
            "algorithm": "Ed25519",
            "reason": reason,
        }

    missing = [
        name
        for name, val in (
            (HEADER_KEY_ID, key_id),
            (HEADER_TIMESTAMP, timestamp),
            (HEADER_CONTENT_SHA256, declared_sha256),
            (HEADER_SIGNATURE, signature_header),
        )
        if not val
    ]
    if missing:
        return _result(False, f"MISSING_HEADERS: {', '.join(missing)}")

    if not hmac.compare_digest(computed_sha256, declared_sha256):
        return _result(False, "CONTENT_SHA256_MISMATCH")

    if not signature_header.startswith(SIGNATURE_VERSION_PREFIX):
        return _result(False, "INVALID_SIGNATURE_FORMAT: expected v1=<base64url>")

    encoded_sig = signature_header[len(SIGNATURE_VERSION_PREFIX) :]
    try:
        sig_bytes = _b64url_decode(encoded_sig)
    except Exception:
        return _result(False, "INVALID_SIGNATURE_ENCODING")

    if len(sig_bytes) != ED25519_SIGNATURE_LENGTH:
        return _result(False, "INVALID_SIGNATURE_LENGTH")

    if jwks is None:
        try:
            jwks_doc = fetch_jwks(jwks_url=jwks_url, timeout=timeout)
        except Exception as exc:
            return _result(False, f"JWKS_FETCH_FAILED: {exc}")
    elif isinstance(jwks, str):
        try:
            jwks_doc = json.loads(jwks)
        except ValueError as exc:
            return _result(False, f"INVALID_JWKS_JSON: {exc}")
    else:
        jwks_doc = jwks

    public_key = _find_ed25519_public_key(jwks_doc, key_id)
    if public_key is None:
        return _result(False, f"KEY_NOT_FOUND: {key_id}")

    canonical = f"{timestamp}.{declared_sha256}".encode("utf-8")
    try:
        public_key.verify(sig_bytes, canonical)
    except InvalidSignature:
        return _result(False, "INVALID_SIGNATURE")

    return _result(True, "ok")


__all__ = [
    "DEFAULT_JWKS_URL",
    "HEADER_KEY_ID",
    "HEADER_TIMESTAMP",
    "HEADER_CONTENT_SHA256",
    "HEADER_SIGNATURE",
    "extract_signature_headers",
    "fetch_jwks",
    "verify_price_signature",
]
