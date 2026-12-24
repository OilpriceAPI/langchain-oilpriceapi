"""LangChain integration for OilPriceAPI.

Real-time and historical oil, gas, and commodity prices, batch quotes, carrier
fuel surcharges, ICE futures curves, and Ed25519 zero-hallucination cryptographic
signature verification.
"""

from langchain_oilpriceapi.client import (
    OilPriceAPIClient,
    OilPriceAPIError,
    OilPricePaymentRequiredError,
)
from langchain_oilpriceapi.provenance import verify_price_signature
from langchain_oilpriceapi.toolkit import OilPriceAPIToolkit
from langchain_oilpriceapi.tools import (
    FuturesCurveTool,
    FuturesTool,
    ListCommoditiesTool,
    MarketOverviewTool,
    OilPriceBatchTool,
    OilPriceFuelSurchargeTool,
    OilPriceHistoricalTool,
    OilPriceLatestPriceTool,
    OilPriceLatestTool,
    OilPriceVerifySignatureTool,
)

__version__ = "0.2.0"

__all__ = [
    "OilPriceAPIToolkit",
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
    "OilPriceAPIClient",
    "OilPriceAPIError",
    "OilPricePaymentRequiredError",
    "verify_price_signature",
]
