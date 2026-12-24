"""OilPriceAPIToolkit: hand a LangChain agent the full OilPriceAPI tool set."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict

from langchain_oilpriceapi.client import DEFAULT_BASE_URL, OilPriceAPIClient
from langchain_oilpriceapi.provenance import DEFAULT_JWKS_URL
from langchain_oilpriceapi.tools import (
    FuturesCurveTool,
    FuturesTool,
    ListCommoditiesTool,
    MarketOverviewTool,
    OilPriceBatchTool,
    OilPriceFuelSurchargeTool,
    OilPriceHistoricalTool,
    OilPriceLatestTool,
    OilPriceVerifySignatureTool,
)


class OilPriceAPIToolkit(BaseModel):
    """Toolkit bundling all OilPriceAPI tools for a LangChain agent.

    Example::

        from langchain_oilpriceapi import OilPriceAPIToolkit

        toolkit = OilPriceAPIToolkit()          # reads OILPRICEAPI_KEY
        tools = toolkit.get_tools()             # -> list[BaseTool]
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: OilPriceAPIClient

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        verify_signatures: bool = False,
        jwks: Optional[Dict[str, Any]] = None,
        jwks_url: str = DEFAULT_JWKS_URL,
        client: Optional[OilPriceAPIClient] = None,
    ) -> None:
        super().__init__(
            client=client
            or OilPriceAPIClient(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                verify_signatures=verify_signatures,
                jwks=jwks,
                jwks_url=jwks_url,
            )
        )

    def get_tools(self) -> List[BaseTool]:
        """Return every OilPriceAPI tool, wired to the shared client."""
        return [
            OilPriceLatestTool(client=self.client),
            OilPriceBatchTool(client=self.client),
            OilPriceFuelSurchargeTool(client=self.client),
            OilPriceVerifySignatureTool(client=self.client),
            OilPriceHistoricalTool(client=self.client),
            ListCommoditiesTool(client=self.client),
            FuturesTool(client=self.client),
            FuturesCurveTool(client=self.client),
            MarketOverviewTool(client=self.client),
        ]


__all__ = ["OilPriceAPIToolkit"]
