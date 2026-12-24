"""Example: a LangChain agent using the OilPriceAPI toolkit.

Requires an OpenAI key (or swap in any LangChain chat model) and an
OilPriceAPI key:

    pip install langchain-oilpriceapi langchain langchain-openai langgraph
    export OPENAI_API_KEY=sk-...
    export OILPRICEAPI_KEY=...

    python examples/agent_example.py
"""

import os

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from langchain_oilpriceapi import OilPriceAPIToolkit


def main() -> None:
    # Reads OILPRICEAPI_KEY from the environment; all tools share one client.
    toolkit = OilPriceAPIToolkit(api_key=os.environ["OILPRICEAPI_KEY"])
    tools = toolkit.get_tools()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    agent = create_react_agent(llm, tools)

    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    "What is the current price of Brent crude, and how does "
                    "it compare to WTI?",
                )
            ]
        }
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
