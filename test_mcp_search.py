"""Test MCP vector search directly"""
from backend.agents.tools import search_sec_filings

if __name__ == "__main__":
    print("Testing MCP search WITH filters (AAPL, 10-K)...")
    # Use invoke() method for LangChain tools
    result = search_sec_filings.invoke({
        'query': 'revenue sources',
        'top_k': 3,
        'company': 'AAPL',
        'filing_type': '10-K'
    })
    print(f"\n=== Final result ===")
    print(f"Type: {type(result)}")
    print(f"Length: {len(result)}")
    if result:
        print(f"\nFirst result keys: {result[0].keys() if isinstance(result[0], dict) else 'not a dict'}")
        print(f"\nResults:")
        for i, doc in enumerate(result, 1):
            print(f"\n[{i}] Ticker: {doc.get('ticker')}, Filing: {doc.get('filing_type')}, Score: {doc.get('score'):.3f}")
            print(f"    Section: {doc.get('section')}")
            print(f"    Text: {doc.get('text', '')[:150]}...")
    else:
        print("Empty result!")
