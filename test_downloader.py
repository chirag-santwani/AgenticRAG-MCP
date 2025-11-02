"""
Test SEC Downloader - Download all reports for a company

Usage:
    python test_downloader.py [TICKER]

Examples:
    python test_downloader.py AAPL
    python test_downloader.py TSLA
"""

import sys
from backend.data_pipeline.downloader import SECDownloader


def main():
    # Get ticker from command line argument or use default
    if len(sys.argv) > 1:
        ticker = sys.argv[1].upper()
    else:
        ticker = "TSLA"
        print(f"No ticker specified, using default: {ticker}")
        print("Usage: python test_downloader.py [TICKER]\n")

    print("=" * 60)
    print(f"Downloading SEC Filings for {ticker}")
    print("=" * 60)
    print("Filing types: 10-K (Annual), 10-Q (Quarterly), 8-K (Current)")
    print()

    # Initialize downloader
    downloader = SECDownloader()

    # Download all required filings (10-K, 10-Q, 8-K)
    results = downloader.download_all_required_filings(ticker)

    print("\n" + "=" * 60)
    print("Download Complete!")
    print("=" * 60)
    print(f"\nDownload Summary for {ticker}:")
    for filing_type, count in results.items():
        print(f"  {filing_type}: {count} filings downloaded")


if __name__ == "__main__":
    main()
1