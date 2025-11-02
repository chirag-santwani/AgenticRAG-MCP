from sec_edgar_downloader import Downloader
from typing import List, Dict, Optional
from pathlib import Path
from datetime import datetime, timedelta
from backend.config.settings import settings


class SECDownloader:
    """Download SEC filings for specified companies."""

    def __init__(self, download_folder: str = "data/filings"):
        self.download_folder = Path(download_folder)
        self.download_folder.mkdir(parents=True, exist_ok=True)
        self.downloader = Downloader(
            company_name="MyCompany",
            email_address=settings.sec_user_agent,
            download_folder=str(self.download_folder),
        )

    def download_filings(
        self,
        ticker: str,
        filing_type: str,
        amount: int,
        after_date: Optional[str] = None,
        before_date: Optional[str] = None,
    ) -> int:
        """
        Download SEC filings for a given ticker and filing type.

        Args:
            ticker: Stock ticker symbol (e.g., 'TSLA', 'NVDA', 'NFLX')
            filing_type: Filing type to download (e.g., '10-K', '10-Q', '8-K')
            amount: Number of filings to download
            after_date: Download filings after this date (YYYY-MM-DD format)
            before_date: Download filings before this date (YYYY-MM-DD format)

        Returns:
            Count of downloaded files
        """
        try:
            count = self.downloader.get(
                filing_type,
                ticker,
                limit=amount,
                after=after_date,
                before=before_date,
                download_details=True,
            )
            print(f"Downloaded {count} {filing_type} filings for {ticker}")
            return count
        except Exception as e:
            print(f"Error downloading {filing_type} for {ticker}: {e}")
            return 0

    def download_quarterly_filings(
        self, ticker: str, quarters: int = 8
    ) -> Dict[str, int]:
        """
        Download last N quarters of 10-Q filings.

        Args:
            ticker: Stock ticker symbol
            quarters: Number of quarters to download (default: 8)

        Returns:
            Dictionary with filing type and count
        """
        count = self.download_filings(ticker, "10-Q", amount=quarters)
        return {"10-Q": count}

    def download_annual_filings(
        self, ticker: str, years: int = 2
    ) -> Dict[str, int]:
        """
        Download last N years of 10-K filings.

        Args:
            ticker: Stock ticker symbol
            years: Number of years to download (default: 2)

        Returns:
            Dictionary with filing type and count
        """
        count = self.download_filings(ticker, "10-K", amount=years)
        return {"10-K": count}

    def download_current_filings(
        self, ticker: str, months: int = 6
    ) -> Dict[str, int]:
        """
        Download 8-K filings from last N months.

        Args:
            ticker: Stock ticker symbol
            months: Number of months to look back (default: 6)

        Returns:
            Dictionary with filing type and count
        """
        # Calculate date from N months ago
        after_date = (datetime.now() - timedelta(days=months * 30)).strftime("%Y-%m-%d")

        count = self.download_filings(
            ticker, "8-K", amount=50, after_date=after_date  # Set high limit, filter by date
        )
        return {"8-K": count}

    def download_all_required_filings(
        self, ticker: str
    ) -> Dict[str, int]:
        """
        Download all required filings for a ticker:
        - Last 8 quarters of 10-Q
        - Last 2 years of 10-K
        - Last 6 months of 8-K

        Args:
            ticker: Stock ticker symbol

        Returns:
            Dictionary with filing type as key and count as value
        """
        print(f"\nDownloading filings for {ticker}...")

        results = {}

        # Download 10-Q (last 8 quarters)
        print(f"Downloading 10-Q filings (last 8 quarters)...")
        results.update(self.download_quarterly_filings(ticker, quarters=8))

        # Download 10-K (last 2 years)
        print(f"Downloading 10-K filings (last 2 years)...")
        results.update(self.download_annual_filings(ticker, years=2))

        # Download 8-K (last 6 months)
        print(f"Downloading 8-K filings (last 6 months)...")
        results.update(self.download_current_filings(ticker, months=6))

        return results

    def download_multiple_companies(
        self, tickers: List[str]
    ) -> Dict[str, Dict[str, int]]:
        """
        Download all required filings for multiple companies.

        Args:
            tickers: List of stock ticker symbols

        Returns:
            Nested dictionary with ticker -> filing type -> count
        """
        all_results = {}
        for ticker in tickers:
            results = self.download_all_required_filings(ticker)
            all_results[ticker] = results

        print("\n" + "="*50)
        print("Download Summary:")
        print("="*50)
        for ticker, filings in all_results.items():
            print(f"\n{ticker}:")
            for filing_type, count in filings.items():
                print(f"  {filing_type}: {count} filings")

        return all_results


# Example usage
if __name__ == "__main__":
    downloader = SECDownloader()

    # Download for single ticker
    # results = downloader.download_all_required_filings("TSLA")

    # Download for multiple tickers
    results = downloader.download_multiple_companies(
        tickers=["TSLA", "NVDA", "NFLX"]
    )
