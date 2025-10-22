from sec_edgar_downloader import Downloader
from typing import List, Dict
from pathlib import Path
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
        filing_types: List[str] = ["10-K", "10-Q", "8-K"],
        num_filings: int = 5,
    ) -> Dict[str, int]:
        """
        Download SEC filings for a given ticker.

        Args:
            ticker: Stock ticker symbol (e.g., 'TSLA', 'NVDA', 'NFLX')
            filing_types: List of filing types to download
            num_filings: Number of each filing type to download

        Returns:
            Dictionary with filing type as key and count of downloaded files as value
        """
        results = {}
        for filing_type in filing_types:
            try:
                count = self.downloader.get(
                    filing_type, ticker, amount=num_filings, download_details=True
                )
                results[filing_type] = count
                print(f"Downloaded {count} {filing_type} filings for {ticker}")
            except Exception as e:
                print(f"Error downloading {filing_type} for {ticker}: {e}")
                results[filing_type] = 0
        return results

    def download_multiple_companies(
        self,
        tickers: List[str] = ["TSLA", "NVDA", "NFLX"],
        filing_types: List[str] = ["10-K", "10-Q", "8-K"],
        num_filings: int = 5,
    ) -> Dict[str, Dict[str, int]]:
        """
        Download SEC filings for multiple companies.

        Args:
            tickers: List of stock ticker symbols
            filing_types: List of filing types to download
            num_filings: Number of each filing type to download

        Returns:
            Nested dictionary with ticker -> filing type -> count
        """
        all_results = {}
        for ticker in tickers:
            print(f"\nDownloading filings for {ticker}...")
            results = self.download_filings(ticker, filing_types, num_filings)
            all_results[ticker] = results
        return all_results


# Example usage
if __name__ == "__main__":
    downloader = SECDownloader()
    results = downloader.download_multiple_companies(
        tickers=["TSLA", "NVDA", "NFLX"],
        filing_types=["10-K", "10-Q", "8-K"],
        num_filings=3,
    )
    print("\nDownload Summary:")
    print(results)
