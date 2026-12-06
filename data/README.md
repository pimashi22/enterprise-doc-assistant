# Data folder

The application expects these six PDF files directly in this directory. The PDFs are excluded from version control by `.gitignore`; download them separately and retain the exact filenames below.

| Filename | Document | Source |
| --- | --- | --- |
| `apple_10k_2024.pdf` | Apple FY2024 Form 10-K | [SEC filing](https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm) |
| `microsoft_10k_2024.pdf` | Microsoft FY2024 Form 10-K | [SEC filing](https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/msft-20240630.htm) |
| `google_10k_2023.pdf` | Google FY2023 Form 10-K | [SEC filing](https://www.sec.gov/Archives/edgar/data/1652044/000165204424000022/goog-20231231.htm) |
| `cbsl_executive_summary_2024.pdf` | CBSL Annual Economic Review 2024 — executive summary | [CBSL publication page](https://www.cbsl.gov.lk/en/publications/economic-and-financial-reports/annual-economic-review/annual-economic-review-2024) |
| `cbsl_macroeconomic_developments_2024.pdf` | CBSL Annual Economic Review 2024 — macroeconomic developments | [CBSL publication page](https://www.cbsl.gov.lk/en/publications/economic-and-financial-reports/annual-economic-review/annual-economic-review-2024) |
| `cbsl_central_bank_policies_2024.pdf` | CBSL Annual Economic Review 2024 — central bank policies | [CBSL publication page](https://www.cbsl.gov.lk/en/publications/economic-and-financial-reports/annual-economic-review/annual-economic-review-2024) |

## Obtain the PDFs

1. Download or create the `data/` directory at the project root.
2. Open each SEC filing link above. The SEC sources are web pages, so save or convert each filing to PDF (for example, with the browser's Print to PDF option). Name the resulting files exactly `apple_10k_2024.pdf`, `microsoft_10k_2024.pdf`, and `google_10k_2023.pdf`.
3. Open the CBSL Annual Economic Review 2024 publication page and obtain the report. Save or export its executive summary, macroeconomic developments, and central bank policies sections as separate PDFs named `cbsl_executive_summary_2024.pdf`, `cbsl_macroeconomic_developments_2024.pdf`, and `cbsl_central_bank_policies_2024.pdf`.
4. Confirm that all six PDFs are directly inside `data/` and that each filename and extension match the table.
5. From the project root, build or rebuild the local index with `python src/build_vectorstore.py`.

The build script reports a helpful error and lists all six expected names if no PDFs are found. Rebuilding replaces the existing Chroma collection rather than appending duplicate chunks.
