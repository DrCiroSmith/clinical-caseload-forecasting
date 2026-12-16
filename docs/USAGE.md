# Usage guide

## Step by step

1. **Clone the repository:**
   ```bash
   git clone https://github.com/DrCiroSmith/clinical-caseload-forecasting.git
   ```

2. **Copy `.env.example` to `.env` and set your credentials:**
   - Edit `.env` with your own MySQL passwords.

3. **Put your Excel files (.xlsx) in the `data/` folder:**
   - Any file you want to explore, clean and analyze goes in `data/`.
   - Subfolders are fine.
   - `data/` is ignored by git, so these files stay on your machine.

4. **Start the environment with Docker:**
   ```bash
   docker compose up -d
   ```

5. **Open Jupyter in your browser:**
   - Go to `http://localhost:8888` (the token is printed in `docker compose logs jupyter`).
   - Notebooks live in the `notebooks/` folder.
   - Load, explore and clean Excel files with pandas and openpyxl. To read one sheet:
     ```python
     import pandas as pd
     xls = pd.ExcelFile("/data/your_file.xlsx")
     df_sheet1 = pd.read_excel(xls, "Sheet1")
     ```

6. **Load the cleaned data into MySQL:**
   - The Jupyter container receives the credentials from `.env` as environment variables.
     ```python
     import os
     import mysql.connector
     conn = mysql.connector.connect(
         host=os.environ["MYSQL_HOST"],
         user=os.environ["MYSQL_USER"],
         password=os.environ["MYSQL_PASSWORD"],
         database=os.environ["MYSQL_DATABASE"],
     )
     ```

7. **Version your notebooks and scripts:**
   - Commit and push what is in `notebooks/` and `scripts/`.

## Recommendations

- Never commit anything from `data/` or the `mysql/` volume.
- Keep encrypted backups of any sensitive data.
- Document your workflow and findings in Markdown files inside the repository.
