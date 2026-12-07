import argparse
import time
import urllib.request
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

parser = argparse.ArgumentParser(description="Download the 14 arXiv PDFs for the ColPali testbed.")
parser.add_argument("--csv", default=str(HERE / "papers_arxiv_ids.csv"))
parser.add_argument("--out", default=str(ROOT / "data" / "pdfs"))
args = parser.parse_args()

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

arxiv_df = pd.read_csv(args.csv)

for _, row in arxiv_df.iterrows():
    dest = out_dir / f"{row['paper_id']}.pdf"
    if not dest.exists():
        print(f"Downloading {row['paper_id']} ({row['arxiv_id']}) -> {dest}")
        urllib.request.urlretrieve(row["pdf_url"], dest)
        time.sleep(1.0)
    else:
        print(f"Already exists: {dest.name}")

print(f"Done. {len(list(out_dir.glob('*.pdf')))} PDFs ready in {out_dir}")
