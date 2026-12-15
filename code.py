import re, pandas as pd, requests

base_host = "https://files.data.gouv.fr"
dir_2018 = "/ineris/lcsqa/concentrations-de-polluants-atmospheriques-reglementes/old/2018/"

links_18 = [
    l for l in re.findall(r'href="([^"]+)"', requests.get(base_host + dir_2018).text)
    if not l.startswith("?") and not l.endswith("/")
]
print(f"Total files in old/2018/: {len(links_18)}")
print("Sample links:", links_18[:6])

# Test reading the first CSV in old/2018/ with utf-8-sig
first_csv = next(l for l in links_18 if l.endswith(".csv"))
csv_url = first_csv if first_csv.startswith("http") else base_host + first_csv
df18 = pd.read_csv(csv_url, sep=";", encoding="utf-8-sig", nrows=2)
print("2018 CSV columns:", list(df18.columns))