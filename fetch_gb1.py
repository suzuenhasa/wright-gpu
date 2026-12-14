#!/usr/bin/env python3
"""Download and parse the official Wu et al. (2016 eLife) complete 20^4 = 160,000
Protein G (GB1) 4-site fitness landscape into binary arrays for wright_gpu."""
import os
import urllib.request
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_MAP = {c: i for i, c in enumerate(AA)}
URL = "https://cdn.elifesciences.org/articles/16965/elife-16965-supp1-v4.xlsx"

def main():
    os.makedirs("data", exist_ok=True)
    xlsx_path = "data/gb1_wu2016.xlsx"
    if not os.path.exists(xlsx_path):
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, xlsx_path)
        print(f"Saved {xlsx_path} ({os.path.getsize(xlsx_path) / 1e6:.2f} MB)")

    import openpyxl
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active

    fit = np.zeros(160000, dtype=np.float32)
    meas = np.zeros(160000, dtype=np.uint8)
    n_ok = 0
    for idx, row in enumerate(ws.iter_rows(values_only=True)):
        if idx == 0 or not row or not row[0]:
            continue
        seq = str(row[0]).strip()
        if len(seq) != 4 or any(c not in AA_MAP for c in seq):
            continue
        val = row[4]  # Column 4: Fitness (WT VDGV = 1.000)
        if val is None:
            continue
        code = ((AA_MAP[seq[0]] * 20 + AA_MAP[seq[1]]) * 20 + AA_MAP[seq[2]]) * 20 + AA_MAP[seq[3]]
        fit[code] = float(val)
        meas[code] = 1
        n_ok += 1

    fit.tofile("data/gb1_fit_160k.f32")
    meas.tofile("data/gb1_meas_160k.u8")
    wt_idx = ((AA_MAP['V'] * 20 + AA_MAP['D']) * 20 + AA_MAP['G']) * 20 + AA_MAP['V']
    top_idx = int(np.argmax(fit))
    top_seq = f"{AA[top_idx//8000]}{AA[(top_idx//400)%20]}{AA[(top_idx//20)%20]}{AA[top_idx%20]}"
    print(f"Parsed {n_ok:,} / 160,000 GB1 variants | WT VDGV = {fit[wt_idx]:.4f} | Global Peak {top_seq} = {fit[top_idx]:.4f}")

if __name__ == "__main__":
    main()
