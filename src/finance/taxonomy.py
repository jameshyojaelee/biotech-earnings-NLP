"""GICS Health Care subsector taxonomy and benchmark mapping.

Classifies S&P 500 Health Care issuers into four economically distinct
subsectors so event studies compare biotech/biopharma calls against
biotech/biopharma peers rather than managed-care insurers or hospital chains.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class SubsectorSpec:
    key: str
    label: str
    short_label: str
    benchmark_etf: str
    color: str
    description: str


SUBSECTORS: Dict[str, SubsectorSpec] = {
    "biopharma": SubsectorSpec(
        key="biopharma",
        label="Biotech & Biopharma",
        short_label="Biopharma",
        benchmark_etf="IBB",
        color="#10B981",
        description="Large-cap biotechnology and R&D-driven pharmaceutical innovators",
    ),
    "medtech": SubsectorSpec(
        key="medtech",
        label="MedTech & Devices",
        short_label="MedTech",
        benchmark_etf="IHI",
        color="#38BDF8",
        description="Medical devices, surgical robotics, diagnostics hardware, and supplies",
    ),
    "tools": SubsectorSpec(
        key="tools",
        label="Life Sciences Tools",
        short_label="Life Sci Tools",
        benchmark_etf="IHI",
        color="#A78BFA",
        description="Analytical instruments, CROs, lab services, and bioprocessing tools",
    ),
    "services": SubsectorSpec(
        key="services",
        label="Managed Care & Services",
        short_label="Managed Care",
        benchmark_etf="IHF",
        color="#F59E0B",
        description="Health insurers, PBMs, distributors, and hospital operators",
    ),
}

# Pure-play biotech tickers within Biopharma (for high-beta XBI comparisons)
PURE_BIOTECH_TICKERS = frozenset(
    {"AMGN", "BIIB", "GILD", "INCY", "MRNA", "REGN", "VRTX"}
)

TICKER_SUBSECTOR: Dict[str, str] = {
    # Biotech & Biopharma (15)
    "ABBV": "biopharma",
    "AMGN": "biopharma",
    "BIIB": "biopharma",
    "BMY": "biopharma",
    "GILD": "biopharma",
    "INCY": "biopharma",
    "JNJ": "biopharma",
    "LLY": "biopharma",
    "MRK": "biopharma",
    "MRNA": "biopharma",
    "PFE": "biopharma",
    "REGN": "biopharma",
    "VRTX": "biopharma",
    "VTRS": "biopharma",
    "ZTS": "biopharma",
    # MedTech & Devices (20)
    "ABT": "medtech",
    "ALGN": "medtech",
    "BAX": "medtech",
    "BDX": "medtech",
    "BSX": "medtech",
    "COO": "medtech",
    "DXCM": "medtech",
    "EW": "medtech",
    "GEHC": "medtech",
    "HOLX": "medtech",
    "IDXX": "medtech",
    "ISRG": "medtech",
    "MDT": "medtech",
    "PODD": "medtech",
    "RMD": "medtech",
    "SOLV": "medtech",
    "STE": "medtech",
    "SYK": "medtech",
    "TFX": "medtech",
    "ZBH": "medtech",
    # Life Sciences Tools & Diagnostics (12)
    "A": "tools",
    "CRL": "tools",
    "DGX": "tools",
    "DHR": "tools",
    "IQV": "tools",
    "LH": "tools",
    "MTD": "tools",
    "RVTY": "tools",
    "TECH": "tools",
    "TMO": "tools",
    "WAT": "tools",
    "WST": "tools",
    # Managed Care & Healthcare Services (14)
    "CAH": "services",
    "CI": "services",
    "CNC": "services",
    "COR": "services",
    "CVS": "services",
    "DVA": "services",
    "ELV": "services",
    "HCA": "services",
    "HSIC": "services",
    "HUM": "services",
    "MCK": "services",
    "MOH": "services",
    "UHS": "services",
    "UNH": "services",
}

BENCHMARK_ETFS: List[str] = ["XLV", "XBI", "IBB", "IHI", "IHF", "SPY"]


def get_subsector_key(ticker: str) -> str:
    return TICKER_SUBSECTOR.get(str(ticker).upper().strip(), "biopharma")


def get_subsector_label(ticker: str) -> str:
    return SUBSECTORS[get_subsector_key(ticker)].label


def get_subsector_benchmark(ticker: str) -> str:
    return SUBSECTORS[get_subsector_key(ticker)].benchmark_etf


def is_pure_biotech(ticker: str) -> bool:
    return str(ticker).upper().strip() in PURE_BIOTECH_TICKERS


def add_taxonomy_columns(df):
    """Attach subsector key, label, benchmark ETF, and pure-biotech flag."""
    out = df.copy()
    tickers = out["ticker"].astype(str).str.upper().str.strip()
    out["subsector"] = tickers.map(get_subsector_key)
    out["subsector_label"] = tickers.map(get_subsector_label)
    out["subsector_benchmark"] = tickers.map(get_subsector_benchmark)
    out["is_biopharma"] = out["subsector"] == "biopharma"
    out["is_pure_biotech"] = tickers.isin(PURE_BIOTECH_TICKERS)
    return out
