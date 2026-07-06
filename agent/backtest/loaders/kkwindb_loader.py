"""KKWinDB loader: local/private A-share OHLCV via the kkwindb HTTP API."""

from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

import pandas as pd

from backtest.loaders.base import cached_loader_fetch, validate_date_range
from backtest.loaders.registry import register

logger = logging.getLogger(__name__)

_BASE_URL_ENV = "KKWINDB_BASE_URL"
_API_KEY_ENV = "KKWINDB_API_KEY"
_DEFAULT_BASE_URL = "https://kkwindb.kkwang.wang:8443"
_TIMEOUT_SECONDS = 15
_PAGE_SIZE = 100


def _is_supported_symbol(code: str) -> bool:
    return code.upper().endswith((".SZ", ".SH", ".BJ"))


@register
class DataLoader:
    """KKWinDB A-share OHLCV loader."""

    name = "kkwindb"
    markets = {"a_share"}
    requires_auth = True

    def __init__(self) -> None:
        self.base_url = os.getenv(_BASE_URL_ENV, _DEFAULT_BASE_URL).strip().rstrip("/")
        self.api_key = os.getenv(_API_KEY_ENV, "").strip()
        self.last_errors: dict[str, str] = {}

    def is_available(self) -> bool:
        return bool(self.base_url and self.api_key)

    def fetch(
        self,
        codes: List[str],
        start_date: str,
        end_date: str,
        *,
        interval: str = "1D",
        fields: Optional[List[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        validate_date_range(start_date, end_date)
        self.last_errors = {}
        if interval != "1D":
            logger.warning("kkwindb only supports daily bars; got interval=%s", interval)
            self.last_errors["interval"] = f"kkwindb only supports daily bars; got interval={interval}"
            return {}

        result: Dict[str, pd.DataFrame] = {}
        for code in codes:
            try:
                df = cached_loader_fetch(
                    source=self.name,
                    symbol=code,
                    timeframe=interval,
                    start_date=start_date,
                    end_date=end_date,
                    fields=None,
                    fetch=lambda code=code: self._fetch_one(code, start_date, end_date),
                )
                if df is not None and not df.empty:
                    result[code] = df
            except Exception as exc:
                logger.warning("kkwindb failed for %s: %s", code, exc)
                self.last_errors[code] = f"{type(exc).__name__}: {exc}"
        return result

    def _fetch_one(
        self,
        code: str,
        start_date: str,
        end_date: str,
    ) -> Optional[pd.DataFrame]:
        if not _is_supported_symbol(code):
            return None

        stock_id = _stock_id(code)
        if stock_id is None:
            return None
        rows: list[dict[str, object]] = []
        page = 1
        while True:
            payload = self._request_rows(stock_id, start_date, end_date, page)
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, dict):
                break
            page_rows = data.get("items")
            if not isinstance(page_rows, list) or not page_rows:
                break
            rows.extend(row for row in page_rows if isinstance(row, dict))
            total = int(data.get("total") or len(rows))
            if len(rows) >= total or len(page_rows) < _PAGE_SIZE:
                break
            page += 1
        return self._normalize_rows(rows)

    def _request_rows(
        self,
        stock_id: int,
        start_date: str,
        end_date: str,
        page: int,
    ) -> dict[str, object]:
        filters = f"Stkcd:eq:{stock_id};Trddt:gte:{start_date};Trddt:lte:{end_date}"
        query = urllib.parse.urlencode(
            {
                "columns": "Stkcd,Trddt,Opnprc,Hiprc,Loprc,Clsprc,Dnshrtrd",
                "filters": filters,
                "sort_by": "Trddt",
                "sort_order": "asc",
                "page": page,
                "page_size": _PAGE_SIZE,
            }
        )
        url = f"{self.base_url}/api/v1/tables/TRD_Dalyr/rows?{query}"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "X-Api-Key": self.api_key,
            },
        )
        with urllib.request.urlopen(req, timeout=_TIMEOUT_SECONDS) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if not isinstance(payload, dict):
            return {}
        return payload

    @staticmethod
    def _normalize_rows(rows: list[dict[str, object]]) -> Optional[pd.DataFrame]:
        if not rows:
            return None

        df = pd.DataFrame(rows)
        rename = {
            "Trddt": "trade_date",
            "Opnprc": "open",
            "Hiprc": "high",
            "Loprc": "low",
            "Clsprc": "close",
            "Dnshrtrd": "volume",
        }
        df = df.rename(columns=rename)
        required = ["trade_date", "open", "high", "low", "close"]
        if not set(required).issubset(df.columns):
            return None

        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.set_index("trade_date").sort_index()
        if "volume" not in df.columns:
            df["volume"] = 0.0
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df[["open", "high", "low", "close", "volume"]].dropna(
            subset=["open", "high", "low", "close"]
        )


def _stock_id(code: str) -> int | None:
    digits = code.upper().split(".", 1)[0]
    if digits.isdigit():
        return int(digits)
    return None
