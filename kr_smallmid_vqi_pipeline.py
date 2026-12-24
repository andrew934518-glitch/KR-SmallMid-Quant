import argparse
import html
import io
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

# =============================================================================
# 0. 기본 설정 및 전략 파라미터 (KR_SmallMid_VQI v1.0)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

MODEL_NAME = "KR_SmallMid_VQI"
MODEL_VERSION = "v1.0"
KST = timezone(timedelta(hours=9))

DART_API_KEY = os.getenv("DART_API_KEY", "").strip()

DOCS_DIR = BASE_DIR / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

CORP_CACHE_FILE = BASE_DIR / "kr_dart_corp_codes.json"
FUND_CACHE_FILE = BASE_DIR / "kr_dart_cache.json"
SIGNAL_LOG_FILE = BASE_DIR / "kr_smallmid_signals_log.csv"
TOP20_CSV_FILE = BASE_DIR / "kr_smallmid_vqi_top20.csv"
FULL_CSV_FILE = BASE_DIR / "kr_smallmid_vqi_full.csv"
HTML_REPORT_FILE = DOCS_DIR / "kr_smallmid_vqi_report.html"

# 1단계: 유니버스 & 유동성 게이트
MCAP_MIN_EOK = 500.0        # 최소 시가총액 500억 원
MCAP_MAX_EOK = 20000.0      # 최대 시가총액 2조 원
MIN_AVG_TRADING_KRW = 5e8   # 20일 일평균 거래대금 최소 5억 원

# 2단계: 한국형 역발상 배제 게이트 (Hard Filter)
MAX_ACCRUAL_RATIO = 0.08    # (순이익 - OCF) / 총자산 > +8% 배제
MAX_SHARE_DILUTION = 0.05   # 최근 1년 발행주식수 증가율 > +5% 배제
MAX_ASSET_GROWTH = 0.35     # 총자산 YoY > +35% AND 매출 YoY 대비 +15%p 초과 시 배제
ASSET_REV_GAP = 0.15
MAX_DEBT_RATIO = 2.00       # 부채비율 > 200% 배제
MIN_INT_COV = 3.0           # 이자보상배율 < 3.0 배제 (이자비용 발생 시)

# 3~4단계: 포트폴리오 & 버퍼 룰
TOP_N = 20                  # 목표 보유 종목 수 (동일 비중)
BUFFER_RANK = 35            # 기존 보유 종목 유지 한계 순위
CACHE_TTL_DAYS = 14         # OpenDART 재무 캐시 유효기간 (일)
MAX_DART_FETCH = 550        # 1회 실행 최대 신규 DART 조회 종목 수 (일일 한도 보호)

# 금융·지주·스팩·리츠 제외 키워드
EXCLUDE_NAME_KEYWORDS = (
    "스팩", "SPAC", "리츠", "REIT", "인프라", "맥쿼리", "금융", "지주", "홀딩스",
    "은행", "증권", "보험", "생명", "화재", "캐피탈", "카드", "저축은행", "신탁",
    "투자", "벤처", "창투", "인베스트", "에셋", "자산운용", "선박투자", "선박펀드",
    "ETN", "ETF", "KODEX", "TIGER", "ACE", "RISE", "SOL", "PLUS", "HANARO", "KIWOOM",
)

# 정기보고서 직후 공식 리밸런싱 윈도우 (월, 시작일, 종료일)
REBAL_WINDOWS = [
    ("Q1_AR", 4, 1, 15),    # 사업보고서 마감(3/31) 직후
    ("Q2_1Q", 5, 16, 31),   # 1분기보고서 마감(5/15) 직후
    ("Q3_H1", 8, 16, 31),   # 반기보고서 마감(8/14) 직후
    ("Q4_3Q", 11, 16, 30),  # 3분기보고서 마감(11/14) 직후
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://m.stock.naver.com/",
}


# =============================================================================
# 1. 유틸리티 함수
# =============================================================================
def parse_num(val) -> float:
    if val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", "").replace(" ", "")
    if not s or s in ("-", "N/A", "nan", "None"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def safe_div(a: float, b: float) -> float:
    if a is None or b is None or pd.isna(a) or pd.isna(b) or b == 0:
        return np.nan
    return float(a) / float(b)


def is_common_kr_stock(code: str, name: str, end_type: str = "stock") -> bool:
    if not re.fullmatch(r"\d{6}", str(code)):
        return False
    if end_type and str(end_type).lower() != "stock":
        return False
    # 외국계 상장사(9xxxxx) 및 우선주(끝자리 != 0) 제외
    if code.startswith("9") or not code.endswith("0"):
        return False
    upper_name = name.upper()
    for kw in EXCLUDE_NAME_KEYWORDS:
        if kw.upper() in upper_name:
            return False
    if name.endswith("우") or name.endswith("우B") or name.endswith("우(전환)"):
        return False
    return True


def get_current_rebal_period(now_kst: datetime) -> tuple[str, bool]:
    """현재 날짜 기준 분기 라벨과 공식 리밸런싱 윈도우 해당 여부 반환."""
    y, m, d = now_kst.year, now_kst.month, now_kst.day
    for tag, wm, wd1, wd2 in REBAL_WINDOWS:
        if m == wm and wd1 <= d <= wd2:
            return f"{y}-{tag}", True
    # 윈도우 외 기간의 분기 라벨
    if (m < 4) or (m == 3):
        return f"{y - 1}-Q4_3Q", False
    if m < 5 or (m == 5 and d < 16):
        return f"{y}-Q1_AR", False
    if m < 8 or (m == 8 and d < 16):
        return f"{y}-Q2_1Q", False
    if m < 11 or (m == 11 and d < 16):
        return f"{y}-Q3_H1", False
    return f"{y}-Q4_3Q", False


# =============================================================================
# 2. 네이버 증권 API: 전종목 시총 + 260일 수정주가 + 지수 레짐
# =============================================================================
def fetch_naver_market_universe() -> pd.DataFrame:
    """네이버 모바일 주식 API로 KOSPI + KOSDAQ 전종목 시총/현재가 수집."""
    rows = []
    session = requests.Session()
    session.headers.update(HEADERS)

    for market in ("KOSPI", "KOSDAQ"):
        page = 1
        while page <= 35:
            url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize=100"
            try:
                res = session.get(url, timeout=15)
                res.raise_for_status()
                data = res.json()
            except Exception as exc:
                print(f"[WARN] Naver {market} page {page} failed: {exc}")
                break

            stocks = data.get("stocks", [])
            if not stocks:
                break

            for s in stocks:
                code = str(s.get("itemCode", "")).strip()
                name = str(s.get("stockName", "")).strip()
                end_type = str(s.get("stockEndType", "stock")).strip()
                mcap_eok = parse_num(s.get("marketValue"))
                close_px = parse_num(s.get("closePrice"))
                trade_val_m = parse_num(s.get("accumulatedTradingValue"))  # 백만원 단위

                # 거래정지/관리종목 상태 플래그 확인
                status_str = str(s.get("marketStatus", "")) + " " + str(s.get("stockExchangeType", ""))
                is_halted = bool(s.get("halt", False)) or ("정지" in status_str)

                rows.append({
                    "code": code,
                    "name": name,
                    "market": market,
                    "end_type": end_type,
                    "close": close_px,
                    "mcap_eok": mcap_eok,
                    "today_val_krw": trade_val_m * 1e6 if pd.notna(trade_val_m) else np.nan,
                    "is_halted": is_halted,
                })

            total_count = int(data.get("totalCount", 0) or 0)
            if page * 100 >= total_count:
                break
            page += 1
            time.sleep(0.05)

    df = pd.DataFrame(rows).drop_duplicates(subset=["code"]).reset_index(drop=True)
    return df


def fetch_naver_chart(symbol: str, count: int = 270) -> pd.DataFrame:
    """네이버 fchart XML API로 수정주가(시가/고가/저가/종가/거래량) 수집."""
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    try:
        res = requests.get(url, headers=HEADERS, timeout=12)
        res.raise_for_status()
        root = ET.fromstring(res.text)
        records = []
        for item in root.iter("item"):
            raw = item.attrib.get("data", "")
            parts = raw.split("|")
            if len(parts) < 6:
                continue
            dt_str, o, h, l, c, v = parts[:6]
            c_val = parse_num(c)
            v_val = parse_num(v)
            if pd.isna(c_val) or c_val <= 0:
                continue
            records.append((dt_str, c_val, v_val if pd.notna(v_val) else 0.0))
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records, columns=["date", "close", "volume"])
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


def compute_price_features(code: str) -> dict | None:
    df = fetch_naver_chart(code, count=265)
    if len(df) < 140:
        return None

    close = df["close"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)
    last_date = df["date"].iloc[-1].strftime("%Y-%m-%d")

    # 거래정지(거래량 0) 체크
    zero_vol_20d = int((vol[-20:] <= 0).sum())
    zero_vol_1y = int((vol[-250:] <= 0).sum()) if len(vol) >= 250 else int((vol <= 0).sum())

    # 20일 일평균 거래대금 (원)
    avg_val_20d = float(np.mean(close[-20:] * vol[-20:]))

    p_now = close[-1]
    p_1m = close[-21] if len(close) >= 21 else np.nan
    p_6m = close[-126] if len(close) >= 126 else np.nan
    p_12m = close[-252] if len(close) >= 252 else close[0]

    ret_6m_1m = safe_div(p_1m, p_6m) - 1.0 if pd.notna(p_1m) and pd.notna(p_6m) else np.nan
    ret_12m = safe_div(p_now, p_12m) - 1.0 if pd.notna(p_12m) else np.nan
    ma120 = float(np.mean(close[-120:]))
    dist_ma120 = safe_div(p_now, ma120) - 1.0
    above_ma120 = p_now > ma120

    high_52w = float(np.max(close[-252:])) if len(close) >= 252 else float(np.max(close))
    dd_52w = safe_div(p_now, high_52w) - 1.0

    # 최근 60일 연환산 변동성 (참고 지표)
    rets = np.diff(close[-61:]) / close[-61:-1] if len(close) >= 61 else np.array([])
    vol_60d = float(np.std(rets) * math.sqrt(252)) if len(rets) >= 20 else np.nan

    return {
        "code": code,
        "price_date": last_date,
        "chart_close": p_now,
        "avg_val_20d": avg_val_20d,
        "zero_vol_20d": zero_vol_20d,
        "zero_vol_1y": zero_vol_1y,
        "ret_6m_1m": ret_6m_1m,
        "ret_12m": ret_12m,
        "dist_ma120": dist_ma120,
        "above_ma120": above_ma120,
        "dd_52w": dd_52w,
        "vol_60d": vol_60d,
    }


def evaluate_market_regime() -> dict:
    """코스피 · 코스닥 200일 이동평균선 기반 매크로 레짐 브레이크 판정."""
    info = {}
    above_cnt = 0
    for idx_name, symbol in (("KOSPI", "KOSPI"), ("KOSDAQ", "KOSDAQ")):
        df = fetch_naver_chart(symbol, count=260)
        if len(df) >= 200:
            last_px = float(df["close"].iloc[-1])
            ma200 = float(df["close"].iloc[-200:].mean())
            gap = (last_px / ma200 - 1.0) * 100.0
            is_above = last_px > ma200
            if is_above:
                above_cnt += 1
            info[idx_name] = {
                "close": round(last_px, 2),
                "ma200": round(ma200, 2),
                "gap_pct": round(gap, 2),
                "above": is_above,
                "date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
                "df": df,
            }
        else:
            info[idx_name] = {
                "close": np.nan, "ma200": np.nan, "gap_pct": np.nan,
                "above": True, "date": "-", "df": df,
            }
            above_cnt += 1

    if above_cnt == 2:
        regime = "RISK-ON"
        equity_alloc = 1.00
        cash_alloc = 0.00
        desc = "코스피·코스닥 모두 200일선 상회 → 중소형주 100% 정상 투입"
    elif above_cnt == 1:
        regime = "CAUTION"
        equity_alloc = 0.75
        cash_alloc = 0.25
        desc = "단일 지수 200일선 이탈 → 주식 75% / 현금·단기채 25% 방어 축소"
    else:
        regime = "DEFENSIVE"
        equity_alloc = 0.50
        cash_alloc = 0.50
        desc = "코스피·코스닥 동시 200일선 이탈 → 신규 매수 보류, 주식 50% / 현금·단기채 50%"

    return {
        "regime": regime,
        "equity_alloc": equity_alloc,
        "cash_alloc": cash_alloc,
        "desc": desc,
        "indices": info,
    }


# =============================================================================
# 3. OpenDART API: 기업고유번호 + 시점별 TTM 재무제표 + 발행주식수 희석 체크
# =============================================================================
def load_corp_code_map() -> dict[str, str]:
    """OpenDART corpCode.xml 다운로드 및 30일 로컬 캐싱 (stock_code -> corp_code)."""
    if CORP_CACHE_FILE.exists():
        mtime = datetime.fromtimestamp(CORP_CACHE_FILE.stat().st_mtime, tz=KST)
        if (datetime.now(KST) - mtime).days < 30:
            try:
                return json.loads(CORP_CACHE_FILE.read_text(encoding="utf-8"))
            except Exception:
                pass

    print("[DART] corpCode.xml 최신 목록 다운로드 중...")
    url = f"https://opendart.fss.or.kr/api/corpCode.xml?crtfc_key={DART_API_KEY}"
    res = requests.get(url, timeout=45)
    res.raise_for_status()

    mapping = {}
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        xml_name = zf.namelist()[0]
        root = ET.fromstring(zf.read(xml_name))
        for el in root.findall("list"):
            stock_cd = (el.findtext("stock_code") or "").strip()
            corp_cd = (el.findtext("corp_code") or "").strip()
            if stock_cd and corp_cd and len(stock_cd) == 6:
                mapping[stock_cd] = corp_cd

    CORP_CACHE_FILE.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
    print(f"[DART] 상장사 고유번호 {len(mapping):,}건 캐시 완료")
    return mapping


def get_candidate_report_slots(now_kst: datetime) -> list[tuple[int, str]]:
    """현재 KST 날짜 기준 가장 최근 공시되었을 정기보고서 후보 순서 반환."""
    y, m, d = now_kst.year, now_kst.month, now_kst.day
    slots = []
    # 당해 연도 분기보고서 후보 (역순)
    if (m, d) >= (11, 15):
        slots.append((y, "11014"))  # 3Q
    if (m, d) >= (8, 15):
        slots.append((y, "11012"))  # 반기
    if (m, d) >= (5, 16):
        slots.append((y, "11013"))  # 1Q
    # 직전 연도 사업보고서 및 3Q
    if (m, d) >= (4, 1):
        slots.append((y - 1, "11011"))  # 직전년 사업보고서
    else:
        slots.append((y - 1, "11011"))  # 조기 공시 기업 대응
        slots.append((y - 1, "11014"))
    slots.append((y - 2, "11011"))
    return slots


def dart_get_json(endpoint: str, params: dict) -> dict | None:
    url = f"https://opendart.fss.or.kr/api/{endpoint}"
    q = {"crtfc_key": DART_API_KEY, **params}
    for attempt in range(3):
        try:
            res = requests.get(url, params=q, timeout=15)
            res.raise_for_status()
            data = res.json()
            status = data.get("status")
            if status == "000":
                return data
            if status == "013":  # 데이터 없음 (정상)
                return None
            if status in ("020", "800"):  # 요청 한도 초과 / 시스템 점검
                time.sleep(1.0 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def fetch_dart_fs(corp_code: str, bsns_year: int, reprt_code: str) -> tuple[list[dict] | None, str]:
    """연결(CFS) 우선 조회 후 없으면 별도(OFS) 조회."""
    for fs_div in ("CFS", "OFS"):
        data = dart_get_json(
            "fnlttSinglAcntAll.json",
            {
                "corp_code": corp_code,
                "bsns_year": str(bsns_year),
                "reprt_code": reprt_code,
                "fs_div": fs_div,
            },
        )
        if data and data.get("list"):
            return data["list"], fs_div
    return None, ""


def extract_fs_metrics(rows: list[dict], is_interim: bool) -> dict:
    """OpenDART 재무제표 리스트에서 표준 XBRL ID + 계정명 하이브리드로 핵심 계정 추출."""
    if not rows:
        return {}

    def norm(s: str) -> str:
        return re.sub(r"[\s\(\)\[\]ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ\d\.\-_,]", "", str(s or ""))

    def get_val(r: dict, col: str) -> float:
        return parse_num(r.get(col))

    def get_flow_cur(r: dict) -> float:
        if is_interim:
            v = get_val(r, "thstrm_add_amount")
            if pd.notna(v):
                return v
        return get_val(r, "thstrm_amount")

    def get_flow_prev(r: dict) -> float:
        if is_interim:
            v = get_val(r, "frmtrm_add_amount")
            if pd.notna(v):
                return v
        return get_val(r, "frmtrm_amount")

    def find_item(sj_divs: tuple[str, ...], ids: tuple[str, ...], exact_nms: tuple[str, ...],
                  contains_nms: tuple[str, ...] = (), flow: bool = False) -> tuple[float, float]:
        sub = [r for r in rows if r.get("sj_div") in sj_divs]
        # 1순위: 표준 account_id 정확 매칭
        for aid in ids:
            for r in sub:
                if str(r.get("account_id", "")).strip() == aid:
                    cur = get_flow_cur(r) if flow else get_val(r, "thstrm_amount")
                    prv = get_flow_prev(r) if flow else get_val(r, "frmtrm_amount")
                    if pd.notna(cur):
                        return cur, prv
        # 2순위: 정규화 계정명 정확 매칭
        for nm in exact_nms:
            nnm = norm(nm)
            for r in sub:
                if norm(r.get("account_nm", "")) == nnm:
                    cur = get_flow_cur(r) if flow else get_val(r, "thstrm_amount")
                    prv = get_flow_prev(r) if flow else get_val(r, "frmtrm_amount")
                    if pd.notna(cur):
                        return cur, prv
        # 3순위: 부분 포함 매칭
        for kw in contains_nms:
            nkw = norm(kw)
            for r in sub:
                anm = norm(r.get("account_nm", ""))
                if nkw in anm and "합계" not in anm or (nkw == anm):
                    cur = get_flow_cur(r) if flow else get_val(r, "thstrm_amount")
                    prv = get_flow_prev(r) if flow else get_val(r, "frmtrm_amount")
                    if pd.notna(cur):
                        return cur, prv
        return np.nan, np.nan

    def sum_bs_accounts(keywords: tuple[str, ...], exclude: tuple[str, ...] = ()) -> float:
        total = 0.0
        found = False
        seen_names = set()
        for r in rows:
            if r.get("sj_div") != "BS":
                continue
            anm = norm(r.get("account_nm", ""))
            if anm in seen_names:
                continue
            if any(norm(ex) in anm for ex in exclude):
                continue
            if any(norm(kw) in anm for kw in keywords):
                v = get_val(r, "thstrm_amount")
                if pd.notna(v) and v > 0:
                    total += v
                    found = True
                    seen_names.add(anm)
        return total if found else 0.0

    # 손익계산서 (IS / CIS)
    rev, rev_p = find_item(
        ("IS", "CIS"),
        ("ifrs-full_Revenue", "ifrs_Revenue"),
        ("매출액", "수익매출액", "영업수익", "매출"),
        ("매출액", "영업수익"),
        flow=True,
    )
    gp, gp_p = find_item(
        ("IS", "CIS"),
        ("ifrs-full_GrossProfit", "ifrs_GrossProfit"),
        ("매출총이익", "매출총이익손실"),
        ("매출총이익",),
        flow=True,
    )
    cogs, cogs_p = find_item(
        ("IS", "CIS"),
        ("ifrs-full_CostOfSales", "ifrs_CostOfSales"),
        ("매출원가",),
        ("매출원가",),
        flow=True,
    )
    if pd.isna(gp) and pd.notna(rev) and pd.notna(cogs):
        gp = rev - abs(cogs)
    if pd.isna(gp_p) and pd.notna(rev_p) and pd.notna(cogs_p):
        gp_p = rev_p - abs(cogs_p)

    ebit, ebit_p = find_item(
        ("IS", "CIS"),
        ("dart_OperatingIncomeLoss",),
        ("영업이익", "영업이익손실"),
        ("영업이익",),
        flow=True,
    )
    ni, ni_p = find_item(
        ("IS", "CIS"),
        ("ifrs-full_ProfitLoss", "ifrs_ProfitLoss", "ifrs-full_ProfitLossAttributableToOwnersOfParent"),
        ("당기순이익", "당기순이익손실", "분기순이익", "반기순이익", "지배기업소유주지분순이익"),
        ("당기순이익", "분기순이익", "반기순이익"),
        flow=True,
    )
    int_exp, _ = find_item(
        ("IS", "CIS"),
        ("ifrs-full_FinanceCosts", "ifrs_FinanceCosts"),
        ("금융비용", "금융원가", "이자비용"),
        ("이자비용", "금융비용"),
        flow=True,
    )

    # 현금흐름표 (CF)
    ocf, ocf_p = find_item(
        ("CF",),
        ("ifrs-full_CashFlowsFromUsedInOperatingActivities", "ifrs_CashFlowsFromUsedInOperatingActivities"),
        ("영업활동현금흐름", "영업활동으로인한현금흐름", "영업활동으로인한순현금흐름"),
        ("영업활동현금흐름", "영업활동으로인한"),
        flow=True,
    )
    capex_t, capex_tp = find_item(
        ("CF",),
        ("ifrs-full_PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
         "dart_PurchaseOfPropertyPlantAndEquipment"),
        ("유형자산의취득", "유형자산취득", "유형자산의증가"),
        ("유형자산의취득", "유형자산취득"),
        flow=True,
    )
    capex_i, capex_ip = find_item(
        ("CF",),
        ("ifrs-full_PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities",),
        ("무형자산의취득", "무형자산취득"),
        ("무형자산의취득",),
        flow=True,
    )
    capex = abs(capex_t) if pd.notna(capex_t) else 0.0
    if pd.notna(capex_i):
        capex += abs(capex_i)
    capex_p = abs(capex_tp) if pd.notna(capex_tp) else 0.0
    if pd.notna(capex_ip):
        capex_p += abs(capex_ip)

    # 재무상태표 (BS)
    assets, assets_p = find_item(
        ("BS",), ("ifrs-full_Assets", "ifrs_Assets"), ("자산총계",), ("자산총계",), flow=False
    )
    liab, liab_p = find_item(
        ("BS",), ("ifrs-full_Liabilities", "ifrs_Liabilities"), ("부채총계",), ("부채총계",), flow=False
    )
    equity, equity_p = find_item(
        ("BS",),
        ("ifrs-full_EquityAttributableToOwnersOfParent", "ifrs-full_Equity", "ifrs_Equity"),
        ("지배기업소유주지분", "자본총계"),
        ("자본총계",),
        flow=False,
    )
    cash, _ = find_item(
        ("BS",),
        ("ifrs-full_CashAndCashEquivalents", "ifrs_CashAndCashEquivalents"),
        ("현금및현금성자산",),
        ("현금및현금성자산",),
        flow=False,
    )
    st_fin = sum_bs_accounts(("단기금융상품", "단기금융자산", "단기예금"), exclude=("부채", "차입"))
    total_cash = (cash if pd.notna(cash) else 0.0) + st_fin

    # 이자발생부채 (차입금 + 사채 + 리스부채)
    total_debt = sum_bs_accounts(
        ("단기차입금", "유동성장기부채", "유동성장기차입금", "장기차입금", "사채", "전환사채", "리스부채"),
        exclude=("자산", "대여", "할인발행차금", "상환할증금"),
    )

    return {
        "rev": rev, "rev_p": rev_p,
        "gp": gp, "gp_p": gp_p,
        "ebit": ebit, "ebit_p": ebit_p,
        "ni": ni, "ni_p": ni_p,
        "int_exp": abs(int_exp) if pd.notna(int_exp) else np.nan,
        "ocf": ocf, "ocf_p": ocf_p,
        "capex": capex, "capex_p": capex_p,
        "assets": assets, "assets_p": assets_p,
        "liab": liab, "liab_p": liab_p,
        "equity": equity, "equity_p": equity_p,
        "total_cash": total_cash,
        "total_debt": total_debt,
    }


def fetch_share_count(corp_code: str, bsns_year: int, reprt_code: str) -> float:
    """OpenDART 주식의 총수 현황(stockTotqySttus)에서 보통주 발행주식수 조회."""
    data = dart_get_json(
        "stockTotqySttus.json",
        {"corp_code": corp_code, "bsns_year": str(bsns_year), "reprt_code": reprt_code},
    )
    if not data or not data.get("list"):
        return np.nan
    for row in data["list"]:
        se = str(row.get("se", ""))
        if "보통주" in se:
            # istc_totqy: 발행주식의 총수 / distb_stock_co: 유통주식수
            val = parse_num(row.get("istc_totqy"))
            if pd.notna(val) and val > 0:
                return val
    return np.nan


def fetch_company_ttm_fundamentals(code: str, corp_code: str, slots: list[tuple[int, str]]) -> dict | None:
    """최신 정기보고서 탐색 후 정확한 TTM + 전년동기비 + 1년 희석률 산출."""
    latest_rows = None
    latest_y, latest_r, latest_fs = None, None, ""
    for y, r in slots:
        rows, fs_div = fetch_dart_fs(corp_code, y, r)
        if rows:
            latest_rows, latest_y, latest_r, latest_fs = rows, y, r, fs_div
            break

    if not latest_rows:
        return None

    is_interim = latest_r != "11011"
    cur_m = extract_fs_metrics(latest_rows, is_interim=is_interim)
    if pd.isna(cur_m.get("assets")) or pd.isna(cur_m.get("ebit")):
        return None

    # 연간 보고서인 경우
    if not is_interim:
        ttm_rev, prev_rev = cur_m["rev"], cur_m["rev_p"]
        ttm_gp = cur_m["gp"]
        ttm_ebit, prev_ebit = cur_m["ebit"], cur_m["ebit_p"]
        ttm_ni = cur_m["ni"]
        ttm_ocf = cur_m["ocf"]
        ttm_capex = cur_m["capex"]
        ttm_int = cur_m["int_exp"]
        prev_assets = cur_m["assets_p"]
        prev_liab = cur_m["liab_p"]
        prev_equity = cur_m["equity_p"]
        prev_share_y, prev_share_r = latest_y - 1, "11011"
    else:
        # 중간 보고서(1Q/반기/3Q) -> 직전 연도 사업보고서(11011)로 정확히 TTM 조합
        ann_rows, _ = fetch_dart_fs(corp_code, latest_y - 1, "11011")
        if not ann_rows:
            return None
        ann_m = extract_fs_metrics(ann_rows, is_interim=False)

        def calc_ttm(key: str) -> float:
            ytd_c = cur_m.get(key, np.nan)
            ytd_p = cur_m.get(f"{key}_p", np.nan)
            ann_v = ann_m.get(key, np.nan)
            if pd.notna(ytd_c) and pd.notna(ytd_p) and pd.notna(ann_v):
                return ytd_c + (ann_v - ytd_p)
            return ann_v

        ttm_rev = calc_ttm("rev")
        prev_rev = ann_m.get("rev", np.nan)
        ttm_gp = calc_ttm("gp")
        ttm_ebit = calc_ttm("ebit")
        prev_ebit = ann_m.get("ebit", np.nan)
        ttm_ni = calc_ttm("ni")
        ttm_ocf = calc_ttm("ocf")
        ttm_capex = calc_ttm("capex")
        ttm_int = ann_m.get("int_exp", np.nan)
        prev_assets = ann_m.get("assets", np.nan)
        prev_liab = ann_m.get("liab", np.nan)
        prev_equity = ann_m.get("equity", np.nan)
        prev_share_y, prev_share_r = latest_y - 1, latest_r

    # 발행주식수 1년 증가율 (유상증자 / CB·BW 희석 체크)
    sh_cur = fetch_share_count(corp_code, latest_y, latest_r)
    sh_prev = fetch_share_count(corp_code, prev_share_y, prev_share_r)
    if pd.isna(sh_prev):
        sh_prev = fetch_share_count(corp_code, latest_y - 1, "11011")
    share_growth_1y = safe_div(sh_cur - sh_prev, sh_prev) if pd.notna(sh_cur) and pd.notna(sh_prev) else np.nan

    assets = cur_m["assets"]
    liab = cur_m["liab"]
    equity = cur_m["equity"]

    # 핵심 파생 재무비율
    ttm_fcf = (ttm_ocf - abs(ttm_capex)) if pd.notna(ttm_ocf) else np.nan
    accrual_ratio = safe_div(ttm_ni - ttm_ocf, assets) if pd.notna(ttm_ni) and pd.notna(ttm_ocf) else np.nan
    asset_growth = safe_div(assets - prev_assets, prev_assets)
    rev_growth = safe_div(ttm_rev - prev_rev, prev_rev)
    debt_ratio = safe_div(liab, equity)
    prev_debt_ratio = safe_div(prev_liab, prev_equity)
    int_cov = safe_div(ttm_ebit, ttm_int) if pd.notna(ttm_int) and ttm_int > 0 else 999.0

    gpa = safe_div(ttm_gp, assets) if pd.notna(ttm_gp) else safe_div(ttm_ebit, assets)
    opm_cur = safe_div(ttm_ebit, ttm_rev)
    opm_prev = safe_div(prev_ebit, prev_rev)
    opm_yoy = (opm_cur - opm_prev) if pd.notna(opm_cur) and pd.notna(opm_prev) else np.nan

    # 간이 F-Score + 주주환원 점수 (0 ~ 5점)
    f_pts = 0
    if pd.notna(ttm_ni) and ttm_ni > 0:
        f_pts += 1
    if pd.notna(ttm_ocf) and pd.notna(ttm_ni) and ttm_ocf > ttm_ni:
        f_pts += 1
    if pd.notna(debt_ratio) and pd.notna(prev_debt_ratio) and debt_ratio < prev_debt_ratio:
        f_pts += 1
    if pd.notna(opm_yoy) and opm_yoy > 0:
        f_pts += 1
    if pd.notna(share_growth_1y) and share_growth_1y <= 0.001:  # 무증자 또는 자사주 소각
        f_pts += 1

    reprt_label_map = {"11011": "사업", "11013": "1Q", "11012": "반기", "11014": "3Q"}
    report_tag = f"{latest_y}.{reprt_label_map.get(latest_r, latest_r)}({latest_fs})"

    return {
        "code": code,
        "fetched_at": datetime.now(KST).strftime("%Y-%m-%d"),
        "report_tag": report_tag,
        "ttm_rev": ttm_rev,
        "ttm_gp": ttm_gp,
        "ttm_ebit": ttm_ebit,
        "ttm_ni": ttm_ni,
        "ttm_ocf": ttm_ocf,
        "ttm_fcf": ttm_fcf,
        "assets": assets,
        "liab": liab,
        "equity": equity,
        "total_cash": cur_m["total_cash"],
        "total_debt": cur_m["total_debt"],
        "accrual_ratio": accrual_ratio,
        "share_growth_1y": share_growth_1y,
        "asset_growth": asset_growth,
        "rev_growth": rev_growth,
        "debt_ratio": debt_ratio,
        "int_cov": int_cov,
        "gpa": gpa,
        "opm_cur": opm_cur,
        "opm_yoy": opm_yoy,
        "f_pts": f_pts,
    }


def load_fund_cache() -> dict:
    if FUND_CACHE_FILE.exists():
        try:
            return json.loads(FUND_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_fund_cache(cache: dict) -> None:
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj

    FUND_CACHE_FILE.write_text(
        json.dumps(clean(cache), ensure_ascii=False, indent=None),
        encoding="utf-8",
    )


# =============================================================================
# 4. 2~4단계: 배제 게이트 · 3축 복합 스코어링 · 버퍼 룰 · 봉인 로그 채점
# =============================================================================
def apply_inversion_gates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """2단계: 한국형 역발상 5대 배제 게이트 적용 및 탈락 사유 집계."""
    stats = {"input": len(df)}

    c_profit = (
        (df["ttm_ebit"] > 0)
        & (df["ttm_ocf"] > 0)
        & (df["accrual_ratio"].fillna(0.0) <= MAX_ACCRUAL_RATIO)
    )
    stats["cut_profit_accrual"] = int((~c_profit).sum())

    c_dilution = df["share_growth_1y"].fillna(0.0) <= MAX_SHARE_DILUTION
    stats["cut_dilution"] = int((~c_dilution).sum())

    c_bloat = ~(
        (df["asset_growth"].fillna(0.0) > MAX_ASSET_GROWTH)
        & ((df["asset_growth"].fillna(0.0) - df["rev_growth"].fillna(0.0)) > ASSET_REV_GAP)
    )
    stats["cut_asset_bloat"] = int((~c_bloat).sum())

    c_solvency = (
        (df["equity"] > 0)
        & (df["debt_ratio"].fillna(99.0) <= MAX_DEBT_RATIO)
        & (df["int_cov"].fillna(999.0) >= MIN_INT_COV)
    )
    stats["cut_solvency"] = int((~c_solvency).sum())

    c_market = (df["zero_vol_20d"] <= 1) & (df["zero_vol_1y"] <= 5) & (~df["is_halted"])
    stats["cut_suspension"] = int((~c_market).sum())

    passed = df[c_profit & c_dilution & c_bloat & c_solvency & c_market].copy()
    stats["passed"] = len(passed)
    return passed, stats


def score_vqi_universe(df: pd.DataFrame) -> pd.DataFrame:
    """3단계: 백분위 랭크 기반 3축 복합 스코어링 (밸류 45% + 퀄리티 35% + 추세 20%)."""
    out = df.copy()
    mcap_krw = out["mcap_eok"] * 1e8

    # EV = 시총 + 이자발생부채 - 현금성자산 (순현금 기업 음수 EV 왜곡 방지를 위해 최소 0.2*시총 하한)
    ev_krw = np.maximum(mcap_krw + out["total_debt"].fillna(0.0) - out["total_cash"].fillna(0.0), mcap_krw * 0.20)
    out["ev_ebit"] = ev_krw / out["ttm_ebit"]
    out["fcf_yield"] = out["ttm_fcf"] / mcap_krw
    out["pbr"] = mcap_krw / out["equity"]

    # 이상치 제거 (유효 EV/EBIT & PBR)
    out = out[(out["ev_ebit"] > 0) & (out["ev_ebit"] < 150) & (out["pbr"] > 0.05) & (out["pbr"] < 30)].copy()

    def pct_rank(s: pd.Series, ascending: bool = True) -> pd.Series:
        # ascending=True -> 값이 클수록 높은 백분위 (0~100)
        return s.rank(pct=True, ascending=ascending, na_option="bottom") * 100.0

    # 밸류 (45%): EV/EBIT 50% + FCF Yield 30% + PBR 20%
    r_ev_ebit = pct_rank(out["ev_ebit"], ascending=False)
    r_fcf = pct_rank(out["fcf_yield"], ascending=True)
    r_pbr = pct_rank(out["pbr"], ascending=False)
    out["score_value"] = 0.50 * r_ev_ebit + 0.30 * r_fcf + 0.20 * r_pbr

    # 퀄리티 (35%): GP/A 50% + OPM YoY 개선 30% + F-Score(환원포함) 20%
    r_gpa = pct_rank(out["gpa"], ascending=True)
    r_opm_imp = pct_rank(out["opm_yoy"], ascending=True)
    r_fpts = pct_rank(out["f_pts"], ascending=True)
    out["score_quality"] = 0.50 * r_gpa + 0.30 * r_opm_imp + 0.20 * r_fpts

    # 추세 확인 (20%): 6M-1M 수익률 50% + 120일선 괴리율 50%
    r_mom = pct_rank(out["ret_6m_1m"], ascending=True)
    r_ma120 = pct_rank(out["dist_ma120"], ascending=True)
    out["score_trend"] = 0.50 * r_mom + 0.50 * r_ma120

    out["total_score"] = (
        0.45 * out["score_value"]
        + 0.35 * out["score_quality"]
        + 0.20 * out["score_trend"]
    )
    out = out.sort_values("total_score", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def select_portfolio_with_buffer(scored: pd.DataFrame, prev_codes: list[str], equity_alloc: float) -> pd.DataFrame:
    """4단계: 버퍼 룰(기존 보유 종목은 35위 이내 유지) 적용 최종 Top 20 산출."""
    prev_set = set(prev_codes)
    selected_idx = []

    # 1) 기존 보유 중 35위 이내 생존 종목 우선 유지
    kept = scored[(scored["code"].isin(prev_set)) & (scored["rank"] <= BUFFER_RANK)]
    for idx in kept.index:
        selected_idx.append(idx)

    # 2) 잔여 슬롯은 상위 순위 신규 후보로 충원
    for idx in scored.index:
        if len(selected_idx) >= TOP_N:
            break
        if idx not in selected_idx:
            selected_idx.append(idx)

    port = scored.loc[selected_idx].sort_values("rank").copy().reset_index(drop=True)
    n_hold = len(port)
    w_each = (equity_alloc / n_hold * 100.0) if n_hold > 0 else 0.0
    port["target_weight_pct"] = round(w_each, 2)

    def label_action(row) -> str:
        if not prev_set:
            return "초기 편입"
        if row["code"] in prev_set:
            return "유지 (버퍼)" if row["rank"] > TOP_N else "기존 유지"
        return "신규 편입"

    port["action"] = port.apply(label_action, axis=1)
    return port


def get_prev_sealed_codes() -> list[str]:
    if not SIGNAL_LOG_FILE.exists():
        return []
    try:
        log_df = pd.read_csv(SIGNAL_LOG_FILE, dtype=str)
        if log_df.empty or "codes" not in log_df.columns:
            return []
        last_codes = str(log_df.iloc[-1]["codes"])
        return [c.strip() for c in last_codes.split("|") if c.strip()]
    except Exception:
        return []


def update_sealed_signal_log(
    port: pd.DataFrame,
    regime_info: dict,
    now_kst: datetime,
    force_seal: bool = False,
) -> pd.DataFrame:
    """분기 시그널 봉인 로그 생성 및 과거 봉인 코호트 실시간 채점 (vs KOSPI/KOSDAQ)."""
    cols = [
        "cohort_id", "seal_date", "regime", "equity_alloc", "n_stocks",
        "codes", "names", "entry_prices",
        "kospi_entry", "kosdaq_entry",
        "port_ret_pct", "kospi_ret_pct", "kosdaq_ret_pct", "alpha_vs_bm_pct",
        "eval_date", "status",
    ]
    if SIGNAL_LOG_FILE.exists():
        try:
            log_df = pd.read_csv(SIGNAL_LOG_FILE, dtype=str)
        except Exception:
            log_df = pd.DataFrame(columns=cols)
    else:
        log_df = pd.DataFrame(columns=cols)

    for c in cols:
        if c not in log_df.columns:
            log_df[c] = ""

    period_id, in_window = get_current_rebal_period(now_kst)
    today_str = now_kst.strftime("%Y-%m-%d")

    kospi_now = regime_info["indices"]["KOSPI"]["close"]
    kosdaq_now = regime_info["indices"]["KOSDAQ"]["close"]

    # 신규 봉인 조건: 최초 1회 실행 OR 공식 리밸런싱 윈도우 진입 시 미봉인 분기 OR --force-seal
    should_seal = (
        len(log_df) == 0
        or force_seal
        or (in_window and (period_id not in set(log_df["cohort_id"].astype(str))))
    )

    if should_seal and len(port) > 0:
        cohort_key = period_id if period_id not in set(log_df["cohort_id"].astype(str)) else f"{period_id}_{today_str}"
        new_row = {
            "cohort_id": cohort_key,
            "seal_date": today_str,
            "regime": regime_info["regime"],
            "equity_alloc": f"{regime_info['equity_alloc']:.2f}",
            "n_stocks": str(len(port)),
            "codes": "|".join(port["code"].astype(str).tolist()),
            "names": "|".join(port["name"].astype(str).tolist()),
            "entry_prices": "|".join(f"{p:.0f}" for p in port["chart_close"].tolist()),
            "kospi_entry": f"{kospi_now:.2f}" if pd.notna(kospi_now) else "",
            "kosdaq_entry": f"{kosdaq_now:.2f}" if pd.notna(kosdaq_now) else "",
            "port_ret_pct": "0.00",
            "kospi_ret_pct": "0.00",
            "kosdaq_ret_pct": "0.00",
            "alpha_vs_bm_pct": "0.00",
            "eval_date": today_str,
            "status": "추적 중 (초기 봉인)",
        }
        log_df = pd.concat([log_df, pd.DataFrame([new_row])], ignore_index=True)
        print(f"[SEAL] 신규 분기 코호트 봉인 완료: {cohort_key} ({len(port)}종목)")

    # 기존 봉인 코호트 실시간 마크투마켓 채점
    # 현재 유니버스 최신 가격 맵 + 필요 시 네이버 차트 조회
    price_lookup = dict(zip(port["code"].astype(str), port["chart_close"].astype(float)))
    for idx, row in log_df.iterrows():
        codes = [c.strip() for c in str(row["codes"]).split("|") if c.strip()]
        entries = [parse_num(x) for x in str(row["entry_prices"]).split("|")]
        if not codes or len(codes) != len(entries):
            continue

        rets = []
        for c, ep in zip(codes, entries):
            if pd.isna(ep) or ep <= 0:
                continue
            cur_p = price_lookup.get(c)
            if cur_p is None:
                cdf = fetch_naver_chart(c, count=5)
                if not cdf.empty:
                    cur_p = float(cdf["close"].iloc[-1])
                    price_lookup[c] = cur_p
            if cur_p is not None and pd.notna(cur_p):
                rets.append((cur_p / ep - 1.0) * 100.0)

        if rets:
            eq_alloc = parse_num(row.get("equity_alloc", 1.0))
            if pd.isna(eq_alloc):
                eq_alloc = 1.0
            # 포트폴리오 수익률 = 주식비중 * 평균수익률 (현금부분 0% 보수적 가정)
            p_ret = float(np.mean(rets)) * eq_alloc
            k_ent = parse_num(row.get("kospi_entry"))
            q_ent = parse_num(row.get("kosdaq_entry"))
            k_ret = ((kospi_now / k_ent - 1.0) * 100.0) if pd.notna(k_ent) and pd.notna(kospi_now) and k_ent > 0 else 0.0
            q_ret = ((kosdaq_now / q_ent - 1.0) * 100.0) if pd.notna(q_ent) and pd.notna(kosdaq_now) and q_ent > 0 else 0.0
            bm_ret = 0.5 * k_ret + 0.5 * q_ret
            alpha = p_ret - bm_ret

            days_elapsed = (now_kst.date() - datetime.strptime(str(row["seal_date"]), "%Y-%m-%d").date()).days
            st = f"추적 중 (D+{days_elapsed})" if days_elapsed < 90 else f"분기 검증 (D+{days_elapsed})"

            log_df.at[idx, "port_ret_pct"] = f"{p_ret:+.2f}"
            log_df.at[idx, "kospi_ret_pct"] = f"{k_ret:+.2f}"
            log_df.at[idx, "kosdaq_ret_pct"] = f"{q_ret:+.2f}"
            log_df.at[idx, "alpha_vs_bm_pct"] = f"{alpha:+.2f}"
            log_df.at[idx, "eval_date"] = today_str
            log_df.at[idx, "status"] = st

    log_df.to_csv(SIGNAL_LOG_FILE, index=False, encoding="utf-8-sig")
    return log_df


# =============================================================================
# 5. 다크 테마 3탭 HTML 대시보드 생성 (노션 임베드 950px 최적화)
# =============================================================================
def build_html_report(
    port: pd.DataFrame,
    bench_next: pd.DataFrame,
    log_df: pd.DataFrame,
    funnel: dict,
    gate_stats: dict,
    regime_info: dict,
    now_kst: datetime,
) -> str:
    reg = regime_info["regime"]
    reg_color = {"RISK-ON": "#22c55e", "CAUTION": "#f59e0b", "DEFENSIVE": "#ef4444"}.get(reg, "#94a3b8")
    k_info = regime_info["indices"]["KOSPI"]
    q_info = regime_info["indices"]["KOSDAQ"]
    period_id, in_window = get_current_rebal_period(now_kst)

    def fmt_pct(v, sign=False):
        if pd.isna(v):
            return "-"
        return f"{v * 100:+.1f}%" if sign else f"{v * 100:.1f}%"

    def fmt_x(v):
        return "-" if pd.isna(v) else f"{v:.1f}x"

    def make_rows_html(df_in: pd.DataFrame, show_weight: bool = True) -> str:
        trs = []
        for _, r in df_in.iterrows():
            mkt_cls = "badge-kospi" if r["market"] == "KOSPI" else "badge-kosdaq"
            act = str(r.get("action", "대기"))
            if "신규" in act or "초기" in act:
                act_cls = "act-new"
            elif "버퍼" in act:
                act_cls = "act-buf"
            elif "유지" in act:
                act_cls = "act-keep"
            else:
                act_cls = "act-wait"

            w_col = f"<td class='num strong'>{r['target_weight_pct']:.1f}%</td>" if show_weight else ""
            opm_cls = "pos" if pd.notna(r["opm_yoy"]) and r["opm_yoy"] >= 0 else "neg"
            mom_cls = "pos" if pd.notna(r["ret_6m_1m"]) and r["ret_6m_1m"] >= 0 else "neg"
            ma_icon = "▲" if r["above_ma120"] else "▼"
            ma_cls = "pos" if r["above_ma120"] else "neg"

            trs.append(f"""
            <tr>
              <td class="num">{int(r['rank'])}</td>
              <td>
                <div class="stk-name">{html.escape(str(r['name']))}</div>
                <div class="stk-sub"><span class="{mkt_cls}">{r['market']}</span> {r['code']} · {html.escape(str(r['report_tag']))}</div>
              </td>
              <td class="num">{r['mcap_eok']:,.0f}억</td>
              <td class="num">{r['chart_close']:,.0f}</td>
              {w_col}
              <td class="num score-cell">{r['total_score']:.1f}</td>
              <td class="num">{fmt_x(r['ev_ebit'])}</td>
              <td class="num">{fmt_pct(r['fcf_yield'])}</td>
              <td class="num">{fmt_x(r['pbr'])}</td>
              <td class="num">{fmt_pct(r['gpa'])}</td>
              <td class="num {opm_cls}">{fmt_pct(r['opm_yoy'], sign=True)}</td>
              <td class="num {mom_cls}">{fmt_pct(r['ret_6m_1m'], sign=True)}</td>
              <td class="num {ma_cls}">{ma_icon}{fmt_pct(r['dist_ma120'], sign=True)}</td>
              <td><span class="badge {act_cls}">{html.escape(act)}</span></td>
            </tr>
            """)
        return "\n".join(trs)

    top20_rows = make_rows_html(port, show_weight=True)
    next20_rows = make_rows_html(bench_next, show_weight=False)

    log_rows = []
    for _, r in log_df.iloc[::-1].iterrows():
        alpha_v = parse_num(r.get("alpha_vs_bm_pct"))
        a_cls = "pos" if pd.notna(alpha_v) and alpha_v >= 0 else "neg"
        p_v = parse_num(r.get("port_ret_pct"))
        p_cls = "pos" if pd.notna(p_v) and p_v >= 0 else "neg"
        names_preview = ", ".join(str(r.get("names", "")).split("|")[:5]) + " 외"
        log_rows.append(f"""
        <tr>
          <td class="strong">{html.escape(str(r['cohort_id']))}</td>
          <td>{html.escape(str(r['seal_date']))}</td>
          <td><span class="badge act-keep">{html.escape(str(r['regime']))}</span></td>
          <td class="num">{float(parse_num(r['equity_alloc']) or 1.0)*100:.0f}%</td>
          <td class="num {p_cls} strong">{html.escape(str(r['port_ret_pct']))}%</td>
          <td class="num">{html.escape(str(r['kospi_ret_pct']))}%</td>
          <td class="num">{html.escape(str(r['kosdaq_ret_pct']))}%</td>
          <td class="num {a_cls} strong">{html.escape(str(r['alpha_vs_bm_pct']))}%p</td>
          <td class="muted">{html.escape(names_preview)}</td>
          <td class="muted">{html.escape(str(r['status']))}</td>
        </tr>
        """)
    log_rows_html = "\n".join(log_rows) if log_rows else "<tr><td colspan='10' class='muted'>봉인 로그 없음</td></tr>"

    rebal_badge = (
        f"<span class='pill pill-warn'>리밸런싱 윈도우 ({period_id})</span>"
        if in_window
        else f"<span class='pill pill-muted'>현재 분기: {period_id} (관찰)</span>"
    )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{MODEL_NAME} {MODEL_VERSION} Dashboard</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --line: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
    --pos: #4ade80; --neg: #f87171; --warn: #fbbf24;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Pretendard", "Segoe UI", sans-serif;
    font-size: 12px; line-height: 1.45; padding: 14px 16px;
  }}
  .header {{
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 10px; margin-bottom: 12px;
    padding-bottom: 10px; border-bottom: 1px solid var(--line);
  }}
  .title-wrap h1 {{ font-size: 16px; font-weight: 700; letter-spacing: -0.3px; }}
  .title-wrap .sub {{ color: var(--muted); font-size: 11px; margin-top: 2px; }}
  .pills {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .pill {{
    padding: 4px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
    border: 1px solid var(--line); background: var(--card);
  }}
  .pill-warn {{ border-color: #f59e0b; color: #fcd34d; background: rgba(245,158,11,.12); }}
  .pill-muted {{ color: var(--muted); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--line);
    border-radius: 8px; padding: 9px 11px;
  }}
  .kpi .k-lbl {{ color: var(--muted); font-size: 10.5px; margin-bottom: 3px; }}
  .kpi .k-val {{ font-size: 14px; font-weight: 700; }}
  .kpi .k-sub {{ color: var(--muted); font-size: 10px; margin-top: 2px; }}
  .tabs {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 10px; gap: 8px; flex-wrap: wrap;
  }}
  .tab-btns {{ display: flex; gap: 6px; }}
  .tab-btn {{
    background: var(--card); color: var(--muted); border: 1px solid var(--line);
    padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 11.5px; font-weight: 600;
  }}
  .tab-btn.active {{ background: #0284c7; color: #fff; border-color: #38bdf8; }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .table-wrap {{
    background: var(--card); border: 1px solid var(--line);
    border-radius: 8px; overflow-x: auto;
  }}
  table {{ width: 100%; border-collapse: collapse; white-space: nowrap; }}
  th {{
    background: #0b1220; color: var(--muted); font-weight: 600;
    text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--line); font-size: 10.5px;
  }}
  th.num, td.num {{ text-align: right; }}
  td {{ padding: 6px 8px; border-bottom: 1px solid rgba(51,65,85,.55); }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: rgba(56,189,248,.06); }}
  .stk-name {{ font-weight: 600; color: #f8fafc; }}
  .stk-sub {{ font-size: 10px; color: var(--muted); }}
  .badge-kospi {{ color: #60a5fa; font-weight: 700; }}
  .badge-kosdaq {{ color: #c084fc; font-weight: 700; }}
  .score-cell {{ color: var(--accent); font-weight: 700; }}
  .strong {{ font-weight: 700; }}
  .pos {{ color: var(--pos); }}
  .neg {{ color: var(--neg); }}
  .muted {{ color: var(--muted); }}
  .badge {{
    display: inline-block; padding: 2px 6px; border-radius: 4px;
    font-size: 10px; font-weight: 600;
  }}
  .act-new {{ background: rgba(34,197,94,.18); color: #4ade80; }}
  .act-keep {{ background: rgba(56,189,248,.16); color: #38bdf8; }}
  .act-buf {{ background: rgba(251,191,36,.18); color: #fcd34d; }}
  .act-wait {{ background: rgba(148,163,184,.15); color: #cbd5e1; }}
  .gate-grid {{
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 10px;
  }}
  .gate-box {{
    background: var(--card); border: 1px solid var(--line);
    border-radius: 8px; padding: 8px 10px;
  }}
  .gate-box .g-t {{ font-size: 10px; color: var(--muted); }}
  .gate-box .g-n {{ font-size: 13px; font-weight: 700; color: #f87171; margin-top: 2px; }}
  .foot {{
    margin-top: 10px; color: var(--muted); font-size: 10.5px;
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px;
  }}
</style>
</head>
<body>
  <div class="header">
    <div class="title-wrap">
      <h1>🇰🇷 {MODEL_NAME} {MODEL_VERSION} — 한국 중소형주 VQI 멀티팩터</h1>
      <div class="sub">갱신: {now_kst.strftime('%Y-%m-%d %H:%M KST')} · OpenDART TTM + Naver 수정주가 · 밸류(45) + 퀄리티(35) + 추세(20)</div>
    </div>
    <div class="pills">
      <span class="pill" style="border-color:{reg_color};color:{reg_color}">레짐: {reg} (주식 {regime_info['equity_alloc']*100:.0f}% / 현금 {regime_info['cash_alloc']*100:.0f}%)</span>
      {rebal_badge}
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k-lbl">1단계 유니버스 (시총 500억~2조 · 유동성≥5억)</div>
      <div class="k-val">{funnel['liquid_cnt']:,} <span class="muted" style="font-size:11px">/ {funnel['raw_cnt']:,}종목</span></div>
      <div class="k-sub">금융·지주·스팩·우선주·12M 하위 20% 제외 → DART 조회 {funnel['dart_loaded']:,}종목</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">2단계 한국형 배제 게이트 통과</div>
      <div class="k-val" style="color:#4ade80">{gate_stats['passed']:,}종목</div>
      <div class="k-sub">적자·발생액({gate_stats['cut_profit_accrual']}) · 희석({gate_stats['cut_dilution']}) · 부채({gate_stats['cut_solvency']}) 차단</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">KOSPI / KOSDAQ 200일선 레짐</div>
      <div class="k-val">{k_info['close']:,.1f} ({k_info['gap_pct']:+.1f}%) · {q_info['close']:,.1f} ({q_info['gap_pct']:+.1f}%)</div>
      <div class="k-sub">{html.escape(regime_info['desc'])}</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">포트폴리오 규칙 (연 4회 · 버퍼 35위)</div>
      <div class="k-val">{len(port)}종목 × {port['target_weight_pct'].iloc[0] if len(port) else 0:.1f}%</div>
      <div class="k-sub">정기공시 직후(4/5/8/11월) 교체 · 매도세 0.20% 회전율 통제</div>
    </div>
  </div>

  <div class="tabs">
    <div class="tab-btns">
      <button class="tab-btn active" onclick="switchTab('tab1', this)">1. 최종 포트폴리오 Top 20</button>
      <button class="tab-btn" onclick="switchTab('tab2', this)">2. 버퍼·차선 후보 (21~40위)</button>
      <button class="tab-btn" onclick="switchTab('tab3', this)">3. 분기 봉인 로그 & 게이트 진단</button>
    </div>
    <div class="muted" style="font-size:10.5px">단위: EV/EBIT·PBR(배), FCF·GP/A·OPM개선·6M-1M·120MA(%)</div>
  </div>

  <div id="tab1" class="tab-panel active">
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="num">#</th><th>종목 (시장 · 코드 · 공시)</th><th class="num">시총</th>
            <th class="num">현재가</th><th class="num">목표비중</th><th class="num">VQI점수</th>
            <th class="num">EV/EBIT</th><th class="num">FCF수익</th><th class="num">PBR</th>
            <th class="num">GP/A</th><th class="num">OPM YoY</th><th class="num">6M-1M</th>
            <th class="num">120MA</th><th>액션</th>
          </tr>
        </thead>
        <tbody>{top20_rows}</tbody>
      </table>
    </div>
  </div>

  <div id="tab2" class="tab-panel">
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="num">#</th><th>종목 (시장 · 코드 · 공시)</th><th class="num">시총</th>
            <th class="num">현재가</th><th class="num">VQI점수</th>
            <th class="num">EV/EBIT</th><th class="num">FCF수익</th><th class="num">PBR</th>
            <th class="num">GP/A</th><th class="num">OPM YoY</th><th class="num">6M-1M</th>
            <th class="num">120MA</th><th>상태</th>
          </tr>
        </thead>
        <tbody>{next20_rows}</tbody>
      </table>
    </div>
  </div>

  <div id="tab3" class="tab-panel">
    <div class="gate-grid">
      <div class="gate-box"><div class="g-t">1. 적자·OCF·발생액(&gt;8%) 컷</div><div class="g-n">-{gate_stats['cut_profit_accrual']}종목</div></div>
      <div class="gate-box"><div class="g-t">2. 주식수 희석(&gt;+5%) 컷</div><div class="g-n">-{gate_stats['cut_dilution']}종목</div></div>
      <div class="gate-box"><div class="g-t">3. 비효율 자산 팽창 컷</div><div class="g-n">-{gate_stats['cut_asset_bloat']}종목</div></div>
      <div class="gate-box"><div class="g-t">4. 부채(&gt;200%)·이자보상 컷</div><div class="g-n">-{gate_stats['cut_solvency']}종목</div></div>
      <div class="gate-box"><div class="g-t">5. 거래정지·환기 이력 컷</div><div class="g-n">-{gate_stats['cut_suspension']}종목</div></div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>분기 코호트</th><th>봉인일</th><th>레짐</th><th class="num">주식비중</th>
            <th class="num">포트 수익률</th><th class="num">KOSPI</th><th class="num">KOSDAQ</th>
            <th class="num">BM대비 알파</th><th>주요 편입 종목</th><th>검증 상태</th>
          </tr>
        </thead>
        <tbody>{log_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="foot">
    <span>※ 매매 판단 전 공시(DART) 유상증자·CB·관리종목 지정 공시 유무를 최종 확인하세요.</span>
    <span>BM = KOSPI 50% + KOSDAQ 50% 동일가중 기준</span>
  </div>

<script>
function switchTab(id, btn) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""


# =============================================================================
# 6. 메인 파이프라인 실행
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="KR Small-Mid Cap VQI Quant Screener v1.0")
    parser.add_argument("--force-seal", action="store_true", help="현재 결과를 강제로 신규 코호트 봉인")
    parser.add_argument("--refresh-cache", action="store_true", help="OpenDART 캐시 무시하고 강제 재조회")
    args = parser.parse_args()

    if not DART_API_KEY:
        raise SystemExit("[ERROR] DART_API_KEY 환경변수(또는 .env / GitHub Secret)가 설정되지 않았습니다.")

    now_kst = datetime.now(KST)
    print(f"[{MODEL_NAME} {MODEL_VERSION}] 실행 시작: {now_kst.strftime('%Y-%m-%d %H:%M:%S KST')}")

    # 0. 지수 200일선 레짐 평가
    regime_info = evaluate_market_regime()
    print(f"[REGIME] {regime_info['regime']} | 주식 {regime_info['equity_alloc']*100:.0f}% | {regime_info['desc']}")

    # 1. 네이버 전종목 시총 수집 & 1차 시총/보통주 필터
    raw_df = fetch_naver_market_universe()
    if raw_df.empty:
        raise SystemExit("[ERROR] 네이버 시총 데이터 수집 실패")

    mcap_df = raw_df[
        raw_df.apply(lambda r: is_common_kr_stock(r["code"], r["name"], r["end_type"]), axis=1)
        & (raw_df["mcap_eok"] >= MCAP_MIN_EOK)
        & (raw_df["mcap_eok"] <= MCAP_MAX_EOK)
        & (~raw_df["is_halted"])
    ].copy().reset_index(drop=True)
    print(f"[STAGE 1] 전체 {len(raw_df):,} -> 시총(500억~2조) 보통주 {len(mcap_df):,}종목")

    # 2. 병렬 수정주가 수집 -> 유동성(5억) + 12M 하위 20% 제외
    price_rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(compute_price_features, c): c for c in mcap_df["code"].tolist()}
        for f in as_completed(futs):
            res = f.result()
            if res:
                price_rows.append(res)

    price_df = pd.DataFrame(price_rows)
    uni_df = mcap_df.merge(price_df, on="code", how="inner")
    uni_df = uni_df[uni_df["avg_val_20d"] >= MIN_AVG_TRADING_KRW].copy()
    liquid_cnt = len(uni_df)

    # 12M 수익률 하위 20% 사전 컷 (떨어지는 칼날 회피 & DART 호출 효율화)
    if len(uni_df) >= 50:
        q20 = uni_df["ret_12m"].quantile(0.20)
        uni_df = uni_df[uni_df["ret_12m"] >= q20].copy()
    uni_df = uni_df.sort_values("mcap_eok", ascending=False).reset_index(drop=True)
    print(f"[STAGE 1-2] 유동성(≥5억) 통과 {liquid_cnt:,} -> 12M 하위20% 제외 후 {len(uni_df):,}종목")

    # 3. OpenDART TTM 재무 수집 (14일 캐시 활용)
    corp_map = load_corp_code_map()
    cache = {} if args.refresh_cache else load_fund_cache()
    slots = get_candidate_report_slots(now_kst)

    to_fetch = []
    for code in uni_df["code"].tolist():
        corp_cd = corp_map.get(code)
        if not corp_cd:
            continue
        cached = cache.get(code)
        if cached and not args.refresh_cache:
            try:
                f_dt = datetime.strptime(cached["fetched_at"], "%Y-%m-%d").replace(tzinfo=KST)
                if (now_kst - f_dt).days < CACHE_TTL_DAYS:
                    continue
            except Exception:
                pass
        to_fetch.append((code, corp_cd))

    if len(to_fetch) > MAX_DART_FETCH:
        print(f"[DART] 신규 조회 대상 {len(to_fetch)}건 중 {MAX_DART_FETCH}건 우선 조회 (잔여분은 다음 실행 시 캐시 누적)")
        to_fetch = to_fetch[:MAX_DART_FETCH]
    else:
        print(f"[DART] 캐시 미스 신규 조회 대상: {len(to_fetch)}종목")

    if to_fetch:
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = {
                ex.submit(fetch_company_ttm_fundamentals, code, corp_cd, slots): code
                for code, corp_cd in to_fetch
            }
            for f in as_completed(futs):
                code = futs[f]
                done_cnt += 1
                res = f.result()
                if res:
                    cache[code] = res
                if done_cnt % 50 == 0 or done_cnt == len(to_fetch):
                    print(f"  -> DART 진행: {done_cnt}/{len(to_fetch)}")
                    save_fund_cache(cache)
        save_fund_cache(cache)

    fund_rows = [cache[c] for c in uni_df["code"].tolist() if c in cache]
    if not fund_rows:
        raise SystemExit("[ERROR] 유효한 OpenDART 재무 데이터를 불러오지 못했습니다. DART_API_KEY를 확인하세요.")

    fund_df = pd.DataFrame(fund_rows)
    merged = uni_df.merge(fund_df, on="code", how="inner")
    print(f"[DART] 재무 병합 완료: {len(merged):,}종목")

    # 4. 2단계 배제 게이트 -> 3단계 스코어링 -> 4단계 버퍼 룰
    passed_df, gate_stats = apply_inversion_gates(merged)
    print(
        f"[STAGE 2] 배제 게이트 통과: {gate_stats['passed']}/{gate_stats['input']} "
        f"(적자/발생액 -{gate_stats['cut_profit_accrual']}, 희석 -{gate_stats['cut_dilution']}, "
        f"자산팽창 -{gate_stats['cut_asset_bloat']}, 부채/이자 -{gate_stats['cut_solvency']})"
    )

    scored_df = score_vqi_universe(passed_df)
    prev_codes = get_prev_sealed_codes()
    port_df = select_portfolio_with_buffer(scored_df, prev_codes, regime_info["equity_alloc"])

    # 차선 후보 (포트폴리오 외 상위 20종목)
    port_codes = set(port_df["code"].tolist())
    bench_next = scored_df[~scored_df["code"].isin(port_codes)].head(20).copy()
    bench_next["action"] = bench_next["rank"].apply(lambda r: "버퍼 존" if r <= BUFFER_RANK else "차선 대기")

    # 5. 분기 봉인 로그 업데이트 & CSV/HTML 저장
    log_df = update_sealed_signal_log(port_df, regime_info, now_kst, force_seal=args.force_seal)

    export_cols = [
        "rank", "code", "name", "market", "mcap_eok", "chart_close", "target_weight_pct",
        "action", "total_score", "score_value", "score_quality", "score_trend",
        "ev_ebit", "fcf_yield", "pbr", "gpa", "opm_cur", "opm_yoy", "f_pts",
        "ret_6m_1m", "dist_ma120", "share_growth_1y", "debt_ratio", "report_tag",
    ]
    port_df[export_cols].to_csv(TOP20_CSV_FILE, index=False, encoding="utf-8-sig")
    scored_df[[c for c in export_cols if c in scored_df.columns]].to_csv(
        FULL_CSV_FILE, index=False, encoding="utf-8-sig"
    )

    funnel = {
        "raw_cnt": len(raw_df),
        "mcap_cnt": len(mcap_df),
        "liquid_cnt": liquid_cnt,
        "dart_loaded": len(merged),
    }
    html_str = build_html_report(port_df, bench_next, log_df, funnel, gate_stats, regime_info, now_kst)
    HTML_REPORT_FILE.write_text(html_str, encoding="utf-8")

    print(f"[DONE] Top {len(port_df)} 저장 완료 -> {TOP20_CSV_FILE.name}, {HTML_REPORT_FILE}")
    print(port_df[["rank", "code", "name", "mcap_eok", "total_score", "ev_ebit", "gpa", "action"]].to_string(index=False))


if __name__ == "__main__":
    main()
