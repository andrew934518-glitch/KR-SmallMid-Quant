import argparse
import html
import io
import json
import math
import os
import re
import sys
import threading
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
from requests.adapters import HTTPAdapter

# 실시간 로그 출력 (GitHub Actions 버퍼링 방지)
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

# =============================================================================
# 0. 기본 설정 및 전략 파라미터 (KR_SmallMid_VQI v1.1)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

MODEL_NAME = "KR_SmallMid_VQI"
MODEL_VERSION = "v1.1"
CACHE_SCHEMA_VER = "v1.1"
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
MAX_NET_DEBT_EBIT = 4.0     # 순차입금 / EBIT > 4.0배 배제 (순현금 기업 자동 통과)
MIN_PURE_INT_COV = 3.0      # 순차입 기업 중 순수 이자비용 존재 시 이자보상배율 >= 3.0

# 3~4단계: 밸류 보정 · 포트폴리오 · 버퍼 룰 · 업종 캡
EV_FLOOR_RATIO = 0.50       # EV 최소 하한 = 시가총액 * 50% (예수금·자회사 현금 착시 방지)
TOP_N = 20                  # 목표 보유 종목 수 (동일 비중)
BUFFER_RANK = 35            # 기존 보유 종목 유지 한계 순위
MAX_PER_SECTOR = 3          # 단일 업종 최대 편입 종목 수 (주식 슬롯의 최대 15%)
CACHE_TTL_DAYS = 14         # OpenDART 재무 캐시 유효기간 (일)
MAX_DART_FETCH = 800        # 1회 실행 최대 신규 DART 조회 종목 수 (전체 유니버스 1회 커버)
DART_WORKERS = 4            # OpenDART 병렬 스레드 수 (일일 10,000건 / 분당 한도 안전권)

# 금융·지주·스팩·리츠 제외 키워드
EXCLUDE_NAME_KEYWORDS = (
    "스팩", "SPAC", "리츠", "REIT", "인프라", "맥쿼리", "금융", "지주", "홀딩스",
    "은행", "증권", "보험", "생명", "화재", "캐피탈", "카드", "저축은행", "신탁",
    "투자", "벤처", "창투", "인베스트", "에셋", "자산운용", "선박투자", "선박펀드",
    "ETN", "ETF", "KODEX", "TIGER", "ACE", "RISE", "SOL", "PLUS", "HANARO", "KIWOOM",
)

# KSIC 2자리(중분류) -> 업종 그룹 매핑 (금융·보험업 64~66은 추가 안전 차단 가능)
KSIC_SECTOR_MAP = {
    "01": "농림수산", "02": "농림수산", "03": "농림수산",
    "05": "광업·에너지", "06": "광업·에너지", "07": "광업·에너지", "08": "광업·에너지",
    "10": "식음료", "11": "식음료", "12": "식음료",
    "13": "섬유·의류", "14": "섬유·의류", "15": "섬유·의류",
    "16": "목재·제지", "17": "목재·제지", "18": "인쇄·출판",
    "19": "석유·정제", "20": "화학·소재", "21": "제약·바이오",
    "22": "고무·플라스틱", "23": "비금속·건자재", "24": "철강·금속", "25": "금속가공",
    "26": "전자·반도체", "27": "의료·정밀기기", "28": "전기장비", "29": "기계·장비",
    "30": "자동차·부품", "31": "조선·운송장비", "32": "가구·기타제조", "33": "기타제조",
    "34": "산업기계수리", "35": "전력·가스", "36": "환경·수도", "37": "환경·수도",
    "38": "환경·재활용", "39": "환경·재활용",
    "41": "건설", "42": "건설",
    "45": "자동차유통", "46": "도매·상사", "47": "소매·유통",
    "49": "운송·물류", "50": "해운·물류", "51": "항공·운송", "52": "물류·창고",
    "55": "호텔·레저", "56": "외식·음식",
    "58": "SW·게임·출판", "59": "미디어·엔터", "60": "방송·미디어",
    "61": "통신", "62": "IT서비스·SI", "63": "플랫폼·정보",
    "64": "금융(제외)", "65": "보험(제외)", "66": "금융서비스(제외)", "68": "부동산",
    "70": "연구개발", "71": "광고·전문서비스", "72": "엔지니어링", "73": "기타전문서비스",
    "74": "사업시설관리", "75": "사업지원·여행",
    "85": "교육서비스", "86": "보건·의료", "90": "콘텐츠·레저", "91": "스포츠·오락",
}
EXCLUDE_KSIC_PREFIX = {"64", "65", "66"}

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

_thread_local = threading.local()


def get_http_session(use_naver_headers: bool = False) -> requests.Session:
    attr = "naver_session" if use_naver_headers else "dart_session"
    sess = getattr(_thread_local, attr, None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        if use_naver_headers:
            sess.headers.update(HEADERS)
        else:
            sess.headers.update({"User-Agent": HEADERS["User-Agent"]})
        setattr(_thread_local, attr, sess)
    return sess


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


def map_ksic_to_sector(induty_code: str) -> tuple[str, str]:
    code = re.sub(r"\D", "", str(induty_code or ""))
    prefix = code[:2] if len(code) >= 2 else ""
    if not prefix:
        return "", "기타업종"
    return prefix, KSIC_SECTOR_MAP.get(prefix, f"업종({prefix})")


def is_common_kr_stock(code: str, name: str, end_type: str = "stock") -> bool:
    if not re.fullmatch(r"\d{6}", str(code)):
        return False
    if end_type and str(end_type).lower() != "stock":
        return False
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
    y, m, d = now_kst.year, now_kst.month, now_kst.day
    for tag, wm, wd1, wd2 in REBAL_WINDOWS:
        if m == wm and wd1 <= d <= wd2:
            return f"{y}-{tag}", True
    if m <= 3:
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
    rows = []
    session = get_http_session(use_naver_headers=True)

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
                trade_val_m = parse_num(s.get("accumulatedTradingValue"))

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
            time.sleep(0.03)

    return pd.DataFrame(rows).drop_duplicates(subset=["code"]).reset_index(drop=True)


def fetch_naver_chart(symbol: str, count: int = 270) -> pd.DataFrame:
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    try:
        session = get_http_session(use_naver_headers=True)
        res = session.get(url, timeout=12)
        res.raise_for_status()
        root = ET.fromstring(res.text)
        records = []
        for item in root.iter("item"):
            parts = item.attrib.get("data", "").split("|")
            if len(parts) < 6:
                continue
            dt_str, _, _, _, c, v = parts[:6]
            c_val = parse_num(c)
            v_val = parse_num(v)
            if pd.isna(c_val) or c_val <= 0:
                continue
            records.append((dt_str, c_val, v_val if pd.notna(v_val) else 0.0))
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records, columns=["date", "close", "volume"])
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
        return df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def compute_price_features(code: str) -> dict | None:
    df = fetch_naver_chart(code, count=265)
    if len(df) < 140:
        return None

    close = df["close"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)
    last_date = df["date"].iloc[-1].strftime("%Y-%m-%d")

    zero_vol_20d = int((vol[-20:] <= 0).sum())
    zero_vol_1y = int((vol[-250:] <= 0).sum()) if len(vol) >= 250 else int((vol <= 0).sum())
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
            }
        else:
            info[idx_name] = {
                "close": np.nan, "ma200": np.nan, "gap_pct": np.nan,
                "above": True, "date": "-",
            }
            above_cnt += 1

    if above_cnt == 2:
        regime, eq, cash = "RISK-ON", 1.00, 0.00
        desc = "코스피·코스닥 모두 200일선 상회 → 중소형주 100% 정상 투입"
    elif above_cnt == 1:
        regime, eq, cash = "CAUTION", 0.75, 0.25
        desc = "단일 지수 200일선 이탈 → 주식 75% / 현금·단기채 25% 방어 축소"
    else:
        regime, eq, cash = "DEFENSIVE", 0.50, 0.50
        desc = "코스피·코스닥 동시 200일선 이탈 → 신규 매수 보류, 주식 50% / 현금·단기채 50%"

    return {"regime": regime, "equity_alloc": eq, "cash_alloc": cash, "desc": desc, "indices": info}


# =============================================================================
# 3. OpenDART API: 기업고유번호 + 업종(KSIC) + 시점별 TTM 재무 + 주식수 희석
# =============================================================================
def load_corp_code_map() -> dict[str, str]:
    if CORP_CACHE_FILE.exists():
        mtime = datetime.fromtimestamp(CORP_CACHE_FILE.stat().st_mtime, tz=KST)
        if (datetime.now(KST) - mtime).days < 30:
            try:
                return json.loads(CORP_CACHE_FILE.read_text(encoding="utf-8"))
            except Exception:
                pass

    print("[DART] corpCode.xml 최신 목록 다운로드 중...")
    url = f"https://opendart.fss.or.kr/api/corpCode.xml?crtfc_key={DART_API_KEY}"
    res = get_http_session().get(url, timeout=45)
    res.raise_for_status()

    mapping = {}
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        root = ET.fromstring(zf.read(zf.namelist()[0]))
        for el in root.findall("list"):
            stock_cd = (el.findtext("stock_code") or "").strip()
            corp_cd = (el.findtext("corp_code") or "").strip()
            if stock_cd and corp_cd and len(stock_cd) == 6:
                mapping[stock_cd] = corp_cd

    CORP_CACHE_FILE.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
    print(f"[DART] 상장사 고유번호 {len(mapping):,}건 캐시 완료")
    return mapping


def get_candidate_report_slots(now_kst: datetime) -> list[tuple[int, str]]:
    y, m, d = now_kst.year, now_kst.month, now_kst.day
    slots = []
    if (m, d) >= (11, 15):
        slots.append((y, "11014"))  # 3Q
    if (m, d) >= (8, 15):
        slots.append((y, "11012"))  # 반기
    if (m, d) >= (5, 16):
        slots.append((y, "11013"))  # 1Q
    if (m, d) >= (4, 1):
        slots.append((y - 1, "11011"))
    else:
        slots.append((y - 1, "11011"))
        slots.append((y - 1, "11014"))
    slots.append((y - 2, "11011"))
    return slots


def dart_get_json(endpoint: str, params: dict) -> dict | None:
    url = f"https://opendart.fss.or.kr/api/{endpoint}"
    q = {"crtfc_key": DART_API_KEY, **params}
    session = get_http_session()
    for attempt in range(3):
        try:
            res = session.get(url, params=q, timeout=15)
            res.raise_for_status()
            data = res.json()
            status = data.get("status")
            if status == "000":
                return data
            if status == "013":
                return None
            if status in ("020", "800"):
                time.sleep(0.8 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return None


def fetch_company_ksic(corp_code: str) -> tuple[str, str]:
    data = dart_get_json("company.json", {"corp_code": corp_code})
    if not data:
        return "", "기타업종"
    return map_ksic_to_sector(data.get("induty_code", ""))


def fetch_dart_fs(corp_code: str, bsns_year: int, reprt_code: str) -> tuple[list[dict] | None, str]:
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
    """OpenDART 재무제표에서 핵심 계정 + 비지배지분 + 순수 이자비용 추출."""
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
        for aid in ids:
            for r in sub:
                if str(r.get("account_id", "")).strip() == aid:
                    cur = get_flow_cur(r) if flow else get_val(r, "thstrm_amount")
                    prv = get_flow_prev(r) if flow else get_val(r, "frmtrm_amount")
                    if pd.notna(cur):
                        return cur, prv
        for nm in exact_nms:
            nnm = norm(nm)
            for r in sub:
                if norm(r.get("account_nm", "")) == nnm:
                    cur = get_flow_cur(r) if flow else get_val(r, "thstrm_amount")
                    prv = get_flow_prev(r) if flow else get_val(r, "frmtrm_amount")
                    if pd.notna(cur):
                        return cur, prv
        for kw in contains_nms:
            nkw = norm(kw)
            for r in sub:
                anm = norm(r.get("account_nm", ""))
                if (nkw in anm and "합계" not in anm) or (nkw == anm):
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
    # v1.1: 외환차손이 섞이는 '금융비용' 제외 -> 순수 '이자비용' 단독 항목만 추출
    pure_int_exp, _ = find_item(
        ("IS", "CIS"),
        ("ifrs-full_InterestExpense", "ifrs_InterestExpense"),
        ("이자비용", "이자비용금융비용", "차입금이자", "사채이자"),
        ("이자비용",),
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
    total_equity, total_equity_p = find_item(
        ("BS",), ("ifrs-full_Equity", "ifrs_Equity"), ("자본총계",), ("자본총계",), flow=False
    )
    parent_equity, parent_equity_p = find_item(
        ("BS",),
        ("ifrs-full_EquityAttributableToOwnersOfParent", "ifrs_EquityAttributableToOwnersOfParent"),
        ("지배기업소유주지분", "지배기업의소유주에게귀속되는자본", "지배주주지분"),
        ("지배기업소유주", "지배주주지분"),
        flow=False,
    )
    nci, _ = find_item(
        ("BS",),
        ("ifrs-full_NoncontrollingInterests", "ifrs_NoncontrollingInterests"),
        ("비지배지분", "비지배주주지분"),
        ("비지배지분",),
        flow=False,
    )
    if pd.isna(nci) and pd.notna(total_equity) and pd.notna(parent_equity):
        nci = max(0.0, total_equity - parent_equity)
    if pd.isna(nci) or nci < 0:
        nci = 0.0

    # 부채비율용 자본총계, PBR용 지배주주지분(없으면 자본총계 폴백)
    equity_total = total_equity if pd.notna(total_equity) else parent_equity
    equity_total_p = total_equity_p if pd.notna(total_equity_p) else parent_equity_p
    equity_parent = parent_equity if pd.notna(parent_equity) and parent_equity > 0 else equity_total

    cash, _ = find_item(
        ("BS",),
        ("ifrs-full_CashAndCashEquivalents", "ifrs_CashAndCashEquivalents"),
        ("현금및현금성자산",),
        ("현금및현금성자산",),
        flow=False,
    )
    st_fin = sum_bs_accounts(("단기금융상품", "단기금융자산", "단기예금"), exclude=("부채", "차입"))
    total_cash = (cash if pd.notna(cash) else 0.0) + st_fin

    total_debt = sum_bs_accounts(
        ("단기차입금", "유동성장기부채", "유동성장기차입금", "장기차입금", "사채", "전환사채", "리스부채"),
        exclude=("자산", "대여", "할인발행차금", "상환할증금"),
    )

    return {
        "rev": rev, "rev_p": rev_p,
        "gp": gp, "gp_p": gp_p,
        "ebit": ebit, "ebit_p": ebit_p,
        "ni": ni, "ni_p": ni_p,
        "pure_int_exp": abs(pure_int_exp) if pd.notna(pure_int_exp) else np.nan,
        "ocf": ocf, "ocf_p": ocf_p,
        "capex": capex, "capex_p": capex_p,
        "assets": assets, "assets_p": assets_p,
        "liab": liab, "liab_p": liab_p,
        "equity": equity_total, "equity_p": equity_total_p,
        "equity_parent": equity_parent,
        "nci": nci,
        "total_cash": total_cash,
        "total_debt": total_debt,
    }


def fetch_share_count(corp_code: str, bsns_year: int, reprt_code: str) -> float:
    data = dart_get_json(
        "stockTotqySttus.json",
        {"corp_code": corp_code, "bsns_year": str(bsns_year), "reprt_code": reprt_code},
    )
    if not data or not data.get("list"):
        return np.nan
    for row in data["list"]:
        if "보통주" in str(row.get("se", "")):
            val = parse_num(row.get("istc_totqy"))
            if pd.notna(val) and val > 0:
                return val
    return np.nan


def fetch_company_ttm_fundamentals(code: str, corp_code: str, slots: list[tuple[int, str]]) -> dict | None:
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

    ksic_prefix, sector_name = fetch_company_ksic(corp_code)

    if not is_interim:
        ttm_rev, prev_rev = cur_m["rev"], cur_m["rev_p"]
        ttm_gp = cur_m["gp"]
        ttm_ebit, prev_ebit = cur_m["ebit"], cur_m["ebit_p"]
        ttm_ni = cur_m["ni"]
        ttm_ocf = cur_m["ocf"]
        ttm_capex = cur_m["capex"]
        ttm_pure_int = cur_m["pure_int_exp"]
        prev_assets = cur_m["assets_p"]
        prev_liab = cur_m["liab_p"]
        prev_equity = cur_m["equity_p"]
        prev_share_y, prev_share_r = latest_y - 1, "11011"
    else:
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
        ttm_pure_int = ann_m.get("pure_int_exp", np.nan)
        prev_assets = ann_m.get("assets", np.nan)
        prev_liab = ann_m.get("liab", np.nan)
        prev_equity = ann_m.get("equity", np.nan)
        prev_share_y, prev_share_r = latest_y - 1, latest_r

    sh_cur = fetch_share_count(corp_code, latest_y, latest_r)
    sh_prev = fetch_share_count(corp_code, prev_share_y, prev_share_r)
    if pd.isna(sh_prev):
        sh_prev = fetch_share_count(corp_code, latest_y - 1, "11011")
    share_growth_1y = safe_div(sh_cur - sh_prev, sh_prev) if pd.notna(sh_cur) and pd.notna(sh_prev) else np.nan

    assets = cur_m["assets"]
    liab = cur_m["liab"]
    equity = cur_m["equity"]
    equity_parent = cur_m["equity_parent"]
    nci = cur_m["nci"]
    total_cash = cur_m["total_cash"]
    total_debt = cur_m["total_debt"]
    net_debt = total_debt - total_cash

    ttm_fcf = (ttm_ocf - abs(ttm_capex)) if pd.notna(ttm_ocf) else np.nan
    accrual_ratio = safe_div(ttm_ni - ttm_ocf, assets) if pd.notna(ttm_ni) and pd.notna(ttm_ocf) else np.nan
    asset_growth = safe_div(assets - prev_assets, prev_assets)
    rev_growth = safe_div(ttm_rev - prev_rev, prev_rev)
    debt_ratio = safe_div(liab, equity)
    prev_debt_ratio = safe_div(prev_liab, prev_equity)

    # v1.1: 순차입금/EBIT 및 순수 이자보상배율
    net_debt_ebit = safe_div(net_debt, ttm_ebit) if pd.notna(ttm_ebit) and ttm_ebit > 0 else np.nan
    int_cov_pure = (
        safe_div(ttm_ebit, ttm_pure_int)
        if pd.notna(ttm_pure_int) and ttm_pure_int > 0
        else 999.0
    )

    gpa = safe_div(ttm_gp, assets) if pd.notna(ttm_gp) else safe_div(ttm_ebit, assets)
    opm_cur = safe_div(ttm_ebit, ttm_rev)
    opm_prev = safe_div(prev_ebit, prev_rev)
    opm_yoy = (opm_cur - opm_prev) if pd.notna(opm_cur) and pd.notna(opm_prev) else np.nan

    f_pts = 0
    if pd.notna(ttm_ni) and ttm_ni > 0:
        f_pts += 1
    if pd.notna(ttm_ocf) and pd.notna(ttm_ni) and ttm_ocf > ttm_ni:
        f_pts += 1
    if pd.notna(debt_ratio) and pd.notna(prev_debt_ratio) and debt_ratio < prev_debt_ratio:
        f_pts += 1
    if pd.notna(opm_yoy) and opm_yoy > 0:
        f_pts += 1
    if pd.notna(share_growth_1y) and share_growth_1y <= 0.001:
        f_pts += 1

    reprt_label_map = {"11011": "사업", "11013": "1Q", "11012": "반기", "11014": "3Q"}
    report_tag = f"{latest_y}.{reprt_label_map.get(latest_r, latest_r)}({latest_fs})"

    return {
        "code": code,
        "schema_ver": CACHE_SCHEMA_VER,
        "fetched_at": datetime.now(KST).strftime("%Y-%m-%d"),
        "report_tag": report_tag,
        "ksic_prefix": ksic_prefix,
        "sector_name": sector_name,
        "ttm_rev": ttm_rev,
        "ttm_gp": ttm_gp,
        "ttm_ebit": ttm_ebit,
        "ttm_ni": ttm_ni,
        "ttm_ocf": ttm_ocf,
        "ttm_fcf": ttm_fcf,
        "assets": assets,
        "liab": liab,
        "equity": equity,
        "equity_parent": equity_parent,
        "nci": nci,
        "total_cash": total_cash,
        "total_debt": total_debt,
        "net_debt": net_debt,
        "net_debt_ebit": net_debt_ebit,
        "int_cov_pure": int_cov_pure,
        "accrual_ratio": accrual_ratio,
        "share_growth_1y": share_growth_1y,
        "asset_growth": asset_growth,
        "rev_growth": rev_growth,
        "debt_ratio": debt_ratio,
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
# 4. 2~4단계: 배제 게이트 · EV 보정 스코어링 · 업종 캡 & 버퍼 룰 · 봉인 로그
# =============================================================================
def apply_inversion_gates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """2단계: 한국형 역발상 5대 배제 게이트 (v1.1 순차입/EBIT 기반 부실 컷)."""
    # KSIC 금융·보험업(64~66) 2차 자동 제외
    non_fin = df[~df["ksic_prefix"].isin(EXCLUDE_KSIC_PREFIX)].copy()
    stats = {"input": len(non_fin), "cut_fin_ksic": len(df) - len(non_fin)}

    c_profit = (
        (non_fin["ttm_ebit"] > 0)
        & (non_fin["ttm_ocf"] > 0)
        & (non_fin["accrual_ratio"].fillna(0.0) <= MAX_ACCRUAL_RATIO)
    )
    stats["cut_profit_accrual"] = int((~c_profit).sum())

    c_dilution = non_fin["share_growth_1y"].fillna(0.0) <= MAX_SHARE_DILUTION
    stats["cut_dilution"] = int((~c_dilution).sum())

    c_bloat = ~(
        (non_fin["asset_growth"].fillna(0.0) > MAX_ASSET_GROWTH)
        & ((non_fin["asset_growth"].fillna(0.0) - non_fin["rev_growth"].fillna(0.0)) > ASSET_REV_GAP)
    )
    stats["cut_asset_bloat"] = int((~c_bloat).sum())

    # v1.1: 부채비율 <= 200% AND 순차입금/EBIT <= 4.0배 (순현금 자동 통과) AND 순차입 기업 순수 이자보상 >= 3.0
    c_solvency = (
        (non_fin["equity"] > 0)
        & (non_fin["debt_ratio"].fillna(99.0) <= MAX_DEBT_RATIO)
        & (non_fin["net_debt_ebit"].fillna(0.0) <= MAX_NET_DEBT_EBIT)
        & ((non_fin["net_debt"].fillna(0.0) <= 0) | (non_fin["int_cov_pure"].fillna(999.0) >= MIN_PURE_INT_COV))
    )
    stats["cut_solvency"] = int((~c_solvency).sum())

    c_market = (non_fin["zero_vol_20d"] <= 1) & (non_fin["zero_vol_1y"] <= 5) & (~non_fin["is_halted"])
    stats["cut_suspension"] = int((~c_market).sum())

    passed = non_fin[c_profit & c_dilution & c_bloat & c_solvency & c_market].copy()
    stats["passed"] = len(passed)
    return passed, stats


def score_vqi_universe(df: pd.DataFrame) -> pd.DataFrame:
    """3단계: 백분위 랭크 기반 3축 복합 스코어링 (v1.1 EV 비지배지분 + 50% 하한 보정)."""
    out = df.copy()
    mcap_krw = out["mcap_eok"] * 1e8

    # v1.1: EV = 시총 + 이자발생부채 + 비지배지분(NCI) - 현금성자산 (하한: 시총의 50%)
    raw_ev = (
        mcap_krw
        + out["total_debt"].fillna(0.0)
        + out["nci"].fillna(0.0)
        - out["total_cash"].fillna(0.0)
    )
    ev_krw = np.maximum(raw_ev, mcap_krw * EV_FLOOR_RATIO)
    out["ev_ebit"] = ev_krw / out["ttm_ebit"]
    out["fcf_yield"] = out["ttm_fcf"] / mcap_krw

    pbr_denom = out["equity_parent"].where(out["equity_parent"] > 0, out["equity"])
    out["pbr"] = mcap_krw / pbr_denom

    out = out[(out["ev_ebit"] > 0) & (out["ev_ebit"] < 150) & (out["pbr"] > 0.05) & (out["pbr"] < 30)].copy()

    def pct_rank(s: pd.Series, ascending: bool = True) -> pd.Series:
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


def select_portfolio_with_buffer(
    scored: pd.DataFrame, prev_codes: list[str], equity_alloc: float
) -> tuple[pd.DataFrame, set[str]]:
    """4단계: 버퍼 룰(35위 이내 유지) + 단일 업종 최대 3종목 캡 적용 Top 20 산출."""
    prev_set = set(prev_codes)
    selected_idx = []
    sector_counts: dict[str, int] = {}
    capped_codes: set[str] = set()

    def try_add(idx: int) -> bool:
        sec = str(scored.at[idx, "sector_name"] or "기타업종")
        if sector_counts.get(sec, 0) >= MAX_PER_SECTOR:
            capped_codes.add(str(scored.at[idx, "code"]))
            return False
        selected_idx.append(idx)
        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        return True

    # 1) 기존 보유 중 35위 이내 생존 종목 우선 유지 (업종 캡 준수)
    kept = scored[(scored["code"].isin(prev_set)) & (scored["rank"] <= BUFFER_RANK)]
    for idx in kept.index:
        if len(selected_idx) < TOP_N:
            try_add(idx)

    # 2) 잔여 슬롯은 상위 순위 신규 후보로 충원 (업종 캡 준수)
    for idx in scored.index:
        if len(selected_idx) >= TOP_N:
            break
        if idx not in selected_idx:
            try_add(idx)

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
    return port, capped_codes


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
    cols = [
        "cohort_id", "model_ver", "seal_date", "regime", "equity_alloc", "n_stocks",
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
            log_df[c] = "v1.0" if c == "model_ver" else ""

    period_id, in_window = get_current_rebal_period(now_kst)
    today_str = now_kst.strftime("%Y-%m-%d")

    kospi_now = regime_info["indices"]["KOSPI"]["close"]
    kosdaq_now = regime_info["indices"]["KOSDAQ"]["close"]

    should_seal = (
        len(log_df) == 0
        or force_seal
        or (in_window and (period_id not in set(log_df["cohort_id"].astype(str))))
    )

    if should_seal and len(port) > 0:
        cohort_key = (
            period_id
            if period_id not in set(log_df["cohort_id"].astype(str))
            else f"{period_id}_{MODEL_VERSION}_{today_str}"
        )
        new_row = {
            "cohort_id": cohort_key,
            "model_ver": MODEL_VERSION,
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
# 5. 다크 테마 3탭 HTML 대시보드 생성 (노션 임베드 최적화)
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

    # Top 20 업종 분포 요약
    sec_dist = port["sector_name"].value_counts().head(5)
    sec_summary = " · ".join(f"{k}({v})" for k, v in sec_dist.items())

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
            elif "업종캡" in act:
                act_cls = "act-cap"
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
                <div class="stk-name">{html.escape(str(r['name']))} <span class="sec-tag">{html.escape(str(r['sector_name']))}</span></div>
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
        ver_str = str(r.get("model_ver", "v1.0"))
        log_rows.append(f"""
        <tr>
          <td class="strong">{html.escape(str(r['cohort_id']))} <span class="muted">({html.escape(ver_str)})</span></td>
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
  .sec-tag {{
    font-size: 9.5px; font-weight: 500; color: #cbd5e1;
    background: rgba(148,163,184,.16); padding: 1px 5px; border-radius: 3px; margin-left: 4px;
  }}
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
  .act-cap {{ background: rgba(244,114,182,.18); color: #f472b6; }}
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
      <div class="sub">갱신: {now_kst.strftime('%Y-%m-%d %H:%M KST')} · OpenDART TTM(EV 비지배지분·하한50% 보정) · 밸류(45)+퀄리티(35)+추세(20) · 업종캡 {MAX_PER_SECTOR}</div>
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
      <div class="k-sub">금융·지주·스팩·12M 하위20% 제외 → DART 조회 {funnel['dart_loaded']:,}종목</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">2단계 한국형 배제 게이트 통과</div>
      <div class="k-val" style="color:#4ade80">{gate_stats['passed']:,}종목</div>
      <div class="k-sub">적자·발생액({gate_stats['cut_profit_accrual']}) · 희석({gate_stats['cut_dilution']}) · 순차입/부채({gate_stats['cut_solvency']}) 차단</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">KOSPI / KOSDAQ 200일선 레짐</div>
      <div class="k-val">{k_info['close']:,.1f} ({k_info['gap_pct']:+.1f}%) · {q_info['close']:,.1f} ({q_info['gap_pct']:+.1f}%)</div>
      <div class="k-sub">{html.escape(regime_info['desc'])}</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">포트폴리오 규칙 (연 4회 · 업종캡 {MAX_PER_SECTOR} · 버퍼 35위)</div>
      <div class="k-val">{len(port)}종목 × {port['target_weight_pct'].iloc[0] if len(port) else 0:.1f}%</div>
      <div class="k-sub">주요 업종: {html.escape(sec_summary)}</div>
    </div>
  </div>

  <div class="tabs">
    <div class="tab-btns">
      <button class="tab-btn active" onclick="switchTab('tab1', this)">1. 최종 포트폴리오 Top 20</button>
      <button class="tab-btn" onclick="switchTab('tab2', this)">2. 버퍼·차선 후보 (차순위 20)</button>
      <button class="tab-btn" onclick="switchTab('tab3', this)">3. 분기 봉인 로그 & 게이트 진단</button>
    </div>
    <div class="muted" style="font-size:10.5px">단위: EV/EBIT·PBR(배), FCF·GP/A·OPM개선·6M-1M·120MA(%)</div>
  </div>

  <div id="tab1" class="tab-panel active">
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="num">#</th><th>종목 (업종 · 시장 · 공시)</th><th class="num">시총</th>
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
            <th class="num">#</th><th>종목 (업종 · 시장 · 공시)</th><th class="num">시총</th>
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
      <div class="gate-box"><div class="g-t">4. 부채(&gt;200%)·순차입/EBIT(&gt;4x)</div><div class="g-n">-{gate_stats['cut_solvency']}종목</div></div>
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
    <span>※ 매매 전 DART 최근 공시(유상증자·CB·관리종목) 확인 필수 · v1.1 EV 비지배지분·하한50% &amp; 순차입/EBIT 부실컷 &amp; 업종캡 {MAX_PER_SECTOR} 적용</span>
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
    parser = argparse.ArgumentParser(description="KR Small-Mid Cap VQI Quant Screener v1.1")
    parser.add_argument("--force-seal", action="store_true", help="현재 결과를 강제로 신규 코호트 봉인")
    parser.add_argument("--refresh-cache", action="store_true", help="OpenDART 캐시 무시하고 강제 재조회")
    args = parser.parse_args()

    if not DART_API_KEY:
        raise SystemExit("[ERROR] DART_API_KEY 환경변수(또는 .env / GitHub Secret)가 설정되지 않았습니다.")

    now_kst = datetime.now(KST)
    print(f"[{MODEL_NAME} {MODEL_VERSION}] 실행 시작: {now_kst.strftime('%Y-%m-%d %H:%M:%S KST')}")

    regime_info = evaluate_market_regime()
    print(f"[REGIME] {regime_info['regime']} | 주식 {regime_info['equity_alloc']*100:.0f}% | {regime_info['desc']}")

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

    price_rows = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(compute_price_features, c): c for c in mcap_df["code"].tolist()}
        for f in as_completed(futs):
            res = f.result()
            if res:
                price_rows.append(res)

    price_df = pd.DataFrame(price_rows)
    uni_df = mcap_df.merge(price_df, on="code", how="inner")
    uni_df = uni_df[uni_df["avg_val_20d"] >= MIN_AVG_TRADING_KRW].copy()
    liquid_cnt = len(uni_df)

    if len(uni_df) >= 50:
        q20 = uni_df["ret_12m"].quantile(0.20)
        uni_df = uni_df[uni_df["ret_12m"] >= q20].copy()
    uni_df = uni_df.sort_values("mcap_eok", ascending=False).reset_index(drop=True)
    print(f"[STAGE 1-2] 유동성(≥5억) 통과 {liquid_cnt:,} -> 12M 하위20% 제외 후 {len(uni_df):,}종목")

    # OpenDART TTM 재무 수집 (스키마 버전 v1.1 자동 체크 + 14일 캐시)
    corp_map = load_corp_code_map()
    cache = {} if args.refresh_cache else load_fund_cache()
    slots = get_candidate_report_slots(now_kst)

    to_fetch = []
    for code in uni_df["code"].tolist():
        corp_cd = corp_map.get(code)
        if not corp_cd:
            continue
        cached = cache.get(code)
        if cached and not args.refresh_cache and cached.get("schema_ver") == CACHE_SCHEMA_VER:
            try:
                f_dt = datetime.strptime(cached["fetched_at"], "%Y-%m-%d").replace(tzinfo=KST)
                if (now_kst - f_dt).days < CACHE_TTL_DAYS:
                    continue
            except Exception:
                pass
        to_fetch.append((code, corp_cd))

    if len(to_fetch) > MAX_DART_FETCH:
        print(f"[DART] 신규/업그레이드 조회 대상 {len(to_fetch)}건 중 {MAX_DART_FETCH}건 우선 조회")
        to_fetch = to_fetch[:MAX_DART_FETCH]
    else:
        print(f"[DART] 신규/v1.1 업그레이드 조회 대상: {len(to_fetch)}종목 (스레드 {DART_WORKERS})")

    if to_fetch:
        done_cnt = 0
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=DART_WORKERS) as ex:
            futs = {
                ex.submit(fetch_company_ttm_fundamentals, code, corp_cd, slots): code
                for code, corp_cd in to_fetch
            }
            for f in as_completed(futs):
                done_cnt += 1
                res = f.result()
                if res:
                    cache[futs[f]] = res
                if done_cnt % 50 == 0 or done_cnt == len(to_fetch):
                    elapsed = time.monotonic() - t0
                    print(f"  -> DART 진행: {done_cnt}/{len(to_fetch)} ({elapsed:.0f}s)")
                    save_fund_cache(cache)
        save_fund_cache(cache)

    fund_rows = [
        cache[c] for c in uni_df["code"].tolist()
        if c in cache and cache[c].get("schema_ver") == CACHE_SCHEMA_VER
    ]
    if not fund_rows:
        raise SystemExit("[ERROR] 유효한 OpenDART v1.1 재무 데이터를 불러오지 못했습니다.")

    fund_df = pd.DataFrame(fund_rows)
    merged = uni_df.merge(fund_df, on="code", how="inner")
    print(f"[DART] 재무 병합 완료: {len(merged):,}종목")

    passed_df, gate_stats = apply_inversion_gates(merged)
    print(
        f"[STAGE 2] 배제 게이트 통과: {gate_stats['passed']}/{gate_stats['input']} "
        f"(KSIC금융제외 -{gate_stats['cut_fin_ksic']}, 적자/발생액 -{gate_stats['cut_profit_accrual']}, "
        f"희석 -{gate_stats['cut_dilution']}, 자산팽창 -{gate_stats['cut_asset_bloat']}, "
        f"부채/순차입 -{gate_stats['cut_solvency']})"
    )

    scored_df = score_vqi_universe(passed_df)
    prev_codes = get_prev_sealed_codes()
    port_df, capped_codes = select_portfolio_with_buffer(scored_df, prev_codes, regime_info["equity_alloc"])

    port_codes = set(port_df["code"].tolist())
    bench_next = scored_df[~scored_df["code"].isin(port_codes)].head(20).copy()

    def label_bench(row) -> str:
        if str(row["code"]) in capped_codes:
            return "업종캡 제외"
        return "버퍼 존" if row["rank"] <= BUFFER_RANK else "차선 대기"

    bench_next["action"] = bench_next.apply(label_bench, axis=1)

    log_df = update_sealed_signal_log(port_df, regime_info, now_kst, force_seal=args.force_seal)

    export_cols = [
        "rank", "code", "name", "sector_name", "market", "mcap_eok", "chart_close", "target_weight_pct",
        "action", "total_score", "score_value", "score_quality", "score_trend",
        "ev_ebit", "fcf_yield", "pbr", "gpa", "opm_cur", "opm_yoy", "f_pts",
        "ret_6m_1m", "dist_ma120", "share_growth_1y", "debt_ratio", "net_debt_ebit", "report_tag",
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

    print(f"[DONE] {MODEL_VERSION} Top {len(port_df)} 저장 완료 -> {TOP20_CSV_FILE.name}, {HTML_REPORT_FILE}")
    print(
        port_df[["rank", "code", "name", "sector_name", "mcap_eok", "total_score", "ev_ebit", "gpa", "action"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
