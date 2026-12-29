"""
排列5 9大模型预测引擎（纯 Python 标准库，零外部依赖）

玩法规则：
- 5 个位置：万、千、百、十、个（每位 0~9，严格有序、可重复）
- 每日 21:25 开奖
- 一等奖（5 位全对）：固定 100,000 元（单注 2 元）

9 大模型：
1. 随机基线 (random)
2. 频率统计 (frequency)
3. 贝叶斯 (bayesian) —— 修复大乐透原版固定种子死锁 Bug，按期号动态种子采样
4. 马尔可夫链 (markov)
5. 遗漏回归 (gap)
6. 二阶转移 (markov2)
7. 逻辑回归加权 (logreg)
8. 遗传算法 (genetic)
9. 集成投票 (ensemble)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import ssl
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
HISTORY_PATH = DATA_DIR / "history.json"
PREDICTIONS_PATH = DATA_DIR / "predictions.json"
STATS_PATH = DATA_DIR / "stats.json"

POS_LABELS = ["万位", "千位", "百位", "十位", "个位"]
DIGITS = list(range(10))

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

SPORTTERY_P5_URL = (
    "https://webapi.sporttery.cn/gateway/lottery/getHistoryPageListV1.qry"
    "?gameNo=350133&provinceId=0&pageSize={page_size}&isVerify=1&pageNo={page}"
)
FIVEHUNDRED_P5_URL = "https://datachart.500.com/pl5/history/inc/history.php?limit={limit}"

MODEL_META = [
    ("random", "随机基线", "#64748b"),
    ("frequency", "频率统计", "#3b82f6"),
    ("bayesian", "贝叶斯", "#06b6d4"),
    ("markov", "马尔可夫链", "#a855f7"),
    ("gap", "遗漏回归", "#84cc16"),
    ("markov2", "二阶转移", "#ec4899"),
    ("logreg", "逻辑加权", "#f97316"),
    ("genetic", "遗传算法", "#10b981"),
    ("xgboost", "XGBoost", "#14b8a6"),
    ("lstm", "LSTM", "#6366f1"),
    ("transformer", "Transformer", "#f43f5e"),
    ("ensemble", "集成投票", "#eab308"),
    ("hedge", "动态加权", "#fbbf24"),
]


# ---------------------------------------------------------------------------
# 数据抓取
# ---------------------------------------------------------------------------
def _http_get(url: str, referer: str = "", timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={**HEADERS, **({"Referer": referer} if referer else {})})
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return resp.read()


def fetch_from_sporttery(max_pages: int = 10, page_size: int = 100) -> List[Dict]:
    records: List[Dict] = []
    for page in range(1, max_pages + 1):
        url = SPORTTERY_P5_URL.format(page_size=page_size, page=page)
        raw = _http_get(url, referer="https://www.sporttery.cn/")
        payload = json.loads(raw.decode("utf-8"))
        val = payload.get("value") or {}
        items = val.get("list") or []
        if not items:
            break
        for it in items:
            res = str(it.get("lotteryDrawResult", "")).strip().split()
            if len(res) != 5:
                continue
            try:
                digits = [int(x) for x in res]
                if not all(0 <= d <= 9 for d in digits):
                    continue
                sales_raw = str(it.get("totalSaleAmount", "0")).replace(",", "") or "0"
                pool_raw = str(it.get("poolBalanceAfterdraw", "0")).replace(",", "") or "0"
                records.append({
                    "issue": str(it["lotteryDrawNum"]).strip(),
                    "date": str(it.get("lotteryDrawTime", "")).strip()[:10],
                    "digits": digits,
                    "sales": int(float(sales_raw)),
                    "pool": int(float(pool_raw)),
                })
            except (KeyError, ValueError):
                continue
        total_pages = int(val.get("pages", 1) or 1)
        if page >= total_pages:
            break
    return records


def fetch_from_500(limit: int = 20000, diag: Optional[List[str]] = None) -> List[Dict]:
    urls = [
        f"https://datachart.500.com/plw/history/inc/history.php?limit={limit}",
        "https://datachart.500.com/plw/history/inc/history.php?start=04001&end=99999",
    ]
    last_html = ""
    for url in urls:
        try:
            raw = _http_get(url, referer="https://datachart.500.com/", timeout=45)
        except Exception as exc:
            if diag is not None:
                diag.append(f"500 url={url} error={type(exc).__name__}: {exc}")
            continue
        html = raw.decode("gb18030", errors="replace")
        last_html = html
        if diag is not None:
            diag.append(f"500 url={url} bytes={len(raw)} len={len(html)}")

        row_re = re.compile(
            r'<tr[^>]*class="[^"]*t_tr1[^"]*"[^>]*>(.*?)</tr>',
            re.DOTALL | re.IGNORECASE,
        )
        comment_re = re.compile(r"<!--.*?-->", re.DOTALL)
        td_re = re.compile(r"<td[^>]*>(.*?)</td>", re.DOTALL | re.IGNORECASE)
        tag_re = re.compile(r"<[^>]+>")
        records: List[Dict] = []
        for rm in row_re.finditer(html):
            row_html = comment_re.sub("", rm.group(1))
            cells = [
                tag_re.sub("", c).replace("&nbsp;", " ").strip()
                for c in td_re.findall(row_html)
            ]
            if len(cells) < 3:
                continue
            issue = cells[0].strip()
            if not re.fullmatch(r"\d{5}", issue):
                continue
            # 情形1：第2列是 "7 5 5 1 5"；情形2：第2~6列各一个数字
            digits_str = re.findall(r"\d", cells[1])
            date = ""
            sales = 0
            if len(digits_str) == 5:
                digits = [int(x) for x in digits_str]
                rest = cells[2:]
            elif len(cells) >= 7 and all(re.fullmatch(r"\d", c) for c in cells[1:6]):
                digits = [int(c) for c in cells[1:6]]
                rest = cells[6:]
            else:
                continue
            for c in rest:
                if not date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", c):
                    date = c
                elif not sales and re.fullmatch(r"[\d,]+", c) and int(c.replace(",", "") or 0) > 10000:
                    sales = int(c.replace(",", ""))
            records.append({
                "issue": issue,
                "date": date,
                "digits": digits,
                "sales": sales,
                "pool": 0,
            })
        if records:
            return records
        if diag is not None:
            m = re.search(r'<tr[^>]*class="[^"]*t_tr1[^"]*"[^>]*>.*?</tr>', html, re.DOTALL | re.IGNORECASE)
            sample = (m.group(0)[:500] if m else html[:500]).replace("\n", " ")
            diag.append(f"500 parsed 0 rows; sample={sample}")
    if diag is not None and not last_html:
        diag.append("500 returned no HTML")
    return []


def load_history() -> List[Dict]:
    if not HISTORY_PATH.exists():
        return []
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.sort(key=lambda r: r["issue"])
    return data


def save_history(records: List[Dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Dict] = {r["issue"]: r for r in records}
    out = sorted(merged.values(), key=lambda r: r["issue"])
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def update_history(full: bool = False) -> List[Dict]:
    existing = load_history()
    by_issue = {r["issue"]: r for r in existing}
    need_full = full or len(existing) < 5000
    max_pages = 100 if need_full else 2
    limit = 20000 if need_full else 100
    diag: List[str] = [
        f"time_utc={datetime.now(timezone.utc).isoformat()}",
        f"existing={len(existing)} full={full}",
    ]

    fetched: List[Dict] = []
    try:
        print(f"从 500 彩票网抓取排列5（limit={limit}）...")
        fetched = fetch_from_500(limit=limit, diag=diag)
        print(f"500 彩票网返回 {len(fetched)} 条")
        diag.append(f"500 count={len(fetched)}")
    except Exception as exc:
        print(f"500 彩票网失败：{exc}，降级到体彩官方 API...")
        diag.append(f"500 outer_error={type(exc).__name__}: {exc}")

    if not fetched:
        try:
            print(f"从中国体彩官方 API 抓取排列5（max_pages={max_pages}）...")
            fetched = fetch_from_sporttery(max_pages=max_pages)
            print(f"官方 API 返回 {len(fetched)} 条")
            diag.append(f"sporttery count={len(fetched)}")
        except Exception as exc2:
            print(f"官方 API 也失败：{exc2}")
            diag.append(f"sporttery error={type(exc2).__name__}: {exc2}")

    added = 0
    for r in fetched:
        if r["issue"] not in by_issue:
            added += 1
        by_issue[r["issue"]] = r
    out = sorted(by_issue.values(), key=lambda r: r["issue"])
    debug_path = DATA_DIR / "fetch_debug.txt"
    if out:
        save_history(out)
        if debug_path.exists():
            debug_path.unlink()
        print(f"历史库共 {len(out)} 期（本次新增 {added} 期，最新 {out[-1]['issue']}）")
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        debug_path.write_text("\n".join(diag) + "\n", encoding="utf-8")
        print("诊断信息已写入 data/fetch_debug.txt")
    return out


# ---------------------------------------------------------------------------
# 概率与采样工具
# ---------------------------------------------------------------------------
def _issue_seed(model_name: str, target_issue: str, salt: int = 0) -> int:
    digest = hashlib.sha256(f"{model_name}:{target_issue}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _normalize(weights: List[float]) -> List[float]:
    total = sum(max(0.0, w) for w in weights)
    if total <= 0:
        return [0.1] * 10
    return [max(0.0, w) / total for w in weights]


def _sample_digit(probs: List[float], rng: random.Random) -> int:
    norm = _normalize(probs)
    r = rng.random()
    acc = 0.0
    for d, p in enumerate(norm):
        acc += p
        if acc >= r:
            return d
    return 9


def _softmax(scores: List[float], temp: float = 1.0) -> List[float]:
    mx = max(scores)
    exps = [math.exp((s - mx) / max(temp, 1e-6)) for s in scores]
    return _normalize(exps)


def _next_issue(latest_issue: str) -> str:
    try:
        return f"{int(latest_issue) + 1:05d}"
    except ValueError:
        return latest_issue + "_next"


def _next_date(latest_date: str) -> str:
    try:
        dt = datetime.strptime(latest_date, "%Y-%m-%d") + timedelta(days=1)
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# 9 大按位预测模型
# ---------------------------------------------------------------------------
def predict_random(history: List[Dict], target_issue: str) -> List[int]:
    rng = random.Random(_issue_seed("random", target_issue))
    return [rng.randint(0, 9) for _ in range(5)]


def predict_frequency(history: List[Dict], target_issue: str, window: int = 300) -> List[int]:
    rng = random.Random(_issue_seed("frequency", target_issue))
    recent = history[-window:] if len(history) > window else history
    out: List[int] = []
    for pos in range(5):
        cnt = [1.0] * 10
        for row in recent:
            cnt[row["digits"][pos]] += 1.0
        out.append(_sample_digit(cnt, rng))
    return out


def predict_bayesian(
    history: List[Dict],
    target_issue: str,
    prior_strength: float = 30.0,
    time_decay: float = 0.995,
) -> List[int]:
    """Beta-Bernoulli 按位贝叶斯模型；修复固定种子死锁，改为按期号动态种子。"""
    rng = random.Random(_issue_seed("bayesian", target_issue))
    prior_a = prior_strength * 0.1
    prior_b = prior_strength * 0.9
    n = len(history)
    out: List[int] = []
    for pos in range(5):
        succ = [0.0] * 10
        tot = 0.0
        for idx, row in enumerate(history):
            w = time_decay ** (n - idx - 1)
            tot += w
            succ[row["digits"][pos]] += w
        probs = [(prior_a + succ[d]) / (prior_a + prior_b + tot) for d in range(10)]
        out.append(_sample_digit(probs, rng))
    return out


def predict_markov(history: List[Dict], target_issue: str) -> List[int]:
    rng = random.Random(_issue_seed("markov", target_issue))
    if len(history) < 2:
        return predict_random(history, target_issue)
    last = history[-1]["digits"]
    out: List[int] = []
    for pos in range(5):
        counts = [1.0] * 10
        for i in range(len(history) - 1):
            if history[i]["digits"][pos] == last[pos]:
                counts[history[i + 1]["digits"][pos]] += 1.0
        out.append(_sample_digit(counts, rng))
    return out


def predict_gap(history: List[Dict], target_issue: str) -> List[int]:
    """遗漏均值回归：遗漏越久权重适度上升（理论平均遗漏 9 期）。"""
    rng = random.Random(_issue_seed("gap", target_issue))
    out: List[int] = []
    n = len(history)
    for pos in range(5):
        last_seen = [-1] * 10
        for idx, row in enumerate(history):
            last_seen[row["digits"][pos]] = idx
        weights = []
        for d in range(10):
            gap = n - last_seen[d] if last_seen[d] >= 0 else n + 1
            weights.append(0.5 + math.log1p(gap))
        out.append(_sample_digit(weights, rng))
    return out


def predict_markov2(history: List[Dict], target_issue: str) -> List[int]:
    """二阶马尔可夫转移：结合前 2 期同位与上期相邻位。"""
    rng = random.Random(_issue_seed("markov2", target_issue))
    if len(history) < 3:
        return predict_markov(history, target_issue)
    d1 = history[-1]["digits"]
    d2 = history[-2]["digits"]
    out: List[int] = []
    for pos in range(5):
        counts = [1.0] * 10
        for i in range(len(history) - 2):
            if history[i]["digits"][pos] == d2[pos] and history[i + 1]["digits"][pos] == d1[pos]:
                counts[history[i + 2]["digits"][pos]] += 3.0
            elif history[i + 1]["digits"][pos] == d1[pos]:
                counts[history[i + 2]["digits"][pos]] += 0.5
        out.append(_sample_digit(counts, rng))
    return out


def predict_logreg(history: List[Dict], target_issue: str, window: int = 120) -> List[int]:
    """轻量特征加权 Softmax（结合短期频率、长期频率、近 10 期反热权重）。"""
    rng = random.Random(_issue_seed("logreg", target_issue))
    recent_long = history[-window:] if len(history) > window else history
    recent_short = history[-30:] if len(history) > 30 else history
    recent_10 = history[-10:] if len(history) > 10 else history
    out: List[int] = []
    for pos in range(5):
        c_long = Counter(r["digits"][pos] for r in recent_long)
        c_short = Counter(r["digits"][pos] for r in recent_short)
        c_10 = Counter(r["digits"][pos] for r in recent_10)
        n_l = max(1, len(recent_long))
        n_s = max(1, len(recent_short))
        n_10 = max(1, len(recent_10))
        scores = []
        for d in range(10):
            s = (
                2.5 * (c_long[d] / n_l - 0.1)
                + 1.8 * (c_short[d] / n_s - 0.1)
                - 0.8 * (c_10[d] / n_10 - 0.1)
            )
            scores.append(s)
        probs = _softmax(scores, temp=0.35)
        out.append(_sample_digit(probs, rng))
    return out


def predict_genetic(history: List[Dict], target_issue: str, lookback: int = 60) -> List[int]:
    """轻量遗传演化：以近期同位命中 + 和值均衡为适应度演化 5 位组合。"""
    rng = random.Random(_issue_seed("genetic", target_issue))
    recent = history[-lookback:] if len(history) > lookback else history
    pos_freq = [[0] * 10 for _ in range(5)]
    for row in recent:
        for p in range(5):
            pos_freq[p][row["digits"][p]] += 1

    def fitness(cand: List[int]) -> float:
        freq_score = sum(pos_freq[p][cand[p]] for p in range(5))
        s = sum(cand)
        sum_penalty = abs(s - 22.5) * 0.25
        uniq_bonus = len(set(cand)) * 0.4
        return freq_score + uniq_bonus - sum_penalty

    pop = [[rng.randint(0, 9) for _ in range(5)] for _ in range(28)]
    for _ in range(14):
        pop.sort(key=fitness, reverse=True)
        elite = pop[:8]
        children = elite[:]
        while len(children) < 28:
            a, b = rng.choice(elite), rng.choice(elite)
            cut = rng.randint(1, 4)
            child = a[:cut] + b[cut:]
            if rng.random() < 0.45:
                child[rng.randint(0, 4)] = rng.randint(0, 9)
            children.append(child)
        pop = children
    pop.sort(key=fitness, reverse=True)
    return pop[0]


def predict_ensemble(base_preds: Dict[str, List[int]], target_issue: str) -> List[int]:
    """集成投票：对前 8 个模型按位投票，同票时用期号种子随机决胜。"""
    rng = random.Random(_issue_seed("ensemble", target_issue))
    out: List[int] = []
    for pos in range(5):
        cnt = Counter(digits[pos] for digits in base_preds.values())
        max_v = max(cnt.values())
        top = [d for d, v in cnt.items() if v == max_v]
        out.append(rng.choice(sorted(top)))
    return out


def predict_all(
    history: List[Dict],
    target_issue: str,
    ml_bundle: Optional[Dict[str, object]] = None,
    hedge_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, List[int]]:
    base_funcs = {
        "random": predict_random,
        "frequency": predict_frequency,
        "bayesian": predict_bayesian,
        "markov": predict_markov,
        "gap": predict_gap,
        "markov2": predict_markov2,
        "logreg": predict_logreg,
        "genetic": predict_genetic,
    }
    preds = {name: fn(history, target_issue) for name, fn in base_funcs.items()}
    if ml_bundle:
        for name, model_obj in ml_bundle.items():
            preds[name] = model_obj.predict(history)
    preds["ensemble"] = predict_ensemble(preds, target_issue)
    if hedge_weights is not None:
        preds["hedge"] = predict_hedge(preds, hedge_weights, target_issue)
    return preds


def predict_hedge(
    base_preds: Dict[str, List[int]],
    weights: Dict[str, float],
    target_issue: str,
) -> List[int]:
    """动态加权集成（Hedge / 指数加权）：按各模型近期在线权重投票。"""
    rng = random.Random(_issue_seed("hedge", target_issue))
    out: List[int] = []
    for pos in range(5):
        scores = [0.0] * 10
        for name, digits in base_preds.items():
            if name in ("ensemble", "hedge"):
                continue
            w = weights.get(name, 1.0)
            scores[digits[pos]] += w
        best = max(scores)
        cands = [d for d in range(10) if abs(scores[d] - best) < 1e-9]
        out.append(rng.choice(cands))
    return out


def position_votes(preds: Dict[str, List[int]]) -> List[Dict]:
    out = []
    for pos in range(5):
        cnt = Counter(digits[pos] for digits in preds.values())
        votes = [cnt[d] for d in range(10)]
        max_v = max(votes)
        top = [d for d in range(10) if votes[d] == max_v]
        zeros = [d for d in range(10) if votes[d] == 0]
        out.append({
            "pos": pos,
            "label": POS_LABELS[pos],
            "votes": votes,
            "top_digits": top,
            "top_votes": max_v,
            "zero_digits": zeros,
        })
    return out


# ---------------------------------------------------------------------------
# 回测、导出与每日主流程
# ---------------------------------------------------------------------------
def build_predictions(history: List[Dict], backtest_n: int = 100) -> Tuple[List[Dict], Dict]:
    if len(history) < 20:
        raise RuntimeError(f"历史数据不足（仅 {len(history)} 期），无法生成预测")

    try:
        from ml_models import fit_ml_bundle
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from ml_models import fit_ml_bundle
        except ImportError:
            fit_ml_bundle = None

    start_idx = max(10, len(history) - backtest_n)
    backtest_ml = fit_ml_bundle(history[:start_idx]) if fit_ml_bundle else {}
    active_meta = [
        m for m in MODEL_META
        if m[0] not in ("xgboost", "lstm", "transformer") or m[0] in backtest_ml
    ]

    # 在线动态权重初始化（仅针对基础模型）
    base_keys = [k for k, _, _ in active_meta if k not in ("ensemble", "hedge")]
    hedge_weights: Dict[str, float] = {k: 1.0 for k in base_keys}
    eta = 0.08

    records: List[Dict] = []

    # 历史回测（严格因果：只使用 target 之前的历史）
    for i in range(start_idx, len(history)):
        target = history[i]
        past = history[:i]
        preds = predict_all(past, target["issue"], ml_bundle=backtest_ml, hedge_weights=hedge_weights)
        real = target["digits"]
        model_list = []
        for key, label, color in active_meta:
            d = preds[key]
            pos_hits = [1 if d[p] == real[p] else 0 for p in range(5)]
            hit_count = sum(pos_hits)
            model_list.append({
                "model": key,
                "label": label,
                "color": color,
                "digits": d,
                "pos_hits": pos_hits,
                "hit_count": hit_count,
                "prize": 100000 if hit_count == 5 else 0,
            })
        records.append({
            "issue": target["issue"],
            "date": target["date"],
            "real": real,
            "votes": position_votes(preds),
            "models": model_list,
        })
        # 开奖结算后更新动态加权权重（严格因果，限幅防一家独大 + 缓慢回归防旧权重固化）
        for m in model_list:
            k = m["model"]
            if k in hedge_weights:
                w = hedge_weights[k] * math.exp(eta * (m["hit_count"] - 0.5))
                hedge_weights[k] = 0.95 * w + 0.05
        total_w = sum(hedge_weights.values()) or 1.0
        n_w = len(hedge_weights)
        for k in hedge_weights:
            hedge_weights[k] = min(2.2, max(0.3, hedge_weights[k] / total_w * n_w))

    # 最新待开奖期预测（ML 模型使用全部历史重新训练）
    live_ml = fit_ml_bundle(history) if fit_ml_bundle else {}
    latest = history[-1]
    next_issue = _next_issue(latest["issue"])
    next_date = _next_date(latest["date"])
    next_preds = predict_all(history, next_issue, ml_bundle=live_ml, hedge_weights=hedge_weights)
    next_models = [
        {
            "model": key,
            "label": label,
            "color": color,
            "digits": next_preds[key],
            "pos_hits": None,
            "hit_count": None,
            "prize": None,
        }
        for key, label, color in active_meta
    ]
    records.append({
        "issue": next_issue,
        "date": next_date,
        "real": None,
        "votes": position_votes(next_preds),
        "models": next_models,
    })

    # 按期号倒序（最新待开奖期在最前）
    records.reverse()

    # 汇总统计
    settled = [r for r in records if r["real"] is not None]
    model_stats = []
    for key, label, color in active_meta:
        hits_all = []
        hits_30 = []
        exact_5 = 0
        for idx, rec in enumerate(settled):
            m = next(x for x in rec["models"] if x["model"] == key)
            hits_all.append(m["hit_count"])
            if idx < 30:
                hits_30.append(m["hit_count"])
            if m["hit_count"] == 5:
                exact_5 += 1
        n = max(1, len(hits_all))
        n30 = max(1, len(hits_30))
        model_stats.append({
            "model": key,
            "label": label,
            "color": color,
            "issues": len(hits_all),
            "avg_pos_hit": round(sum(hits_all) / n, 3),
            "hit_rate_pct": round(sum(hits_all) / (n * 5) * 100, 2),
            "avg_pos_hit_30": round(sum(hits_30) / n30, 3),
            "exact_5": exact_5,
        })
    model_stats.sort(key=lambda x: (-x["avg_pos_hit"], -x["exact_5"]))

    # 按位票数梯队命中率（随机理论 = 10.00%）
    tier_total: Dict[str, int] = Counter()
    tier_hits: Dict[str, int] = Counter()
    for rec in settled:
        real = rec["real"]
        for pv in rec["votes"]:
            p = pv["pos"]
            for d in range(10):
                v = pv["votes"][d]
                bucket = f"{v}票" if v < 3 else "≥3票"
                tier_total[bucket] += 1
                if d == real[p]:
                    tier_hits[bucket] += 1
    vote_tiers = []
    for b in ["≥3票", "2票", "1票", "0票"]:
        tot = tier_total[b]
        hit = tier_hits[b]
        vote_tiers.append({
            "tier": b,
            "hits": hit,
            "total": tot,
            "rate_pct": round(hit / tot * 100, 2) if tot else 0.0,
        })

    stats = {
        "updated_at": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S CST"),
        "latest_draw_issue": latest["issue"],
        "latest_draw_date": latest["date"],
        "latest_draw_digits": latest["digits"],
        "next_issue": next_issue,
        "next_date": next_date,
        "history_count": len(history),
        "settled_backtest_count": len(settled),
        "random_baseline_pct": 10.0,
        "model_stats": model_stats,
        "vote_tiers": vote_tiers,
    }
    return records, stats


def run(full: bool = False, offline: bool = False, backtest_n: int = 60) -> None:
    if offline:
        history = load_history()
        print(f"离线模式：读取本地 {len(history)} 期历史")
    else:
        history = update_history(full=full)

    if not history:
        raise RuntimeError("没有可用的历史开奖数据")

    records, stats = build_predictions(history, backtest_n=backtest_n)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(PREDICTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(
        f"导出完成：预测 {len(records)} 期（待开奖 {stats['next_issue']}），"
        f"回测 {stats['settled_backtest_count']} 期，模型榜首 {stats['model_stats'][0]['label']}"
        f"（位命中率 {stats['model_stats'][0]['hit_rate_pct']}%）"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="排列5 9大模型更新与预测")
    parser.add_argument("--full", action="store_true", help="强制全量抓取历史")
    parser.add_argument("--offline", action="store_true", help="仅使用本地 history.json")
    parser.add_argument("--backtest", type=int, default=60, help="回测期数（默认 60）")
    args = parser.parse_args()
    run(full=args.full, offline=args.offline, backtest_n=args.backtest)
