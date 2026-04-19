from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import time
from pathlib import Path

try:
    import requests
except ModuleNotFoundError:
    requests = None

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


# ================= НАСТРОЙКИ =================
ACCOUNT_ID = int(os.getenv("DOTA_ACCOUNT_ID", "13405828"))
NUM_MATCHES = int(os.getenv("DOTA_NUM_MATCHES", "1200"))

RECENT_WINDOWS = (5, 10, 20)
PRIMARY_RECENT_WINDOW = 10
PLAYER_RECENT_WINDOW = PRIMARY_RECENT_WINDOW
MIN_PLAYERS_WITH_HISTORY_PER_SIDE = 3
MIN_GROUP_SIZE = 20
ROLE_HISTORY_WINDOW = 20
ROLE_DETAIL_LOOKBACK_MATCHES = 50
OFF_ROLE_MIN_RESOLVED_MATCHES = 8
TEAMPLAY_MIN_HISTORY_MATCHES = 5
ROLE_NOVICE_MAX_PREV_MATCHES = 3
ROLE_MAIN_MIN_SHARE = 0.4
ROLE_MAIN_MIN_PREV_MATCHES = 5

SOLO_ONLY = env_bool("DOTA_SOLO_ONLY", True)
REQUIRE_FULL_HUMAN_LOBBY = env_bool("DOTA_REQUIRE_FULL_HUMAN_LOBBY", True)
PATCH_FILTER_MODE = os.getenv("DOTA_PATCH_FILTER_MODE", "most_common")   # "all" или "most_common"
MIN_MATCHES_ON_PATCH = int(os.getenv("DOTA_MIN_MATCHES_ON_PATCH", "60"))

TEAM_HISTORY_PAGE_SIZE = int(os.getenv("DOTA_TEAM_HISTORY_PAGE_SIZE", "100"))
TEAM_HISTORY_MAX_PAGES = int(os.getenv("DOTA_TEAM_HISTORY_MAX_PAGES", "0"))
MAX_STREAK_CLIP = int(os.getenv("DOTA_MAX_STREAK_CLIP", "6"))
PLAYER_FULL_HISTORY_ENABLED = env_bool("DOTA_ENABLE_PLAYER_FULL_HISTORY", True)
PLAYER_FULL_HISTORY_HERO_MIN_ID = int(os.getenv("DOTA_PLAYER_FULL_HISTORY_HERO_MIN_ID", "1"))
PLAYER_FULL_HISTORY_HERO_MAX_ID = int(os.getenv("DOTA_PLAYER_FULL_HISTORY_HERO_MAX_ID", "160"))
MIN_USER_MATCHES_REQUIRED = int(os.getenv("DOTA_MIN_USER_MATCHES_REQUIRED", "600"))

BOOTSTRAP_SAMPLES = 4000
STRATIFIED_PERMUTATIONS = 5000
THIRTY_DAYS_SECONDS = 30 * 24 * 60 * 60
ABANDON_LEAVER_STATUS_THRESHOLD = 2
RETRYABLE_HTTP_STATUSES = {429, 500, 502, 503, 504, 520, 521, 522, 524}

CACHE_DIR = Path("dota_cache")
PLAYERS_CACHE_DIR = CACHE_DIR / "players"
MATCHES_CACHE_DIR = CACHE_DIR / "matches"
PLOTS_DIR = CACHE_DIR / "plots"

API_BASE = "https://api.opendota.com/api"
API_KEY = "d34a0a4e-db4f-4021-a1ed-3b6051851b14"

ANALYSIS_MODE = os.getenv("DOTA_ANALYSIS_MODE", "full")
OFFROLE_SUMMARY_SIDE = os.getenv("DOTA_OFFROLE_SUMMARY_SIDE", "ally")
CACHE_ONLY = env_bool("DOTA_CACHE_ONLY", False)
STRICT_FETCH = env_bool("DOTA_STRICT_FETCH", False)
INCLUDE_SIGNIFICANT_ONLY = env_bool("DOTA_INCLUDE_SIGNIFICANT_ONLY", False)
TRIGGER_PLAYER_REFRESH = env_bool("DOTA_TRIGGER_PLAYER_REFRESH", False)
REFRESH_USER_MATCHES = env_bool("DOTA_REFRESH_USER_MATCHES", False)
REFRESH_MATCH_DETAILS = env_bool("DOTA_REFRESH_MATCH_DETAILS", False)
REFRESH_PLAYER_HISTORIES = env_bool("DOTA_REFRESH_PLAYER_HISTORIES", False)
ALLOW_ROLE_DETAILS_FETCH = env_bool("DOTA_ALLOW_ROLE_DETAILS_FETCH", False)

REQUEST_SLEEP = float(os.getenv("DOTA_REQUEST_SLEEP", "0.15"))
REQUEST_MAX_RETRIES = int(os.getenv("DOTA_REQUEST_MAX_RETRIES", "12"))
REQUEST_RETRY_BASE_SECONDS = float(os.getenv("DOTA_REQUEST_RETRY_BASE_SECONDS", "2.0"))
PLAYER_REFRESH_WAIT_SECONDS = float(os.getenv("DOTA_PLAYER_REFRESH_WAIT_SECONDS", "15"))

PLAYERS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
MATCHES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ================= УТИЛИТЫ =================
def stable_params(params: dict | None) -> dict:
    if params is None:
        return {}
    return {str(k): params[k] for k in sorted(params.keys())}


def params_hash(params: dict | None) -> str:
    normalized = json.dumps(stable_params(params), ensure_ascii=False, sort_keys=True)
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()[:12]


def get_cache_path(endpoint: str, params: dict | None) -> Path:
    parts = endpoint.strip("/").split("/")

    if len(parts) == 3 and parts[0] == "players" and parts[2] == "matches":
        player_id = parts[1]
        return PLAYERS_CACHE_DIR / f"{player_id}_matches_{params_hash(params)}.json"

    if len(parts) == 2 and parts[0] == "matches":
        return MATCHES_CACHE_DIR / f"{parts[1]}.json"

    safe_name = endpoint.strip("/").replace("/", "_")
    return CACHE_DIR / f"{safe_name}_{params_hash(params)}.json"


def api_call(endpoint: str, params: dict | None = None, force: bool = False):
    url = f"{API_BASE}{endpoint}"
    cache_path = get_cache_path(endpoint, params)

    if cache_path.exists() and not force:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    if CACHE_ONLY:
        return None

    if requests is None:
        raise RuntimeError(
            "Пакет requests не установлен, а нужного ответа нет в кэше. "
            "Установи requests или отключи refresh-флаги."
        )

    call_params = {} if params is None else dict(params)
    if API_KEY:
        call_params["api_key"] = API_KEY

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
        "Accept-Encoding": "gzip, deflate",
        "Connection": "keep-alive",
    }

    max_retries = REQUEST_MAX_RETRIES
    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=call_params, headers=headers, timeout=20)

            if response.status_code == 200:
                data = response.json()
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
                time.sleep(REQUEST_SLEEP)
                return data

            if response.status_code in RETRYABLE_HTTP_STATUSES:
                wait = REQUEST_RETRY_BASE_SECONDS * (1.5 ** attempt)
                wait = min(wait, 60.0)
                print(f"[HTTP {response.status_code}] временная ошибка, ждём {wait:.1f} сек...")
                time.sleep(wait)
                continue

            print(f"[HTTP {response.status_code}] {endpoint} | params={call_params}")
            return None

        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.SSLError,
            requests.exceptions.RequestException,
            ConnectionResetError,
        ) as exc:
            if attempt == max_retries - 1:
                print(f"Не удалось после {max_retries} попыток: {exc}")
                return None
            wait = REQUEST_RETRY_BASE_SECONDS * (1.5 ** attempt)
            wait = min(wait, 60.0)
            print(f"Ошибка сети ({attempt + 1}/{max_retries}), ждём {wait:.1f} сек...")
            time.sleep(wait)

    return None


def api_post(endpoint: str, params: dict | None = None):
    url = f"{API_BASE}{endpoint}"

    if CACHE_ONLY:
        return None

    if requests is None:
        raise RuntimeError("Пакет requests не установлен.")

    call_params = {} if params is None else dict(params)
    if API_KEY:
        call_params["api_key"] = API_KEY

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
        "Accept-Encoding": "gzip, deflate",
        "Connection": "keep-alive",
    }

    max_retries = REQUEST_MAX_RETRIES
    for attempt in range(max_retries):
        try:
            response = requests.post(url, params=call_params, headers=headers, timeout=20)
            if response.status_code == 200:
                return response.json()

            if response.status_code in RETRYABLE_HTTP_STATUSES:
                wait = REQUEST_RETRY_BASE_SECONDS * (1.5 ** attempt)
                wait = min(wait, 60.0)
                print(f"[HTTP {response.status_code}] временная ошибка POST, ждём {wait:.1f} сек...")
                time.sleep(wait)
                continue

            print(f"[HTTP {response.status_code}] POST {endpoint} | params={call_params}")
            return None
        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.SSLError,
            requests.exceptions.RequestException,
            ConnectionResetError,
        ) as exc:
            if attempt == max_retries - 1:
                print(f"Не удалось POST после {max_retries} попыток: {exc}")
                return None
            wait = REQUEST_RETRY_BASE_SECONDS * (1.5 ** attempt)
            wait = min(wait, 60.0)
            print(f"Ошибка сети POST ({attempt + 1}/{max_retries}), ждём {wait:.1f} сек...")
            time.sleep(wait)

    return None


def require_data(value, message: str):
    if value is None:
        raise RuntimeError(message)
    return value


def merge_match_lists(*match_lists: list[dict]) -> list[dict]:
    by_match_id: dict[int, dict] = {}
    for match_list in match_lists:
        for match in match_list:
            match_id = int(match["match_id"])
            existing = by_match_id.get(match_id)
            if existing is None:
                by_match_id[match_id] = match
                continue
            existing_time = int(existing.get("start_time", 0) or 0)
            current_time = int(match.get("start_time", 0) or 0)
            if current_time > existing_time:
                by_match_id[match_id] = match

    return sorted(
        by_match_id.values(),
        key=lambda item: (int(item.get("start_time", 0) or 0), int(item["match_id"])),
        reverse=True,
    )


def trigger_player_refresh(account_id: int) -> None:
    print("  триггерим OpenDota refresh игрока...")
    response = api_post(f"/players/{account_id}/refresh", params=None)
    if response is None and STRICT_FETCH:
        raise RuntimeError(f"Не удалось запустить refresh для account_id={account_id}.")
    if response is not None:
        print(f"  refresh response: {response}")
    if PLAYER_REFRESH_WAIT_SECONDS > 0:
        print(f"  ждём {PLAYER_REFRESH_WAIT_SECONDS:.0f} сек после refresh...")
        time.sleep(PLAYER_REFRESH_WAIT_SECONDS)


def dedupe_matches(matches: list[dict]) -> list[dict]:
    deduped = []
    seen = set()
    for match in matches:
        match_id = match["match_id"]
        if match_id not in seen:
            deduped.append(match)
            seen.add(match_id)
    return deduped


def player_won(match_row: dict) -> bool:
    is_radiant = match_row["player_slot"] < 128
    return (is_radiant and match_row["radiant_win"]) or ((not is_radiant) and (not match_row["radiant_win"]))


def compute_user_win(match_row: dict) -> int:
    return int(((match_row["player_slot"] < 128) == match_row["radiant_win"]))


def is_radiant_player(player: dict) -> bool:
    if "isRadiant" in player:
        return bool(player["isRadiant"])
    return int(player.get("player_slot", 128)) < 128


def compute_match_kda(match_row: dict) -> float:
    kills = to_number(match_row.get("kills"))
    deaths = max(1.0, to_number(match_row.get("deaths"), default=0.0))
    assists = to_number(match_row.get("assists"))
    return float((kills + assists) / deaths)


def mean_or_nan(values) -> float:
    if not values:
        return np.nan
    return float(np.mean(values))


def proportion_or_nan(successes: int, total: int) -> float:
    if total <= 0:
        return np.nan
    return float(successes / total)


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    phat = successes / n
    denom = 1 + (z ** 2) / n
    center = (phat + (z ** 2) / (2 * n)) / denom
    margin = z * math.sqrt((phat * (1 - phat) / n) + (z ** 2) / (4 * n * n)) / denom
    return center - margin, center + margin


def bootstrap_ci(values, n_boot: int = BOOTSTRAP_SAMPLES, seed: int = 42) -> tuple[float, float]:
    arr = pd.Series(values).dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means[i] = float(np.mean(sample))
    return float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))


def bucket_streak(streak: int) -> str:
    if streak <= -MAX_STREAK_CLIP:
        return f"<={-MAX_STREAK_CLIP}"
    if streak >= MAX_STREAK_CLIP:
        return f">={MAX_STREAK_CLIP}"
    return str(int(streak))


def streak_side_for_threshold(streak: int, threshold: int = 1) -> str:
    if streak <= -threshold:
        return "loss_streak"
    if streak >= threshold:
        return "win_streak"
    return "neutral"


def average_rank_bucket(rank_value) -> str:
    if pd.isna(rank_value):
        return "na"
    low = int(((float(rank_value) - 1) // 5) * 5 + 1)
    high = low + 4
    return f"{low}-{high}"


def hour_bucket(ts: int) -> str:
    hour = pd.to_datetime(ts, unit="s").hour
    low = (hour // 6) * 6
    high = low + 5
    return f"{low:02d}-{high:02d}"


def clipped_streak(streak: int) -> int:
    return int(max(-MAX_STREAK_CLIP, min(MAX_STREAK_CLIP, streak)))


def format_test_result(name: str, result) -> str:
    diff, n_a, n_b, p_value = result
    if np.isnan(diff):
        return f"{name}: недостаточно данных"
    return f"{name}: diff={diff:.4f} | n={n_a} vs {n_b} | p={p_value:.4f}"


def to_number(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def lane_role_code(player: dict):
    value = player.get("lane_role")
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def core_score(player: dict) -> float:
    return (
        to_number(player.get("gold_per_min"))
        + 0.6 * to_number(player.get("xp_per_min"))
        + 1.2 * to_number(player.get("last_hits"))
        + 0.03 * to_number(player.get("hero_damage"))
    )


def support_score(player: dict) -> float:
    return (
        4.0 * to_number(player.get("obs_placed"))
        + 3.0 * to_number(player.get("sen_placed"))
        + 2.0 * to_number(player.get("assists"))
        - 0.2 * to_number(player.get("last_hits"))
        - 0.02 * to_number(player.get("gold_per_min"))
    )


def classify_team_positions(team_players: list[dict]) -> dict[int, str]:
    assignments = {}
    remaining = list(team_players)

    def take_best(candidates: list[dict], role_name: str):
        if not candidates:
            return
        chosen = max(candidates, key=core_score)
        assignments[id(chosen)] = role_name
        remaining.remove(chosen)

    safe_lane = [player for player in remaining if lane_role_code(player) == 1 and not player.get("is_roaming")]
    mid_lane = [player for player in remaining if lane_role_code(player) == 2 and not player.get("is_roaming")]
    off_lane = [player for player in remaining if lane_role_code(player) == 3 and not player.get("is_roaming")]
    roamers = [player for player in remaining if bool(player.get("is_roaming"))]

    take_best(mid_lane, "pos2")
    take_best(safe_lane, "pos1")
    take_best(off_lane, "pos3")

    if roamers:
        roamer = max(roamers, key=support_score)
        assignments[id(roamer)] = "pos4"
        remaining.remove(roamer)

    if "pos5" not in assignments.values() and remaining:
        pos5 = max(remaining, key=lambda player: (support_score(player), -core_score(player)))
        assignments[id(pos5)] = "pos5"
        remaining.remove(pos5)

    if "pos4" not in assignments.values() and remaining:
        pos4 = max(remaining, key=lambda player: (support_score(player), core_score(player)))
        assignments[id(pos4)] = "pos4"
        remaining.remove(pos4)

    missing_core_roles = [role for role in ("pos1", "pos2", "pos3") if role not in assignments.values()]
    for role_name in missing_core_roles:
        if not remaining:
            break
        chosen = max(remaining, key=core_score)
        assignments[id(chosen)] = role_name
        remaining.remove(chosen)

    for role_name in ("pos4", "pos5"):
        if role_name in assignments.values():
            continue
        if not remaining:
            break
        if role_name == "pos4":
            chosen = max(remaining, key=lambda player: (support_score(player), core_score(player)))
        else:
            chosen = max(remaining, key=lambda player: (support_score(player), -core_score(player)))
        assignments[id(chosen)] = role_name
        remaining.remove(chosen)

    fallback_roles = ["pos1", "pos2", "pos3", "pos4", "pos5"]
    unused_roles = [role for role in fallback_roles if role not in assignments.values()]
    for player, role_name in zip(sorted(remaining, key=core_score, reverse=True), unused_roles):
        assignments[id(player)] = role_name

    return assignments


def classify_match_roles(players: list[dict]) -> dict[int, str]:
    role_map = {}
    for is_radiant in (True, False):
        team_players = [
            player
            for player in players
            if player.get("account_id") not in (None, 0) and is_radiant_player(player) == is_radiant
        ]
        if len(team_players) != 5:
            continue

        assignments = classify_team_positions(team_players)
        for player in team_players:
            account_id = player.get("account_id")
            role_name = assignments.get(id(player))
            if account_id not in (None, 0) and role_name is not None:
                role_map[int(account_id)] = role_name
    return role_map


def classify_player_position(players: list[dict], account_id: int):
    return classify_match_roles(players).get(account_id)


def stratified_permutation_test_mean_diff(
    values,
    labels,
    strata,
    group_a: str,
    group_b: str,
    n_perm: int = STRATIFIED_PERMUTATIONS,
    seed: int = 42,
):
    tmp = pd.DataFrame({"value": values, "label": labels, "stratum": strata}).dropna()
    tmp = tmp[tmp["label"].isin({group_a, group_b})].reset_index(drop=True)

    a = tmp[tmp["label"] == group_a]["value"].to_numpy(dtype=float)
    b = tmp[tmp["label"] == group_b]["value"].to_numpy(dtype=float)
    if len(a) < 5 or len(b) < 5:
        return np.nan, len(a), len(b), np.nan

    values_arr = tmp["value"].to_numpy(dtype=float)
    labels_arr = tmp["label"].to_numpy(dtype=object)
    observed = float(np.mean(a) - np.mean(b))

    groups = []
    for _, group in tmp.groupby("stratum", sort=False):
        idxs = group.index.to_numpy()
        groups.append(idxs)

    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm_labels = labels_arr.copy()
        for idxs in groups:
            current = perm_labels[idxs]
            if len(set(current)) < 2:
                continue
            perm_labels[idxs] = rng.permutation(current)

        perm_a = values_arr[perm_labels == group_a]
        perm_b = values_arr[perm_labels == group_b]
        diff = float(np.mean(perm_a) - np.mean(perm_b))
        if abs(diff) >= abs(observed):
            count += 1

    p_value = (count + 1) / (n_perm + 1)
    return observed, len(a), len(b), p_value


def fit_logistic_regression(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "user_win",
        "pre_match_streak",
        "team_pre_wr_gap",
        "team_pre_kda_gap",
        "average_rank",
        "user_prev_same_role_share",
        "user_is_role_novice",
        "user_role",
    ]
    model_df = df[cols].dropna().copy()
    if len(model_df) < 40:
        return pd.DataFrame()

    model_df["streak_clipped"] = model_df["pre_match_streak"].apply(clipped_streak)

    features = pd.DataFrame(
        {
            "streak_clipped": model_df["streak_clipped"],
            "team_pre_wr_gap": model_df["team_pre_wr_gap"],
            "team_pre_kda_gap": model_df["team_pre_kda_gap"],
            "average_rank": model_df["average_rank"],
            "user_prev_same_role_share": model_df["user_prev_same_role_share"],
            "user_is_role_novice": model_df["user_is_role_novice"],
        }
    ).astype(float)

    role_dummies = pd.get_dummies(model_df["user_role"], prefix="role", dtype=float)
    role_dummies = role_dummies.drop(columns=["role_pos5"], errors="ignore")
    if not role_dummies.empty:
        features = pd.concat([features, role_dummies], axis=1)

    for col in features.columns:
        std = float(features[col].std(ddof=0))
        if std > 0:
            features[col] = (features[col] - float(features[col].mean())) / std
        else:
            features[col] = 0.0

    x = np.column_stack([np.ones(len(features)), features.to_numpy(dtype=float)])
    y = model_df["user_win"].to_numpy(dtype=float)
    names = ["intercept", *features.columns.tolist()]

    beta = np.zeros(x.shape[1], dtype=float)
    ridge = 1e-6

    try:
        for _ in range(100):
            eta = np.clip(x @ beta, -20, 20)
            p = 1.0 / (1.0 + np.exp(-eta))
            w = np.clip(p * (1.0 - p), 1e-6, None)
            gradient = x.T @ (y - p) - ridge * beta
            hessian = (x.T * w) @ x + ridge * np.eye(x.shape[1])
            step = np.linalg.solve(hessian, gradient)
            beta += step
            if np.max(np.abs(step)) < 1e-8:
                break

        eta = np.clip(x @ beta, -20, 20)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1.0 - p), 1e-6, None)
        hessian = (x.T * w) @ x + ridge * np.eye(x.shape[1])
        cov = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        return pd.DataFrame()

    se = np.sqrt(np.diag(cov))
    z_scores = beta / se
    p_values = 2.0 * (1.0 - (0.5 * (1.0 + np.vectorize(math.erf)(np.abs(z_scores) / math.sqrt(2)))))

    result = pd.DataFrame(
        {
            "feature": names,
            "coef": beta,
            "odds_ratio": np.exp(beta),
            "std_err": se,
            "z_score": z_scores,
            "p_value": p_values,
        }
    )
    return result


# ================= 1. ЗАГРУЗКА МАТЧЕЙ =================
def load_player_ranked_match_feed(
    account_id: int,
    extra_params: dict | None = None,
    force: bool = False,
    log_prefix: str = "feed",
) -> list[dict]:
    matches = []
    offset = 0

    while True:
        params = {
            "limit": 100,
            "offset": offset,
            "lobby_type": 7,
        }
        if INCLUDE_SIGNIFICANT_ONLY:
            params["significant"] = 1
        if extra_params:
            params.update(extra_params)

        page = api_call(
            f"/players/{account_id}/matches",
            params=params,
            force=force,
        )
        if page is None:
            if STRICT_FETCH:
                raise RuntimeError(
                    f"Не удалось загрузить страницу {log_prefix} account_id={account_id} offset={offset} params={params}."
                )
            break
        if len(page) == 0:
            break

        matches.extend(page)
        offset += 100

        if len(page) < 100:
            break

    return dedupe_matches(matches)


def gather_user_ranked_matches(account_id: int, num_matches: int, force: bool) -> list[dict]:
    base_matches = load_player_ranked_match_feed(
        account_id=account_id,
        extra_params=None,
        force=force,
        log_prefix="base ranked feed",
    )
    print(f"  базовый feed дал {len(base_matches)} матчей")

    combined_matches = merge_match_lists(base_matches)
    if len(combined_matches) >= num_matches or not PLAYER_FULL_HISTORY_ENABLED:
        return combined_matches[:num_matches]

    print("  базового feed недостаточно, переходим к fullhistory hero-by-hero...")
    hero_search_space = prioritized_hero_search_space(base_matches)

    for i, hero_id in enumerate(hero_search_space, start=1):
        hero_matches = load_player_ranked_match_feed(
            account_id=account_id,
            extra_params={"hero_id": hero_id},
            force=force,
            log_prefix=f"hero_id={hero_id}",
        )
        if hero_matches:
            combined_matches = merge_match_lists(combined_matches, hero_matches)

        if i == 1 or i % 10 == 0 or i == len(hero_search_space):
            print(f"  heroes {i}/{len(hero_search_space)} -> уникальных ranked матчей: {len(combined_matches)}")

        if len(combined_matches) >= num_matches:
            break

    return combined_matches[:num_matches]


def prioritized_hero_search_space(seed_matches: list[dict]) -> list[int]:
    seen = []
    used = set()

    for match in seed_matches:
        hero_id = match.get("hero_id")
        if hero_id is None:
            continue
        try:
            hero_int = int(hero_id)
        except (TypeError, ValueError):
            continue
        if hero_int <= 0 or hero_int in used:
            continue
        used.add(hero_int)
        seen.append(hero_int)

    for hero_id in range(PLAYER_FULL_HISTORY_HERO_MIN_ID, PLAYER_FULL_HISTORY_HERO_MAX_ID + 1):
        if hero_id not in used:
            seen.append(hero_id)

    return seen


def load_user_ranked_matches(account_id: int, num_matches: int) -> list[dict]:
    print("Скачиваем ranked-матчи игрока...")
    final_matches = gather_user_ranked_matches(
        account_id=account_id,
        num_matches=num_matches,
        force=False,
    )
    print(f"После cache-first fullhistory: {len(final_matches)} матчей")

    if len(final_matches) < MIN_USER_MATCHES_REQUIRED and (TRIGGER_PLAYER_REFRESH or REFRESH_USER_MATCHES):
        if TRIGGER_PLAYER_REFRESH:
            trigger_player_refresh(account_id)
        print("  кэша недостаточно, обновляем ranked feeds из сети...")
        final_matches = gather_user_ranked_matches(
            account_id=account_id,
            num_matches=num_matches,
            force=True,
        )
    elif TRIGGER_PLAYER_REFRESH or REFRESH_USER_MATCHES:
        print("  кэш ranked-матчей уже достаточен, refresh не нужен")

    print(f"После fullhistory-дедупликации: {len(final_matches)} матчей")
    print(
        f"  запросили {num_matches}, OpenDota реально дала {len(final_matches)}, "
        f"минимальный порог {MIN_USER_MATCHES_REQUIRED}"
    )
    if STRICT_FETCH and len(final_matches) < MIN_USER_MATCHES_REQUIRED:
        raise RuntimeError(
            f"Даже после hero-by-hero fullhistory OpenDota вернула только {len(final_matches)} ranked-матчей, "
            f"что ниже минимального порога {MIN_USER_MATCHES_REQUIRED}. "
            "Скрипт остановлен, чтобы не считать по слишком маленькой выборке."
        )
    return final_matches


# ================= 2. ДЕТАЛИ МАТЧЕЙ =================
def load_match_contexts(match_ids: list[int], account_id: int) -> dict[int, dict]:
    print("\nСкачиваем детали матчей и раскладываем игроков по сторонам...")
    contexts = {}

    for i, match_id in enumerate(match_ids, start=1):
        if i % 50 == 0 or i == 1 or i == len(match_ids):
            print(f"  матч {i}/{len(match_ids)}")

        match = api_call(f"/matches/{match_id}", params=None, force=False)
        if match is None and REFRESH_MATCH_DETAILS:
            match = api_call(f"/matches/{match_id}", params=None, force=True)
        if match is None and STRICT_FETCH:
            raise RuntimeError(f"Не удалось загрузить детали матча match_id={match_id}.")
        if not match or "players" not in match:
            continue

        players = match["players"]
        role_map = classify_match_roles(players)
        your_player = next((p for p in players if p.get("account_id") == account_id), None)
        if not your_player:
            continue

        your_is_radiant = your_player["player_slot"] < 128
        allies = []
        enemies = []
        anonymous_players = 0

        for player in players:
            acc_id = player.get("account_id")
            if acc_id in (None, 0):
                anonymous_players += 1
                continue
            if acc_id == account_id:
                continue

            slot = player["player_slot"]
            same_team = (slot < 128) == your_is_radiant
            participant = {
                "account_id": int(acc_id),
                "hero_id": player.get("hero_id"),
                "current_role": role_map.get(int(acc_id)),
                "is_radiant": bool(slot < 128),
            }
            if same_team:
                allies.append(participant)
            else:
                enemies.append(participant)

        contexts[match_id] = {
            "patch": match.get("patch"),
            "human_players": match.get("human_players"),
            "anonymous_players": anonymous_players,
            "allies": [participant["account_id"] for participant in allies],
            "enemies": [participant["account_id"] for participant in enemies],
            "ally_players": allies,
            "enemy_players": enemies,
            "user_role": role_map.get(account_id),
        }

    return contexts


def build_raw_dataframe(user_matches: list[dict], contexts: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for match in user_matches:
        context = contexts.get(match["match_id"], {})
        rows.append(
            {
                "match_id": match["match_id"],
                "start_time": match["start_time"],
                "date": pd.to_datetime(match["start_time"], unit="s"),
                "user_win": compute_user_win(match),
                "party_size": match.get("party_size"),
                "average_rank": match.get("average_rank"),
                "hero_id": match.get("hero_id"),
                "lobby_type": match.get("lobby_type"),
                "patch": context.get("patch"),
                "user_role": context.get("user_role"),
                "human_players": context.get("human_players"),
                "anonymous_players": context.get("anonymous_players"),
                "known_allies": len(context.get("allies", [])),
                "known_enemies": len(context.get("enemies", [])),
            }
        )
    return pd.DataFrame(rows).sort_values("start_time").reset_index(drop=True)


def apply_scope_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    scoped = df.copy()
    diagnostics = {"selected_patch": None}

    print("\nОграничиваем анализ сопоставимыми матчами...")
    print(f"  стартовая выборка: {len(scoped)}")

    scoped = scoped[scoped["patch"].notna()].copy()
    print(f"  после требования patch: {len(scoped)}")

    if SOLO_ONLY:
        scoped = scoped[scoped["party_size"] == 1].copy()
        print(f"  после фильтра solo only: {len(scoped)}")

    if REQUIRE_FULL_HUMAN_LOBBY:
        scoped = scoped[scoped["human_players"] == 10].copy()
        print(f"  после фильтра human_players == 10: {len(scoped)}")

    scoped = scoped[scoped["user_role"].notna()].copy()
    print(f"  после требования user_role: {len(scoped)}")

    if PATCH_FILTER_MODE == "most_common" and len(scoped) > 0:
        patch_counts = scoped["patch"].value_counts()
        top_patch = patch_counts.index[0]
        top_count = int(patch_counts.iloc[0])
        if top_count >= MIN_MATCHES_ON_PATCH:
            scoped = scoped[scoped["patch"] == top_patch].copy()
            diagnostics["selected_patch"] = str(top_patch)
            print(f"  оставляем один патч: {top_patch} ({top_count} матчей)")
        else:
            print("  один патч не доминирует, оставляем все патчи")

    scoped = scoped.reset_index(drop=True)
    return scoped, diagnostics


def apply_recent_comparable_filters(df: pd.DataFrame) -> pd.DataFrame:
    recent = df.copy()

    recent = recent[recent["patch"].notna()].copy()
    if SOLO_ONLY:
        recent = recent[recent["party_size"] == 1].copy()
    if REQUIRE_FULL_HUMAN_LOBBY:
        recent = recent[recent["human_players"] == 10].copy()
    recent = recent[recent["user_role"].notna()].copy()

    return recent.sort_values("start_time").reset_index(drop=True)


def recompute_pre_match_streak(df: pd.DataFrame) -> pd.DataFrame:
    scoped = df.sort_values("start_time").reset_index(drop=True).copy()
    streaks = []
    current_streak = 0

    for _, row in scoped.iterrows():
        streaks.append(current_streak)
        if row["user_win"] == 1:
            current_streak = current_streak + 1 if current_streak >= 0 else 1
        else:
            current_streak = current_streak - 1 if current_streak <= 0 else -1

    scoped["pre_match_streak"] = streaks
    return scoped


def role_familiarity_bucket(prev_same_role_matches: int, prev_same_role_share: float) -> str:
    if prev_same_role_matches <= ROLE_NOVICE_MAX_PREV_MATCHES:
        return "novice"
    if prev_same_role_matches >= ROLE_MAIN_MIN_PREV_MATCHES and prev_same_role_share >= ROLE_MAIN_MIN_SHARE:
        return "main_role"
    return "off_role"


def add_user_role_familiarity(df: pd.DataFrame) -> pd.DataFrame:
    scoped = df.sort_values("start_time").reset_index(drop=True).copy()
    previous_roles = []

    prev_same_role_counts = []
    prev_same_role_shares = []
    dominant_roles = []
    is_main_role_flags = []
    is_novice_role_flags = []
    familiarity_buckets = []

    for _, row in scoped.iterrows():
        role = row["user_role"]
        role_window = previous_roles[-ROLE_HISTORY_WINDOW:]
        role_count = sum(1 for prev_role in role_window if prev_role == role)
        role_share = role_count / len(role_window) if role_window else np.nan

        counts = pd.Series(role_window).value_counts() if role_window else pd.Series(dtype=int)
        dominant_role = counts.index[0] if len(counts) > 0 else None
        is_main_role = bool(
            dominant_role == role
            and role_count >= ROLE_MAIN_MIN_PREV_MATCHES
            and (role_share if not np.isnan(role_share) else 0.0) >= ROLE_MAIN_MIN_SHARE
        )
        is_novice_role = role_count <= ROLE_NOVICE_MAX_PREV_MATCHES
        familiarity = role_familiarity_bucket(role_count, 0.0 if np.isnan(role_share) else float(role_share))

        prev_same_role_counts.append(int(role_count))
        prev_same_role_shares.append(float(role_share) if not np.isnan(role_share) else np.nan)
        dominant_roles.append(dominant_role)
        is_main_role_flags.append(int(is_main_role))
        is_novice_role_flags.append(int(is_novice_role))
        familiarity_buckets.append(familiarity)

        previous_roles.append(role)

    scoped["user_prev_same_role_matches"] = prev_same_role_counts
    scoped["user_prev_same_role_share"] = prev_same_role_shares
    scoped["user_prev_dominant_role"] = dominant_roles
    scoped["user_is_main_role"] = is_main_role_flags
    scoped["user_is_role_novice"] = is_novice_role_flags
    scoped["user_role_familiarity"] = familiarity_buckets
    return scoped


# ================= 3. ИСТОРИЯ ИГРОКОВ =================
def load_player_histories(player_ids: set[int], min_start_time: int) -> tuple[dict[int, dict], list[int]]:
    print("\nСкачиваем ranked-историю игроков с пагинацией...")
    histories = {}
    incomplete_coverage = []

    total = len(player_ids)
    for i, player_id in enumerate(sorted(player_ids), start=1):
        if i % 50 == 0 or i == 1 or i == total:
            print(f"  игрок {i}/{total}")

        player_matches = []
        coverage_complete = False
        page_idx = 0
        while True:
            if TEAM_HISTORY_MAX_PAGES > 0 and page_idx >= TEAM_HISTORY_MAX_PAGES:
                break
            params = {
                "limit": TEAM_HISTORY_PAGE_SIZE,
                "offset": page_idx * TEAM_HISTORY_PAGE_SIZE,
                "lobby_type": 7,
            }
            if INCLUDE_SIGNIFICANT_ONLY:
                params["significant"] = 1
            page = api_call(
                f"/players/{player_id}/matches",
                params=params,
                force=False,
            )
            if page is None and REFRESH_PLAYER_HISTORIES:
                page = api_call(
                    f"/players/{player_id}/matches",
                    params=params,
                    force=True,
                )
            if page is None:
                if STRICT_FETCH:
                    raise RuntimeError(
                        f"Не удалось загрузить историю игрока player_id={player_id} page={page_idx}."
                    )
                break
            if len(page) == 0:
                coverage_complete = True
                break

            player_matches.extend(page)
            oldest_loaded = min(match["start_time"] for match in page)

            if oldest_loaded < min_start_time or len(page) < TEAM_HISTORY_PAGE_SIZE:
                coverage_complete = True
                break
            page_idx += 1

        if player_matches:
            player_matches = dedupe_matches(player_matches)
            ordered = sorted(player_matches, key=lambda item: item["start_time"])
            histories[player_id] = {
                "matches": ordered,
                "start_times": [item["start_time"] for item in ordered],
            }

        if not coverage_complete:
            incomplete_coverage.append(player_id)

    if STRICT_FETCH and incomplete_coverage:
        sample = ", ".join(str(player_id) for player_id in incomplete_coverage[:10])
        raise RuntimeError(
            "Не удалось дотянуть историю игроков до нужной глубины. "
            f"Неполное покрытие у {len(incomplete_coverage)} игроков; примеры: {sample}"
        )

    return histories, incomplete_coverage


def recent_stats_before(history_bundle: dict | None, before_time: int, windows: tuple[int, ...]) -> dict[int, dict]:
    stats = {window: {"winrate": np.nan, "kda": np.nan, "count": 0} for window in windows}
    if not history_bundle:
        return stats

    start_times = history_bundle["start_times"]
    matches = history_bundle["matches"]
    cutoff = bisect.bisect_left(start_times, before_time)

    for window in windows:
        if cutoff < window:
            continue
        prev_matches = matches[cutoff - window:cutoff]
        wins = sum(1 for match in prev_matches if player_won(match))
        kdas = []
        for match in prev_matches:
            kills = match.get("kills", 0)
            deaths = match.get("deaths", 0) or 1
            assists = match.get("assists", 0)
            kdas.append((kills + assists) / deaths)

        stats[window] = {
            "winrate": wins / window,
            "kda": float(np.mean(kdas)),
            "count": window,
        }

    return stats


def resolve_match_role_map(match_id: int, role_map_cache: dict[int, dict[int, str]]) -> dict[int, str]:
    cached = role_map_cache.get(match_id)
    if cached is not None:
        return cached

    cache_path = get_cache_path(f"/matches/{match_id}", params=None)
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            match = json.load(f)
        if "players" not in match:
            role_map_cache[match_id] = {}
            return role_map_cache[match_id]

        role_map_cache[match_id] = classify_match_roles(match["players"])
        return role_map_cache[match_id]

    if not ALLOW_ROLE_DETAILS_FETCH:
        role_map_cache[match_id] = {}
        return role_map_cache[match_id]

    match = api_call(f"/matches/{match_id}", params=None, force=False)
    if match is None and REFRESH_MATCH_DETAILS:
        match = api_call(f"/matches/{match_id}", params=None, force=True)
    if not match or "players" not in match:
        role_map_cache[match_id] = {}
        return role_map_cache[match_id]

    role_map_cache[match_id] = classify_match_roles(match["players"])
    return role_map_cache[match_id]


def collect_required_role_match_ids(
    recent_df: pd.DataFrame,
    contexts: dict[int, dict],
    player_histories: dict[int, dict],
) -> set[int]:
    required_match_ids: set[int] = set()

    for _, row in recent_df.iterrows():
        start_time = int(row["start_time"])
        match_id = int(row["match_id"])
        context = contexts.get(match_id, {})

        requested_sides = ("ally", "enemy")
        if ANALYSIS_MODE == "offrole_only" and OFFROLE_SUMMARY_SIDE in {"ally", "enemy"}:
            requested_sides = (OFFROLE_SUMMARY_SIDE,)

        for side_name in requested_sides:
            key = "ally_players" if side_name == "ally" else "enemy_players"
            for participant in context.get(key, []):
                player_id = int(participant["account_id"])
                history_bundle = player_histories.get(player_id)
                if not history_bundle:
                    continue
                start_times = history_bundle["start_times"]
                matches = history_bundle["matches"]
                cutoff = bisect.bisect_left(start_times, start_time)
                previous_matches = matches[:cutoff]
                for match in previous_matches[-ROLE_DETAIL_LOOKBACK_MATCHES:]:
                    required_match_ids.add(int(match["match_id"]))

    return required_match_ids


def preload_required_role_match_details(required_match_ids: set[int]) -> dict[int, dict[int, str]]:
    if not required_match_ids:
        return {}

    print("\nПредзагружаем match details для историй ролей...")
    role_map_cache: dict[int, dict[int, str]] = {}
    missing_match_ids: list[int] = []

    for i, match_id in enumerate(sorted(required_match_ids), start=1):
        if i % 250 == 0 or i == 1 or i == len(required_match_ids):
            print(f"  role-match {i}/{len(required_match_ids)}")

        role_map = resolve_match_role_map(match_id, role_map_cache)
        if not role_map:
            missing_match_ids.append(match_id)

    loaded_match_count = len(required_match_ids) - len(missing_match_ids)
    if missing_match_ids:
        sample = ", ".join(str(match_id) for match_id in missing_match_ids[:10])
        print(
            "  предупреждение: не все historical role-match details доступны. "
            f"Загружено {loaded_match_count}/{len(required_match_ids)}, "
            f"отсутствуют {len(missing_match_ids)}; примеры: {sample}"
        )
        if STRICT_FETCH and loaded_match_count == 0:
            raise RuntimeError(
                "Не удалось загрузить ни одного match detail для role-history. "
                f"Примеры отсутствующих матчей: {sample}"
            )

    return role_map_cache


def compute_player_history_features(
    player_id: int,
    history_bundle: dict | None,
    before_time: int,
    current_hero_id,
    current_role,
    role_map_cache: dict[int, dict[int, str]],
) -> dict:
    features = {
        "history_matches_before": 0,
        "recent_matches_count": 0,
        "recent_winrate": np.nan,
        "recent_kda": np.nan,
        "recent_avg_deaths": np.nan,
        "recent_avg_assists": np.nan,
        "recent_avg_kills": np.nan,
        "recent_assist_share": np.nan,
        "games_last_30d": 0,
        "winrate_last_30d": np.nan,
        "kda_last_30d": np.nan,
        "abandons_before": 0,
        "abandon_rate_before": np.nan,
        "abandons_last_30d": 0,
        "abandon_rate_last_30d": np.nan,
        "hero_matches_before": 0,
        "hero_winrate_before": np.nan,
        "hero_matches_last_30d": 0,
        "hero_winrate_last_30d": np.nan,
        "resolved_role_history_matches": 0,
        "dominant_role_recent": None,
        "dominant_role_matches_recent": 0,
        "dominant_role_share_recent": np.nan,
        "current_role_matches_recent": 0,
        "current_role_share_recent": np.nan,
        "role_share_delta_recent": np.nan,
        "is_current_role_off_role": 0,
        "role_matches_recent": 0,
        "role_winrate_recent": np.nan,
        "teamplay_score_recent": np.nan,
        "anti_teamplay_score_recent": np.nan,
        "is_low_teamplay_player": 0,
    }
    if not history_bundle:
        return features

    start_times = history_bundle["start_times"]
    matches = history_bundle["matches"]
    cutoff = bisect.bisect_left(start_times, before_time)
    previous_matches = matches[:cutoff]
    if not previous_matches:
        return features

    recent_matches = previous_matches[-PLAYER_RECENT_WINDOW:]
    min_last_30d_time = before_time - THIRTY_DAYS_SECONDS
    matches_last_30d = [match for match in previous_matches if match["start_time"] >= min_last_30d_time]

    recent_wins = sum(1 for match in recent_matches if player_won(match))
    recent_kdas = [compute_match_kda(match) for match in recent_matches]
    recent_deaths = [to_number(match.get("deaths"), default=0.0) for match in recent_matches]
    recent_assists = [to_number(match.get("assists"), default=0.0) for match in recent_matches]
    recent_kills = [to_number(match.get("kills"), default=0.0) for match in recent_matches]
    last_30d_wins = sum(1 for match in matches_last_30d if player_won(match))
    last_30d_kdas = [compute_match_kda(match) for match in matches_last_30d]

    abandons_before = sum(
        1 for match in previous_matches if int(match.get("leaver_status", 0) or 0) >= ABANDON_LEAVER_STATUS_THRESHOLD
    )
    abandons_last_30d = sum(
        1 for match in matches_last_30d if int(match.get("leaver_status", 0) or 0) >= ABANDON_LEAVER_STATUS_THRESHOLD
    )

    hero_matches = [match for match in previous_matches if match.get("hero_id") == current_hero_id]
    hero_matches_last_30d = [match for match in matches_last_30d if match.get("hero_id") == current_hero_id]
    hero_wins = sum(1 for match in hero_matches if player_won(match))
    hero_wins_last_30d = sum(1 for match in hero_matches_last_30d if player_won(match))

    role_matches_recent = []
    role_counts_recent: dict[str, int] = {}
    if current_role:
        role_history_sample = previous_matches[-ROLE_DETAIL_LOOKBACK_MATCHES:]
        for match in role_history_sample:
            role_map = resolve_match_role_map(int(match["match_id"]), role_map_cache)
            historical_role = role_map.get(player_id)
            if historical_role is None:
                continue
            role_counts_recent[historical_role] = role_counts_recent.get(historical_role, 0) + 1
            if historical_role == current_role:
                role_matches_recent.append(match)
    else:
        role_history_sample = previous_matches[-ROLE_DETAIL_LOOKBACK_MATCHES:]
        for match in role_history_sample:
            role_map = resolve_match_role_map(int(match["match_id"]), role_map_cache)
            historical_role = role_map.get(player_id)
            if historical_role is None:
                continue
            role_counts_recent[historical_role] = role_counts_recent.get(historical_role, 0) + 1

    role_wins_recent = sum(1 for match in role_matches_recent if player_won(match))
    resolved_role_history_matches = int(sum(role_counts_recent.values()))
    dominant_role_recent = None
    dominant_role_matches_recent = 0
    dominant_role_share_recent = np.nan
    current_role_matches_recent = int(role_counts_recent.get(current_role, 0)) if current_role else 0
    current_role_share_recent = np.nan
    role_share_delta_recent = np.nan
    is_current_role_off_role = 0

    if role_counts_recent:
        dominant_role_recent, dominant_role_matches_recent = max(
            role_counts_recent.items(),
            key=lambda item: (item[1], item[0]),
        )
        dominant_role_share_recent = proportion_or_nan(dominant_role_matches_recent, resolved_role_history_matches)
        current_role_share_recent = proportion_or_nan(current_role_matches_recent, resolved_role_history_matches)
        if current_role and dominant_role_recent and current_role != dominant_role_recent:
            role_share_delta_recent = float((dominant_role_share_recent or 0.0) - (current_role_share_recent or 0.0))
            is_current_role_off_role = int(
                resolved_role_history_matches >= OFF_ROLE_MIN_RESOLVED_MATCHES
                and dominant_role_matches_recent >= ROLE_MAIN_MIN_PREV_MATCHES
                and not np.isnan(dominant_role_share_recent)
                and dominant_role_share_recent >= ROLE_MAIN_MIN_SHARE
            )

    recent_avg_deaths = mean_or_nan(recent_deaths)
    recent_avg_assists = mean_or_nan(recent_assists)
    recent_avg_kills = mean_or_nan(recent_kills)
    total_assists = float(sum(recent_assists))
    total_kills = float(sum(recent_kills))
    recent_assist_share = (
        float(total_assists / (total_assists + total_kills))
        if (total_assists + total_kills) > 0
        else np.nan
    )

    anti_teamplay_components = []
    if not np.isnan(recent_avg_deaths):
        anti_teamplay_components.append(clamp01((float(recent_avg_deaths) - 6.0) / 4.0))
    if not np.isnan(recent_avg_assists):
        anti_teamplay_components.append(clamp01((5.0 - float(recent_avg_assists)) / 5.0))
    if not np.isnan(recent_assist_share):
        anti_teamplay_components.append(clamp01((0.45 - float(recent_assist_share)) / 0.45))
    if len(recent_kdas) > 0:
        anti_teamplay_components.append(clamp01((2.0 - float(mean_or_nan(recent_kdas))) / 2.0))
    abandon_rate_component = proportion_or_nan(abandons_before, len(previous_matches))
    anti_teamplay_components.append(
        clamp01((0.0 if np.isnan(abandon_rate_component) else float(abandon_rate_component)) * 5.0)
    )

    anti_teamplay_score_recent = mean_or_nan(anti_teamplay_components)
    teamplay_score_recent = (
        float(1.0 - anti_teamplay_score_recent)
        if not np.isnan(anti_teamplay_score_recent)
        else np.nan
    )
    is_low_teamplay_player = int(
        len(recent_matches) >= TEAMPLAY_MIN_HISTORY_MATCHES
        and not np.isnan(anti_teamplay_score_recent)
        and anti_teamplay_score_recent >= 0.55
    )

    features.update(
        {
            "history_matches_before": len(previous_matches),
            "recent_matches_count": len(recent_matches),
            "recent_winrate": proportion_or_nan(recent_wins, len(recent_matches)),
            "recent_kda": mean_or_nan(recent_kdas),
            "recent_avg_deaths": recent_avg_deaths,
            "recent_avg_assists": recent_avg_assists,
            "recent_avg_kills": recent_avg_kills,
            "recent_assist_share": recent_assist_share,
            "games_last_30d": len(matches_last_30d),
            "winrate_last_30d": proportion_or_nan(last_30d_wins, len(matches_last_30d)),
            "kda_last_30d": mean_or_nan(last_30d_kdas),
            "abandons_before": abandons_before,
            "abandon_rate_before": proportion_or_nan(abandons_before, len(previous_matches)),
            "abandons_last_30d": abandons_last_30d,
            "abandon_rate_last_30d": proportion_or_nan(abandons_last_30d, len(matches_last_30d)),
            "hero_matches_before": len(hero_matches),
            "hero_winrate_before": proportion_or_nan(hero_wins, len(hero_matches)),
            "hero_matches_last_30d": len(hero_matches_last_30d),
            "hero_winrate_last_30d": proportion_or_nan(hero_wins_last_30d, len(hero_matches_last_30d)),
            "resolved_role_history_matches": resolved_role_history_matches,
            "dominant_role_recent": dominant_role_recent,
            "dominant_role_matches_recent": dominant_role_matches_recent,
            "dominant_role_share_recent": dominant_role_share_recent,
            "current_role_matches_recent": current_role_matches_recent,
            "current_role_share_recent": current_role_share_recent,
            "role_share_delta_recent": role_share_delta_recent,
            "is_current_role_off_role": is_current_role_off_role,
            "role_matches_recent": len(role_matches_recent),
            "role_winrate_recent": proportion_or_nan(role_wins_recent, len(role_matches_recent)),
            "teamplay_score_recent": teamplay_score_recent,
            "anti_teamplay_score_recent": anti_teamplay_score_recent,
            "is_low_teamplay_player": is_low_teamplay_player,
        }
    )
    return features


def build_lobby_player_feature_table(
    df: pd.DataFrame,
    contexts: dict[int, dict],
    player_histories: dict[int, dict],
    role_map_cache: dict[int, dict[int, str]] | None = None,
) -> pd.DataFrame:
    print("\nСобираем pre-match фичи по каждому союзнику и врагу...")
    if role_map_cache is None:
        role_map_cache = {}
    rows = []

    for i, row in df.iterrows():
        if (i + 1) % 100 == 0 or i == 0 or i == len(df) - 1:
            print(f"  матч {i + 1}/{len(df)}")

        match_id = int(row["match_id"])
        start_time = int(row["start_time"])
        context = contexts.get(match_id, {})

        for side_name, participants in (
            ("ally", context.get("ally_players", [])),
            ("enemy", context.get("enemy_players", [])),
        ):
            for participant in participants:
                account_id = int(participant["account_id"])
                feature_row = {
                    "match_id": match_id,
                    "start_time": start_time,
                    "side": side_name,
                    "account_id": account_id,
                    "current_hero_id": participant.get("hero_id"),
                    "current_role": participant.get("current_role"),
                }
                feature_row.update(
                    compute_player_history_features(
                        player_id=account_id,
                        history_bundle=player_histories.get(account_id),
                        before_time=start_time,
                        current_hero_id=participant.get("hero_id"),
                        current_role=participant.get("current_role"),
                        role_map_cache=role_map_cache,
                    )
                )
                rows.append(feature_row)

    return pd.DataFrame(rows)


def attach_lobby_feature_gaps(df: pd.DataFrame, player_features: pd.DataFrame) -> pd.DataFrame:
    if player_features.empty:
        return df.copy()

    metric_specs = {
        "recent_winrate": "mean",
        "recent_kda": "mean",
        "recent_avg_deaths": "mean",
        "recent_avg_assists": "mean",
        "recent_avg_kills": "mean",
        "recent_assist_share": "mean",
        "games_last_30d": "mean",
        "winrate_last_30d": "mean",
        "kda_last_30d": "mean",
        "abandon_rate_before": "mean",
        "abandon_rate_last_30d": "mean",
        "hero_matches_before": "mean",
        "hero_winrate_before": "mean",
        "hero_matches_last_30d": "mean",
        "hero_winrate_last_30d": "mean",
        "resolved_role_history_matches": "mean",
        "dominant_role_share_recent": "mean",
        "current_role_share_recent": "mean",
        "role_share_delta_recent": "mean",
        "is_current_role_off_role": "mean",
        "role_matches_recent": "mean",
        "role_winrate_recent": "mean",
        "teamplay_score_recent": "mean",
        "anti_teamplay_score_recent": "mean",
        "is_low_teamplay_player": "mean",
    }

    grouped = player_features.groupby(["match_id", "side"]).agg(metric_specs)
    grouped.columns = list(metric_specs.keys())
    grouped = grouped.reset_index()

    wide_frames = []
    for side_name in ("ally", "enemy"):
        side_df = grouped[grouped["side"] == side_name].drop(columns=["side"]).copy()
        rename_map = {metric: f"{side_name}_{metric}" for metric in metric_specs}
        side_df = side_df.rename(columns=rename_map)
        wide_frames.append(side_df)

    out = df.copy()
    for side_df in wide_frames:
        out = out.merge(side_df, on="match_id", how="left")

    for metric in metric_specs:
        out[f"team_{metric}_gap"] = out[f"ally_{metric}"] - out[f"enemy_{metric}"]

    return out


def build_feature_gap_summary(df: pd.DataFrame) -> pd.DataFrame:
    gap_metrics = {
        "team_recent_winrate_gap": "gap_recent_winrate",
        "team_recent_kda_gap": "gap_recent_kda",
        "team_recent_avg_deaths_gap": "gap_recent_avg_deaths",
        "team_recent_avg_assists_gap": "gap_recent_avg_assists",
        "team_recent_avg_kills_gap": "gap_recent_avg_kills",
        "team_recent_assist_share_gap": "gap_recent_assist_share",
        "team_games_last_30d_gap": "gap_games_last_30d",
        "team_winrate_last_30d_gap": "gap_winrate_last_30d",
        "team_kda_last_30d_gap": "gap_kda_last_30d",
        "team_abandon_rate_before_gap": "gap_abandon_rate_before",
        "team_abandon_rate_last_30d_gap": "gap_abandon_rate_last_30d",
        "team_hero_matches_before_gap": "gap_hero_matches_before",
        "team_hero_winrate_before_gap": "gap_hero_winrate_before",
        "team_hero_matches_last_30d_gap": "gap_hero_matches_last_30d",
        "team_hero_winrate_last_30d_gap": "gap_hero_winrate_last_30d",
        "team_resolved_role_history_matches_gap": "gap_resolved_role_history_matches",
        "team_dominant_role_share_recent_gap": "gap_dominant_role_share_recent",
        "team_current_role_share_recent_gap": "gap_current_role_share_recent",
        "team_role_share_delta_recent_gap": "gap_role_share_delta_recent",
        "team_is_current_role_off_role_gap": "gap_off_role_rate",
        "team_role_matches_recent_gap": "gap_role_matches_recent",
        "team_role_winrate_recent_gap": "gap_role_winrate_recent",
        "team_teamplay_score_recent_gap": "gap_teamplay_score_recent",
        "team_anti_teamplay_score_recent_gap": "gap_anti_teamplay_score_recent",
        "team_is_low_teamplay_player_gap": "gap_low_teamplay_rate",
    }

    base = df.copy()
    if "streak_side" not in base.columns:
        base["streak_side"] = base["pre_match_streak"].apply(streak_side_for_threshold)
    if "rank_bucket" not in base.columns:
        base["rank_bucket"] = base["average_rank"].apply(average_rank_bucket)
    if "hour_bucket" not in base.columns:
        base["hour_bucket"] = base["start_time"].apply(hour_bucket)
    if "stratum" not in base.columns:
        base["stratum"] = (
            base["patch"].astype("Int64").astype(str)
            + "|"
            + base["rank_bucket"].astype(str)
            + "|"
            + base["hour_bucket"].astype(str)
            + "|"
            + base["user_role"].astype(str)
            + "|"
            + base["user_role_familiarity"].astype(str)
        )

    rows = []
    for column_name, metric_name in gap_metrics.items():
        tmp = base.dropna(subset=[column_name]).copy()
        tmp = tmp[tmp["streak_side"].isin({"win_streak", "loss_streak"})]
        if tmp.empty:
            continue

        win_sub = tmp[tmp["streak_side"] == "win_streak"][column_name]
        loss_sub = tmp[tmp["streak_side"] == "loss_streak"][column_name]
        diff, n_win, n_loss, p_value = stratified_permutation_test_mean_diff(
            tmp[column_name],
            tmp["streak_side"],
            tmp["stratum"],
            "win_streak",
            "loss_streak",
        )
        rows.append(
            {
                "metric": metric_name,
                "matches": len(tmp),
                "win_streak_matches": int((tmp["streak_side"] == "win_streak").sum()),
                "loss_streak_matches": int((tmp["streak_side"] == "loss_streak").sum()),
                "mean_gap_after_win_streak": mean_or_nan(win_sub.tolist()),
                "mean_gap_after_loss_streak": mean_or_nan(loss_sub.tolist()),
                "diff_win_minus_loss": diff,
                "p_value": p_value,
                "n_win_used": n_win,
                "n_loss_used": n_loss,
            }
        )

    return pd.DataFrame(rows)


def build_off_role_win_loss_summary(
    recent_df: pd.DataFrame,
    player_features: pd.DataFrame,
) -> pd.DataFrame:
    if recent_df.empty or player_features.empty:
        return pd.DataFrame()

    outcome_map = recent_df[["match_id", "user_win"]].drop_duplicates().copy()
    outcome_map["outcome_label"] = outcome_map["user_win"].map({1: "won_games", 0: "lost_games"})
    merged = player_features.merge(outcome_map[["match_id", "outcome_label"]], on="match_id", how="inner")
    if merged.empty:
        return pd.DataFrame()

    merged["is_current_role_off_role"] = merged["is_current_role_off_role"].fillna(0).astype(float)
    merged["has_role_history_enough"] = (
        merged["resolved_role_history_matches"].fillna(0).astype(float) >= OFF_ROLE_MIN_RESOLVED_MATCHES
    ).astype(float)
    merged["is_current_role_off_role_eligible"] = (
        merged["is_current_role_off_role"] * merged["has_role_history_enough"]
    )
    merged["has_teamplay_history_enough"] = (
        merged["recent_matches_count"].fillna(0).astype(float) >= TEAMPLAY_MIN_HISTORY_MATCHES
    ).astype(float)
    merged["is_low_teamplay_player"] = merged["is_low_teamplay_player"].fillna(0).astype(float)
    merged["is_low_teamplay_player_eligible"] = (
        merged["is_low_teamplay_player"] * merged["has_teamplay_history_enough"]
    )

    requested_sides = ("ally", "enemy")
    if OFFROLE_SUMMARY_SIDE in {"ally", "enemy"}:
        requested_sides = (OFFROLE_SUMMARY_SIDE,)

    metric_rows = []
    for side_name in requested_sides:
        side = merged[merged["side"] == side_name].copy()
        if side.empty:
            continue

        matches_by_outcome = outcome_map.groupby("outcome_label")["match_id"].nunique().to_dict()
        aggregated = (
            side.groupby("outcome_label")
            .agg(
                players=("account_id", "count"),
                off_role_players=("is_current_role_off_role_eligible", "sum"),
                mean_current_role_share=("current_role_share_recent", "mean"),
                mean_dominant_role_share=("dominant_role_share_recent", "mean"),
                mean_role_share_delta=("role_share_delta_recent", "mean"),
                players_with_enough_role_history=("has_role_history_enough", "sum"),
                low_teamplay_players=("is_low_teamplay_player_eligible", "sum"),
                mean_teamplay_score=("teamplay_score_recent", "mean"),
                mean_anti_teamplay_score=("anti_teamplay_score_recent", "mean"),
                players_with_enough_teamplay_history=("has_teamplay_history_enough", "sum"),
            )
            .reset_index()
        )
        aggregated["off_role_player_share_among_eligible"] = aggregated.apply(
            lambda row: float(row["off_role_players"] / row["players_with_enough_role_history"])
            if row["players_with_enough_role_history"] > 0
            else np.nan,
            axis=1,
        )
        aggregated["eligible_role_history_share"] = aggregated.apply(
            lambda row: float(row["players_with_enough_role_history"] / row["players"])
            if row["players"] > 0
            else np.nan,
            axis=1,
        )
        aggregated["low_teamplay_player_share_among_eligible"] = aggregated.apply(
            lambda row: float(row["low_teamplay_players"] / row["players_with_enough_teamplay_history"])
            if row["players_with_enough_teamplay_history"] > 0
            else np.nan,
            axis=1,
        )
        aggregated["eligible_teamplay_history_share"] = aggregated.apply(
            lambda row: float(row["players_with_enough_teamplay_history"] / row["players"])
            if row["players"] > 0
            else np.nan,
            axis=1,
        )

        off_role_by_match = (
            side.groupby(["outcome_label", "match_id"])["is_current_role_off_role_eligible"]
            .sum()
            .reset_index(name="off_role_players_in_match")
        )
        per_match = (
            off_role_by_match.groupby("outcome_label")
            .agg(
                mean_off_role_players_per_match=("off_role_players_in_match", "mean"),
                share_matches_with_any_off_role=("off_role_players_in_match", lambda s: float((s > 0).mean())),
            )
            .reset_index()
        )
        low_teamplay_by_match = (
            side.groupby(["outcome_label", "match_id"])["is_low_teamplay_player_eligible"]
            .sum()
            .reset_index(name="low_teamplay_players_in_match")
        )
        per_match_teamplay = (
            low_teamplay_by_match.groupby("outcome_label")
            .agg(
                mean_low_teamplay_players_per_match=("low_teamplay_players_in_match", "mean"),
                share_matches_with_any_low_teamplay=("low_teamplay_players_in_match", lambda s: float((s > 0).mean())),
            )
            .reset_index()
        )

        combined = aggregated.merge(per_match, on="outcome_label", how="left")
        combined = combined.merge(per_match_teamplay, on="outcome_label", how="left")
        pivot = combined.set_index("outcome_label").transpose()

        for row_name, row in pivot.iterrows():
            metric_rows.append(
                {
                    "metric": f"{side_name}_{row_name}",
                    "won_games": row.get("won_games", np.nan),
                    "lost_games": row.get("lost_games", np.nan),
                }
            )

        metric_rows.append(
            {
                "metric": f"{side_name}_matches",
                "won_games": matches_by_outcome.get("won_games", 0),
                "lost_games": matches_by_outcome.get("lost_games", 0),
            }
        )

    result = pd.DataFrame(metric_rows)
    if result.empty:
        return result

    result["loss_minus_win"] = result["lost_games"] - result["won_games"]
    return result


# ================= 4. МЕТРИКИ СОЮЗНИКОВ И ВРАГОВ =================
def enrich_with_lobby_strength(
    df: pd.DataFrame,
    contexts: dict[int, dict],
    player_histories: dict[int, dict],
) -> pd.DataFrame:
    print("\nСчитаем силу союзников и врагов до матча...")
    rows = []

    for i, row in df.iterrows():
        if (i + 1) % 100 == 0 or i == 0 or i == len(df) - 1:
            print(f"  матч {i + 1}/{len(df)}")

        match_id = row["match_id"]
        start_time = int(row["start_time"])
        context = contexts.get(match_id, {})

        side_wr = {}
        side_kda = {}
        side_counts = {}

        for side_name, ids in (("ally", context.get("allies", [])), ("enemy", context.get("enemies", []))):
            side_wr[side_name] = {window: [] for window in RECENT_WINDOWS}
            side_kda[side_name] = {window: [] for window in RECENT_WINDOWS}
            side_counts[side_name] = {window: 0 for window in RECENT_WINDOWS}

            for player_id in ids:
                stats_by_window = recent_stats_before(player_histories.get(player_id), start_time, RECENT_WINDOWS)
                for window in RECENT_WINDOWS:
                    stat = stats_by_window[window]
                    if np.isnan(stat["winrate"]):
                        continue
                    side_wr[side_name][window].append(stat["winrate"])
                    side_kda[side_name][window].append(stat["kda"])

            for window in RECENT_WINDOWS:
                side_counts[side_name][window] = len(side_wr[side_name][window])

        enriched = {"match_id": match_id}
        for window in RECENT_WINDOWS:
            ally_wr = mean_or_nan(side_wr["ally"][window]) if side_counts["ally"][window] >= MIN_PLAYERS_WITH_HISTORY_PER_SIDE else np.nan
            ally_kda = mean_or_nan(side_kda["ally"][window]) if side_counts["ally"][window] >= MIN_PLAYERS_WITH_HISTORY_PER_SIDE else np.nan
            enemy_wr = mean_or_nan(side_wr["enemy"][window]) if side_counts["enemy"][window] >= MIN_PLAYERS_WITH_HISTORY_PER_SIDE else np.nan
            enemy_kda = mean_or_nan(side_kda["enemy"][window]) if side_counts["enemy"][window] >= MIN_PLAYERS_WITH_HISTORY_PER_SIDE else np.nan

            enriched[f"ally_pre_wr_w{window}"] = ally_wr
            enriched[f"ally_pre_kda_w{window}"] = ally_kda
            enriched[f"enemy_pre_wr_w{window}"] = enemy_wr
            enriched[f"enemy_pre_kda_w{window}"] = enemy_kda
            enriched[f"ally_players_w{window}"] = side_counts["ally"][window]
            enriched[f"enemy_players_w{window}"] = side_counts["enemy"][window]

            if not np.isnan(ally_wr) and not np.isnan(enemy_wr):
                enriched[f"team_pre_wr_gap_w{window}"] = ally_wr - enemy_wr
            else:
                enriched[f"team_pre_wr_gap_w{window}"] = np.nan

            if not np.isnan(ally_kda) and not np.isnan(enemy_kda):
                enriched[f"team_pre_kda_gap_w{window}"] = ally_kda - enemy_kda
            else:
                enriched[f"team_pre_kda_gap_w{window}"] = np.nan

        rows.append(enriched)

    extra = pd.DataFrame(rows)
    out = df.merge(extra, on="match_id", how="left")

    primary = PRIMARY_RECENT_WINDOW
    rename_map = {
        f"ally_pre_wr_w{primary}": "ally_pre_wr",
        f"ally_pre_kda_w{primary}": "ally_pre_kda",
        f"enemy_pre_wr_w{primary}": "enemy_pre_wr",
        f"enemy_pre_kda_w{primary}": "enemy_pre_kda",
        f"ally_players_w{primary}": "ally_players_analyzed",
        f"enemy_players_w{primary}": "enemy_players_analyzed",
        f"team_pre_wr_gap_w{primary}": "team_pre_wr_gap",
        f"team_pre_kda_gap_w{primary}": "team_pre_kda_gap",
    }
    out = out.rename(columns=rename_map)

    usable_count = int(out["team_pre_wr_gap"].notna().sum())
    print(f"\nМатчей с данными по обеим сторонам (window={PRIMARY_RECENT_WINDOW}): {usable_count} / {len(out)}")
    return out


# ================= 5. СВОДКИ И ТЕСТЫ =================
def build_summary_tables(df: pd.DataFrame):
    usable = df.dropna(subset=["team_pre_wr_gap", "team_pre_kda_gap"]).copy()
    usable["streak_bucket"] = usable["pre_match_streak"].apply(bucket_streak)
    usable["streak_side"] = usable["pre_match_streak"].apply(streak_side_for_threshold)
    usable["rank_bucket"] = usable["average_rank"].apply(average_rank_bucket)
    usable["hour_bucket"] = usable["start_time"].apply(hour_bucket)
    usable["stratum"] = (
        usable["patch"].astype("Int64").astype(str)
        + "|"
        + usable["rank_bucket"].astype(str)
        + "|"
        + usable["hour_bucket"].astype(str)
        + "|"
        + usable["user_role"].astype(str)
        + "|"
        + usable["user_role_familiarity"].astype(str)
    )

    group_stats = usable.groupby("streak_bucket").agg(
        matches=("match_id", "count"),
        winrate=("user_win", "mean"),
        ally_pre_wr=("ally_pre_wr", "mean"),
        enemy_pre_wr=("enemy_pre_wr", "mean"),
        team_pre_wr_gap=("team_pre_wr_gap", "mean"),
        ally_pre_kda=("ally_pre_kda", "mean"),
        enemy_pre_kda=("enemy_pre_kda", "mean"),
        team_pre_kda_gap=("team_pre_kda_gap", "mean"),
        avg_ally_players=("ally_players_analyzed", "mean"),
        avg_enemy_players=("enemy_players_analyzed", "mean"),
    ).reset_index()

    order = [f"<={-MAX_STREAK_CLIP}", "-5", "-4", "-3", "-2", "-1", "0", "1", "2", "3", "4", "5", f">={MAX_STREAK_CLIP}"]
    group_stats["streak_bucket"] = pd.Categorical(group_stats["streak_bucket"], categories=order, ordered=True)
    group_stats = group_stats.sort_values("streak_bucket")

    ci_rows = []
    for bucket in order:
        sub = usable[usable["streak_bucket"] == bucket]
        if len(sub) == 0:
            continue

        win_lo, win_hi = wilson_interval(int(sub["user_win"].sum()), len(sub))
        gap_lo, gap_hi = bootstrap_ci(sub["team_pre_wr_gap"])
        ci_rows.append(
            {
                "streak_bucket": bucket,
                "winrate_ci_low": win_lo,
                "winrate_ci_high": win_hi,
                "wr_gap_ci_low": gap_lo,
                "wr_gap_ci_high": gap_hi,
            }
        )

    ci_df = pd.DataFrame(ci_rows)
    group_stats = group_stats.merge(ci_df, on="streak_bucket", how="left")
    filtered = group_stats[group_stats["matches"] >= MIN_GROUP_SIZE].copy()

    test_gap = stratified_permutation_test_mean_diff(
        usable["team_pre_wr_gap"],
        usable["streak_side"],
        usable["stratum"],
        "win_streak",
        "loss_streak",
    )
    test_user_win = stratified_permutation_test_mean_diff(
        usable["user_win"],
        usable["streak_side"],
        usable["stratum"],
        "win_streak",
        "loss_streak",
    )

    role_summary = usable.groupby(["user_role", "user_role_familiarity"]).agg(
        matches=("match_id", "count"),
        winrate=("user_win", "mean"),
        mean_team_pre_wr_gap=("team_pre_wr_gap", "mean"),
        mean_team_pre_kda_gap=("team_pre_kda_gap", "mean"),
        mean_prev_same_role_share=("user_prev_same_role_share", "mean"),
    ).reset_index().sort_values(["user_role", "user_role_familiarity"])

    return usable, group_stats, filtered, test_gap, test_user_win, role_summary


def build_threshold_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in (2, 3, 4, 5):
        tmp = df.copy()
        tmp["threshold_side"] = tmp["pre_match_streak"].apply(lambda streak: streak_side_for_threshold(streak, threshold))
        tmp = tmp[tmp["threshold_side"].isin({"win_streak", "loss_streak"})].copy()

        if len(tmp) == 0:
            continue

        diff_gap = stratified_permutation_test_mean_diff(
            tmp["team_pre_wr_gap"],
            tmp["threshold_side"],
            tmp["stratum"],
            "win_streak",
            "loss_streak",
        )
        diff_win = stratified_permutation_test_mean_diff(
            tmp["user_win"],
            tmp["threshold_side"],
            tmp["stratum"],
            "win_streak",
            "loss_streak",
        )

        rows.append(
            {
                "threshold": threshold,
                "matches": len(tmp),
                "win_streak_matches": int((tmp["threshold_side"] == "win_streak").sum()),
                "loss_streak_matches": int((tmp["threshold_side"] == "loss_streak").sum()),
                "mean_wr_gap_after_win_streak": mean_or_nan(tmp.loc[tmp["threshold_side"] == "win_streak", "team_pre_wr_gap"].tolist()),
                "mean_wr_gap_after_loss_streak": mean_or_nan(tmp.loc[tmp["threshold_side"] == "loss_streak", "team_pre_wr_gap"].tolist()),
                "mean_user_wr_after_win_streak": mean_or_nan(tmp.loc[tmp["threshold_side"] == "win_streak", "user_win"].tolist()),
                "mean_user_wr_after_loss_streak": mean_or_nan(tmp.loc[tmp["threshold_side"] == "loss_streak", "user_win"].tolist()),
                "wr_gap_diff": diff_gap[0],
                "wr_gap_p_value": diff_gap[3],
                "user_win_diff": diff_win[0],
                "user_win_p_value": diff_win[3],
            }
        )

    return pd.DataFrame(rows)


def build_window_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window in RECENT_WINDOWS:
        if window == PRIMARY_RECENT_WINDOW:
            wr_gap_col = "team_pre_wr_gap"
            kda_gap_col = "team_pre_kda_gap"
            ally_col = "ally_pre_wr"
            enemy_col = "enemy_pre_wr"
        else:
            wr_gap_col = f"team_pre_wr_gap_w{window}"
            kda_gap_col = f"team_pre_kda_gap_w{window}"
            ally_col = f"ally_pre_wr_w{window}"
            enemy_col = f"enemy_pre_wr_w{window}"

        tmp = df.dropna(subset=[wr_gap_col, kda_gap_col]).copy()
        if len(tmp) == 0:
            continue

        tmp["streak_side"] = tmp["pre_match_streak"].apply(streak_side_for_threshold)
        tmp["rank_bucket"] = tmp["average_rank"].apply(average_rank_bucket)
        tmp["hour_bucket"] = tmp["start_time"].apply(hour_bucket)
        tmp["stratum"] = (
            tmp["patch"].astype("Int64").astype(str)
            + "|"
            + tmp["rank_bucket"].astype(str)
            + "|"
            + tmp["hour_bucket"].astype(str)
            + "|"
            + tmp["user_role"].astype(str)
            + "|"
            + tmp["user_role_familiarity"].astype(str)
        )

        diff_gap = stratified_permutation_test_mean_diff(
            tmp[wr_gap_col],
            tmp["streak_side"],
            tmp["stratum"],
            "win_streak",
            "loss_streak",
        )
        diff_win = stratified_permutation_test_mean_diff(
            tmp["user_win"],
            tmp["streak_side"],
            tmp["stratum"],
            "win_streak",
            "loss_streak",
        )

        rows.append(
            {
                "window": window,
                "matches": len(tmp),
                "ally_pre_wr": mean_or_nan(tmp[ally_col].tolist()),
                "enemy_pre_wr": mean_or_nan(tmp[enemy_col].tolist()),
                "team_pre_wr_gap": mean_or_nan(tmp[wr_gap_col].tolist()),
                "wr_gap_diff_win_vs_loss": diff_gap[0],
                "wr_gap_p_value": diff_gap[3],
                "user_win_diff_win_vs_loss": diff_win[0],
                "user_win_p_value": diff_win[3],
            }
        )

    return pd.DataFrame(rows)


# ================= 6. ГРАФИКИ =================
def save_plots(filtered: pd.DataFrame) -> None:
    if plt is None:
        print("matplotlib не установлен, графики пропущены.")
        return

    if filtered.empty:
        print("Нет данных для графиков.")
        return

    x = np.arange(len(filtered))

    plt.figure(figsize=(13, 5))
    plt.bar(x, filtered["team_pre_wr_gap"])
    plt.axhline(0, color="black", linewidth=1)
    plt.xticks(x, filtered["streak_bucket"], rotation=0)
    plt.ylabel("Сила союзников - сила врагов")
    plt.title("Разница силы лобби по твоему pre-match streak")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "team_strength_gap_by_streak.png", dpi=160)
    plt.close()

    plt.figure(figsize=(13, 5))
    plt.bar(x, filtered["winrate"])
    plt.xticks(x, filtered["streak_bucket"], rotation=0)
    plt.ylabel("Твой winrate")
    plt.title("Твой шанс выиграть матч по pre-match streak")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "user_winrate_by_streak.png", dpi=160)
    plt.close()

    plt.figure(figsize=(13, 5))
    plt.bar(x, filtered["matches"])
    plt.xticks(x, filtered["streak_bucket"], rotation=0)
    plt.ylabel("Количество матчей")
    plt.title("Размер выборки по streak-группам")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "sample_sizes_by_streak.png", dpi=160)
    plt.close()


# ================= 7. MAIN =================
def main() -> None:
    if np is None or pd is None:
        missing = []
        if np is None:
            missing.append("numpy")
        if pd is None:
            missing.append("pandas")
        raise RuntimeError(
            "Не хватает зависимостей для анализа: "
            + ", ".join(missing)
            + ". Установи их перед запуском скрипта."
        )

    if PRIMARY_RECENT_WINDOW not in RECENT_WINDOWS:
        raise ValueError("PRIMARY_RECENT_WINDOW должен входить в RECENT_WINDOWS")

    user_matches = load_user_ranked_matches(ACCOUNT_ID, NUM_MATCHES)
    if len(user_matches) == 0:
        raise RuntimeError("Не удалось загрузить матчи игрока.")

    contexts = load_match_contexts([match["match_id"] for match in user_matches], ACCOUNT_ID)
    raw_df = build_raw_dataframe(user_matches, contexts)
    recent_comparable_df = apply_recent_comparable_filters(raw_df)
    if len(recent_comparable_df) == 0:
        raise RuntimeError("После базовых фильтров свежих сопоставимых матчей данных не осталось.")

    recent_comparable_df = recompute_pre_match_streak(recent_comparable_df)
    recent_comparable_df = add_user_role_familiarity(recent_comparable_df)

    if ANALYSIS_MODE == "offrole_only":
        relevant_player_ids = set()
        for match_id in recent_comparable_df["match_id"]:
            context = contexts.get(match_id, {})
            if OFFROLE_SUMMARY_SIDE == "enemy":
                relevant_player_ids.update(context.get("enemies", []))
            elif OFFROLE_SUMMARY_SIDE == "both":
                relevant_player_ids.update(context.get("allies", []))
                relevant_player_ids.update(context.get("enemies", []))
            else:
                relevant_player_ids.update(context.get("allies", []))

        min_start_time = int(recent_comparable_df["start_time"].min())
        player_histories, incomplete_coverage = load_player_histories(relevant_player_ids, min_start_time)
        if incomplete_coverage:
            print(f"\nИгроков с неполным покрытием истории из-за max pages: {len(incomplete_coverage)}")

        required_role_match_ids = collect_required_role_match_ids(recent_comparable_df, contexts, player_histories)
        role_map_cache = preload_required_role_match_details(required_role_match_ids)
        recent_lobby_player_features = build_lobby_player_feature_table(
            recent_comparable_df,
            contexts,
            player_histories,
            role_map_cache=role_map_cache,
        )
        off_role_win_loss_summary = build_off_role_win_loss_summary(recent_comparable_df, recent_lobby_player_features)

        print("\n=== Off-role only mode ===")
        print(f"Последних матчей загружено: {len(raw_df)}")
        print(f"Матчей в свежем comparable-срезе: {len(recent_comparable_df)}")
        print(f"Сторона для off-role отчёта: {OFFROLE_SUMMARY_SIDE}")

        print("\n=== Off-role: выигранные vs проигранные игры ===")
        if off_role_win_loss_summary.empty:
            print("Недостаточно данных")
        else:
            print(off_role_win_loss_summary.to_string(index=False))

        raw_df.to_csv("dota_analysis_raw_scoped_input.csv", index=False, encoding="utf-8-sig")
        recent_comparable_df.to_csv("dota_recent_comparable_matches.csv", index=False, encoding="utf-8-sig")
        recent_lobby_player_features.to_csv("dota_lobby_player_features.csv", index=False, encoding="utf-8-sig")
        off_role_win_loss_summary.to_csv("dota_off_role_win_loss_summary.csv", index=False, encoding="utf-8-sig")

        print("\nСохранено:")
        print("- dota_analysis_raw_scoped_input.csv")
        print("- dota_recent_comparable_matches.csv")
        print("- dota_lobby_player_features.csv")
        print("- dota_off_role_win_loss_summary.csv")
        return

    scoped_df, diagnostics = apply_scope_filters(raw_df)
    if len(scoped_df) == 0:
        raise RuntimeError("После фильтров сопоставимых матчей данных не осталось.")

    scoped_df = recompute_pre_match_streak(scoped_df)
    scoped_df = add_user_role_familiarity(scoped_df)

    print("\nРаспределение pre_match_streak внутри scoped выборки:")
    print(scoped_df["pre_match_streak"].value_counts().sort_index().tail(20))

    relevant_player_ids = set()
    for match_id in recent_comparable_df["match_id"]:
        context = contexts.get(match_id, {})
        relevant_player_ids.update(context.get("allies", []))
        relevant_player_ids.update(context.get("enemies", []))

    min_start_time = int(recent_comparable_df["start_time"].min())
    player_histories, incomplete_coverage = load_player_histories(relevant_player_ids, min_start_time)
    if incomplete_coverage:
        print(f"\nИгроков с неполным покрытием истории из-за max pages: {len(incomplete_coverage)}")

    required_role_match_ids = collect_required_role_match_ids(recent_comparable_df, contexts, player_histories)
    role_map_cache = preload_required_role_match_details(required_role_match_ids)

    recent_lobby_player_features = build_lobby_player_feature_table(
        recent_comparable_df,
        contexts,
        player_histories,
        role_map_cache=role_map_cache,
    )
    off_role_win_loss_summary = build_off_role_win_loss_summary(recent_comparable_df, recent_lobby_player_features)

    enriched_df = enrich_with_lobby_strength(scoped_df, contexts, player_histories)
    scoped_lobby_player_features = recent_lobby_player_features[
        recent_lobby_player_features["match_id"].isin(set(scoped_df["match_id"]))
    ].copy()
    enriched_df = attach_lobby_feature_gaps(enriched_df, scoped_lobby_player_features)
    usable, group_stats, filtered, test_gap, test_user_win, role_summary = build_summary_tables(enriched_df)
    threshold_sensitivity = build_threshold_sensitivity(usable)
    window_sensitivity = build_window_sensitivity(enriched_df)
    feature_gap_summary = build_feature_gap_summary(enriched_df)
    regression = fit_logistic_regression(usable)

    print("\n=== Диагностика scoped выборки ===")
    print(f"Матчей в свежем comparable-срезе без сужения до одного patch: {len(recent_comparable_df)}")
    print(f"Матчей после scope-фильтров: {len(scoped_df)}")
    print(f"Матчей с usable lobby strength (window={PRIMARY_RECENT_WINDOW}): {len(usable)}")
    print(f"Выбранный patch: {diagnostics['selected_patch']}")

    print("\n=== Off-role: выигранные vs проигранные игры ===")
    if off_role_win_loss_summary.empty:
        print("Недостаточно данных")
    else:
        print(off_role_win_loss_summary.to_string(index=False))

    print("\n=== Полная таблица групп ===")
    print(group_stats.to_string(index=False))

    print("\n=== Основная таблица (только группы с достаточным размером) ===")
    print(filtered.to_string(index=False))

    print("\n=== Роль и familiarity ===")
    if role_summary.empty:
        print("Недостаточно данных")
    else:
        print(role_summary.to_string(index=False))

    print("\n=== Стратифицированные permutation tests ===")
    print(format_test_result("Сила лобби (ally - enemy) после win_streak vs loss_streak", test_gap))
    print(format_test_result("Твой следующий winrate после win_streak vs loss_streak", test_user_win))

    print("\n=== Sensitivity по порогам streak ===")
    if threshold_sensitivity.empty:
        print("Недостаточно данных")
    else:
        print(threshold_sensitivity.to_string(index=False))

    print("\n=== Sensitivity по окнам recent form ===")
    if window_sensitivity.empty:
        print("Недостаточно данных")
    else:
        print(window_sensitivity.to_string(index=False))

    print("\n=== Gap-метрики по качеству союзников против врагов ===")
    if feature_gap_summary.empty:
        print("Недостаточно данных")
    else:
        print(feature_gap_summary.to_string(index=False))

    print("\n=== Логистическая регрессия ===")
    if regression.empty:
        print("Недостаточно данных или матрица вырождена")
    else:
        print(regression.to_string(index=False))

    print("\n=== Как трактовать ===")
    print(
        "Смотри прежде всего на team_pre_wr_gap = сила союзников минус сила врагов.\n"
        "Если после win_streak gap стабильно уходит в минус, а после loss_streak растёт,\n"
        "и это держится на нескольких окнах recent form и порогах streak, тогда аргумент сильнее.\n"
        "Если эффект нестабилен, исчезает после стратификации по patch/rank/hour или не воспроизводится,\n"
        "то убедительных данных в пользу '50% force' нет."
    )

    raw_df.to_csv("dota_analysis_raw_scoped_input.csv", index=False, encoding="utf-8-sig")
    recent_comparable_df.to_csv("dota_recent_comparable_matches.csv", index=False, encoding="utf-8-sig")
    scoped_df.to_csv("dota_analysis_scoped.csv", index=False, encoding="utf-8-sig")
    recent_lobby_player_features.to_csv("dota_lobby_player_features.csv", index=False, encoding="utf-8-sig")
    usable.to_csv("dota_analysis_usable_only.csv", index=False, encoding="utf-8-sig")
    group_stats.to_csv("dota_streak_summary_full.csv", index=False, encoding="utf-8-sig")
    filtered.to_csv("dota_streak_summary_filtered.csv", index=False, encoding="utf-8-sig")
    threshold_sensitivity.to_csv("dota_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
    window_sensitivity.to_csv("dota_window_sensitivity.csv", index=False, encoding="utf-8-sig")
    feature_gap_summary.to_csv("dota_feature_gap_summary.csv", index=False, encoding="utf-8-sig")
    off_role_win_loss_summary.to_csv("dota_off_role_win_loss_summary.csv", index=False, encoding="utf-8-sig")
    regression.to_csv("dota_logit_summary.csv", index=False, encoding="utf-8-sig")
    role_summary.to_csv("dota_role_familiarity_summary.csv", index=False, encoding="utf-8-sig")

    save_plots(filtered)

    print("\nСохранено:")
    print("- dota_analysis_raw_scoped_input.csv")
    print("- dota_recent_comparable_matches.csv")
    print("- dota_analysis_scoped.csv")
    print("- dota_lobby_player_features.csv")
    print("- dota_analysis_usable_only.csv")
    print("- dota_streak_summary_full.csv")
    print("- dota_streak_summary_filtered.csv")
    print("- dota_threshold_sensitivity.csv")
    print("- dota_window_sensitivity.csv")
    print("- dota_feature_gap_summary.csv")
    print("- dota_off_role_win_loss_summary.csv")
    print("- dota_logit_summary.csv")
    print("- dota_role_familiarity_summary.csv")
    print(f"- графики в папке: {PLOTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
