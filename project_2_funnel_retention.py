#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Воронка кликстрима, очистка сырых логов (EDA & Data Quality), когортный Retention
(D1, D3, D7, D14), DAU/MAU Stickiness и сегментный анализ по статусу авторизации и ОС.
Данные: публичный датасет кликстрима классифайда rel-avito (2015-04-25 — 2015-05-20):
        - SearchInfo.parquet (2 579 289 поисковых сессий)
        - VisitStream.parquet (6 454 562 просмотра карточек объявлений)
        - PhoneRequestsStream.parquet (302 974 запроса телефона продавца)
        - SearchStream.parquet (9 254 702 показа объявлений в выдаче)
        - AdsInfo.parquet (5 960 558 объявлений с ценами)
        - UserInfo.parquet (98 250 профилей пользователей)
Автор: Нефедов Родион (GitHub: github.com/RaikNef)
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def resolve_data_dir() -> str:
    """Находит директорию с таблицами кликстрима (rel-avito/db)."""
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rel-avito", "db"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "rel-avito", "db"),
        r"d:\Work\resume\data\rel-avito\db",
    ]
    for path in candidates:
        if os.path.exists(os.path.join(path, "UserInfo.parquet")):
            return os.path.abspath(path)
    raise FileNotFoundError("Не найдена папка rel-avito/db с parquet-таблицами.")


def analyze_clickstream_funnel_and_retention(db_dir: str) -> dict:
    """
    Выполняет очистку сырых логов, строит хронологическую воронку CJM
    (Поиск -> Просмотр карточки -> Запрос контакта), когортный Retention на единой
    зрелой когорте (14-дн. окно), DAU/MAU Stickiness и сегментацию по первому статусу
    авторизации (без look-ahead bias).
    """
    users = pd.read_parquet(
        os.path.join(db_dir, "UserInfo.parquet"),
        columns=["UserID", "UserAgentOSID", "UserDeviceID"],
    )
    searches = pd.read_parquet(
        os.path.join(db_dir, "SearchInfo.parquet"),
        columns=["UserID", "SearchID", "SearchDate", "IPID", "IsUserLoggedOn", "CategoryID"],
    )
    visits = pd.read_parquet(
        os.path.join(db_dir, "VisitStream.parquet"),
        columns=["UserID", "IPID", "AdID", "ViewDate"],
    )
    phones = pd.read_parquet(
        os.path.join(db_dir, "PhoneRequestsStream.parquet"),
        columns=["UserID", "IPID", "AdID", "PhoneRequestDate"],
    )
    ads = pd.read_parquet(
        os.path.join(db_dir, "AdsInfo.parquet"),
        columns=["AdID", "Price", "IsContext", "CategoryID"],
    )
    stream = pd.read_parquet(
        os.path.join(db_dir, "SearchStream.parquet"),
        columns=["ObjectType", "IsClick", "HistCTR"],
    )

    # 1. Аудит качества данных (Data Quality & EDA) на объединенном потоке (9 336 825 событий)
    raw_searches_cnt = len(searches)
    raw_visits_cnt = len(visits)
    raw_phones_cnt = len(phones)
    raw_total_events = raw_searches_cnt + raw_visits_cnt + raw_phones_cnt

    # 1.1 Записи без UserID в поисковых сессиях
    null_user_searches = int(searches["UserID"].isna().sum())
    si_valid = searches[searches["UserID"].notna()].copy()
    si_valid["UserID"] = si_valid["UserID"].astype("int64")

    # 1.2 Выявление аномальной бот-активности по IPID (>99.95-го перцентиля просмотров с одного IP)
    ip_view_counts = visits.groupby("IPID").size()
    bot_ip_threshold = float(ip_view_counts.quantile(0.9995))
    bot_ips = set(ip_view_counts[ip_view_counts > bot_ip_threshold].index)

    bot_si_mask = si_valid["IPID"].isin(bot_ips)
    bot_vs_mask = visits["IPID"].isin(bot_ips)
    bot_pr_mask = phones["IPID"].isin(bot_ips)
    bot_events_total = int(bot_si_mask.sum() + bot_vs_mask.sum() + bot_pr_mask.sum())

    si_nobot = si_valid[~bot_si_mask].sort_values(["UserID", "CategoryID", "SearchDate", "SearchID"])
    vs_nobot = visits[~bot_vs_mask].sort_values(["UserID", "AdID", "ViewDate"])
    pr_nobot = phones[~bot_pr_mask].sort_values(["UserID", "AdID", "PhoneRequestDate"])

    # 1.3 Фильтрация клиентского дребезга (< 3 секунд между идентичными событиями одного UserID)
    si_diff = si_nobot.groupby(["UserID", "CategoryID"])["SearchDate"].diff().dt.total_seconds()
    vs_diff = vs_nobot.groupby(["UserID", "AdID"])["ViewDate"].diff().dt.total_seconds()
    pr_diff = pr_nobot.groupby(["UserID", "AdID"])["PhoneRequestDate"].diff().dt.total_seconds()

    si_bounce_mask = si_diff.notna() & (si_diff < 3.0)
    vs_bounce_mask = vs_diff.notna() & (vs_diff < 3.0)
    pr_bounce_mask = pr_diff.notna() & (pr_diff < 3.0)
    bounce_events_total = int(si_bounce_mask.sum() + vs_bounce_mask.sum() + pr_bounce_mask.sum())

    si_clean = si_nobot[~si_bounce_mask].copy()
    vs_clean = vs_nobot[~vs_bounce_mask].copy()
    pr_clean = pr_nobot[~pr_bounce_mask].copy()

    clean_total_events = len(si_clean) + len(vs_clean) + len(pr_clean)
    filtered_total_events = raw_total_events - clean_total_events
    filtered_pct = (filtered_total_events / raw_total_events) * 100.0

    invalid_price_ads = int((ads["Price"].isna() | (ads["Price"] <= 0)).sum())
    valid_price_ads = int((ads["Price"] > 0).sum())

    # 2. Хронологическая продуктовая воронка CJM (без потери быстрых конверсий и без look-ahead bias)
    # Статус авторизации берется строго по ПЕРВОЙ поисковой сессии пользователя (initial_is_logged_on)
    si_ordered = si_clean.sort_values(["UserID", "SearchDate", "SearchID"])
    first_search = si_ordered.groupby("UserID", as_index=True).first()[["SearchDate", "IsUserLoggedOn"]].rename(
        columns={"SearchDate": "first_search_dt", "IsUserLoggedOn": "initial_is_logged_on"}
    )
    search_counts = si_clean.groupby("UserID").agg(searches_cnt=("SearchID", "count"))
    u_search = search_counts.join(first_search)

    # Хронологический Шаг 2: первый просмотр карточки не раньше первого поиска (ViewDate >= first_search_dt)
    vs_chron = vs_clean.merge(
        u_search[["first_search_dt"]], left_on="UserID", right_index=True, how="inner"
    )
    vs_after_search = vs_chron[vs_chron["ViewDate"] >= vs_chron["first_search_dt"]]
    u_visit_chron = vs_after_search.groupby("UserID").agg(
        views_after_search_cnt=("AdID", "count"),
        unique_ads_viewed=("AdID", "nunique"),
        first_view_dt=("ViewDate", "min"),
    )

    # Хронологический Шаг 3: первый запрос телефона не раньше первого просмотра после поиска
    ads_valid_price = ads[(ads["Price"] >= 100.0) & (ads["Price"] <= 500000.0)][["AdID", "Price"]]
    pr_with_price = pr_clean.merge(ads_valid_price, on="AdID", how="left")
    pr_chron = pr_with_price.merge(
        u_visit_chron[["first_view_dt"]], left_on="UserID", right_index=True, how="inner"
    )
    pr_after_view = pr_chron[pr_chron["PhoneRequestDate"] >= pr_chron["first_view_dt"]]
    u_phone_chron = pr_after_view.groupby("UserID").agg(
        contacts_cnt=("AdID", "count"),
        first_contact_dt=("PhoneRequestDate", "min"),
        contacted_price_sum_rub=("Price", "sum"),
        contacted_price_mean_rub=("Price", "mean"),
    )

    user_mart = (
        users.merge(u_search, on="UserID", how="inner")
        .merge(u_visit_chron, on="UserID", how="left")
        .merge(u_phone_chron, on="UserID", how="left")
    )
    user_mart["views_after_search_cnt"] = user_mart["views_after_search_cnt"].fillna(0).astype(int)
    user_mart["unique_ads_viewed"] = user_mart["unique_ads_viewed"].fillna(0).astype(int)
    user_mart["contacts_cnt"] = user_mart["contacts_cnt"].fillna(0).astype(int)
    user_mart["contacted_price_sum_rub"] = user_mart["contacted_price_sum_rub"].fillna(0.0)
    user_mart["initial_is_logged_on"] = user_mart["initial_is_logged_on"].fillna(0.0)

    user_mart["step_1_search"] = 1
    user_mart["step_2_view"] = (user_mart["views_after_search_cnt"] >= 1).astype(int)
    user_mart["step_3_contact"] = (
        (user_mart["step_2_view"] == 1) & (user_mart["contacts_cnt"] >= 1)
    ).astype(int)
    # Отдельный флаг вовлеченности (>= 5 просмотров) — не является обязательным барьером воронки
    user_mart["is_deep_viewer"] = (user_mart["views_after_search_cnt"] >= 5).astype(int)
    user_mart["is_fast_converter"] = (
        (user_mart["step_3_contact"] == 1) & (user_mart["views_after_search_cnt"] < 5)
    ).astype(int)

    s1_users = int(user_mart["step_1_search"].sum())
    s2_users = int(user_mart["step_2_view"].sum())
    s3_users = int(user_mart["step_3_contact"].sum())
    deep_viewers = int(user_mart["is_deep_viewer"].sum())
    fast_converters = int(user_mart["is_fast_converter"].sum())

    funnel_steps = [
        {
            "step": "1. Поисковая сессия (SearchInfo)",
            "users": s1_users,
            "step_cr_pct": 100.0,
            "dropoff_pct": 0.0,
            "cumulative_cr_pct": 100.0,
        },
        {
            "step": "2. Просмотр карточки после поиска (VisitStream >= 1)",
            "users": s2_users,
            "step_cr_pct": round(100.0 * s2_users / s1_users, 2),
            "dropoff_pct": round(100.0 * (1.0 - s2_users / s1_users), 2),
            "cumulative_cr_pct": round(100.0 * s2_users / s1_users, 2),
        },
        {
            "step": "3. Запрос телефона после просмотра (PhoneRequestsStream)",
            "users": s3_users,
            "step_cr_pct": round(100.0 * s3_users / s2_users, 2),
            "dropoff_pct": round(100.0 * (1.0 - s3_users / s2_users), 2),
            "cumulative_cr_pct": round(100.0 * s3_users / s1_users, 2),
        },
    ]
    overall_cr_pct = round(100.0 * s3_users / s1_users, 2)

    # 3. Когортный Retention (D1, D3, D7, D14) и DAU/MAU Stickiness на той же базе пользователей витрины
    funnel_uid_set = set(user_mart["UserID"])
    si_days = si_clean[si_clean["UserID"].isin(funnel_uid_set)][["UserID"]].assign(
        act_date=si_clean.loc[si_clean["UserID"].isin(funnel_uid_set), "SearchDate"].dt.floor("D")
    ).drop_duplicates()
    vs_days = vs_clean[vs_clean["UserID"].isin(funnel_uid_set)][["UserID"]].assign(
        act_date=vs_clean.loc[vs_clean["UserID"].isin(funnel_uid_set), "ViewDate"].dt.floor("D")
    ).drop_duplicates()
    pr_days = pr_clean[pr_clean["UserID"].isin(funnel_uid_set)][["UserID"]].assign(
        act_date=pr_clean.loc[pr_clean["UserID"].isin(funnel_uid_set), "PhoneRequestDate"].dt.floor("D")
    ).drop_duplicates()

    user_days = pd.concat([si_days, vs_days, pr_days], ignore_index=True).drop_duplicates()

    # DAU / MAU (26-дневное окно активности)
    daily_active = user_days.groupby("act_date")["UserID"].nunique()
    avg_dau = float(daily_active.mean())
    median_dau = float(daily_active.median())
    mau_26d = int(user_days["UserID"].nunique())
    stickiness_pct = 100.0 * avg_dau / mau_26d

    cohorts = user_days.groupby("UserID", as_index=False)["act_date"].min().rename(
        columns={"act_date": "cohort_date"}
    )
    user_days = user_days.merge(cohorts, on="UserID", how="inner")
    user_days["day_offset"] = (user_days["act_date"] - user_days["cohort_date"]).dt.days

    max_log_date = pd.Timestamp("2015-05-20")
    mature_cutoff = max_log_date - pd.Timedelta(days=14)  # 2015-05-06

    # Единая зрелая когорта (полный 14-дневный горизонт у каждого пользователя)
    for d in [1, 3, 7, 14]:
        ret_set = set(user_days[user_days["day_offset"] == d]["UserID"])
        user_mart[f"ret_d{d}"] = user_mart["UserID"].isin(ret_set).astype(int)

    user_mart = user_mart.merge(cohorts, on="UserID", how="left")
    mature_mart = user_mart[user_mart["cohort_date"] <= mature_cutoff].copy()

    retention_mature_cohort = {
        "mature_cutoff_date": str(mature_cutoff.date()),
        "mature_users": int(len(mature_mart)),
        "D1_pct": round(100.0 * float(mature_mart["ret_d1"].mean()), 2),
        "D3_pct": round(100.0 * float(mature_mart["ret_d3"].mean()), 2),
        "D7_pct": round(100.0 * float(mature_mart["ret_d7"].mean()), 2),
        "D14_pct": round(100.0 * float(mature_mart["ret_d14"].mean()), 2),
    }

    # 4. Сегментный анализ (строго без look-ahead bias: initial_is_logged_on;
    #    Retention D1/D7/D14 считается строго на той же зрелой когорте!)
    top_os_ids = user_mart["UserAgentOSID"].value_counts().head(2).index.tolist()
    user_mart["segment"] = [
        (
            "Авторизованные | Основная ОС"
            if (log >= 1.0 and os_id == top_os_ids[0])
            else "Авторизованные | Мобильные и др. ОС"
            if log >= 1.0
            else "Гости | Основная ОС"
            if os_id == top_os_ids[0]
            else "Гости | Мобильные и др. ОС"
        )
        for log, os_id in zip(user_mart["initial_is_logged_on"], user_mart["UserAgentOSID"])
    ]
    mature_mart = user_mart[user_mart["cohort_date"] <= mature_cutoff].copy()

    segment_rows = []
    for seg_name, grp in user_mart.groupby("segment"):
        m_grp = mature_mart[mature_mart["segment"] == seg_name]
        u_cnt = len(grp)
        contact_users = int(grp["step_3_contact"].sum())
        contacts_total = int(grp["contacts_cnt"].sum())
        avg_item_price = float(
            grp.loc[grp["contacted_price_mean_rub"].notna(), "contacted_price_mean_rub"].mean()
        )
        segment_rows.append(
            {
                "segment": seg_name,
                "users": u_cnt,
                "mature_users": int(len(m_grp)),
                "contact_users": contact_users,
                "overall_cr_pct": round(100.0 * contact_users / u_cnt, 2),
                "retention_d1_mature_pct": round(100.0 * float(m_grp["ret_d1"].mean()), 2),
                "retention_d7_mature_pct": round(100.0 * float(m_grp["ret_d7"].mean()), 2),
                "retention_d14_mature_pct": round(100.0 * float(m_grp["ret_d14"].mean()), 2),
                "avg_views_per_user": round(float(grp["views_after_search_cnt"].mean()), 1),
                "avg_contacts_per_user": round(contacts_total / u_cnt, 2),
                "avg_contacted_ad_price_rub": round(avg_item_price, 2),
            }
        )
    segment_rows = sorted(segment_rows, key=lambda x: x["users"], reverse=True)

    # Агрегат по первичному статусу авторизации (согласованный со зрелой когортой)
    auth_summary = {}
    for label_key, mask_all, mask_mat in [
        (
            "authorized_initial",
            user_mart["initial_is_logged_on"] >= 1.0,
            mature_mart["initial_is_logged_on"] >= 1.0,
        ),
        (
            "guest_initial",
            user_mart["initial_is_logged_on"] < 1.0,
            mature_mart["initial_is_logged_on"] < 1.0,
        ),
    ]:
        g_all = user_mart[mask_all]
        g_mat = mature_mart[mask_mat]
        auth_summary[label_key] = {
            "users": int(len(g_all)),
            "mature_users": int(len(g_mat)),
            "contact_users": int(g_all["step_3_contact"].sum()),
            "overall_cr_pct": round(100.0 * float(g_all["step_3_contact"].mean()), 2),
            "retention_d1_mature_pct": round(100.0 * float(g_mat["ret_d1"].mean()), 2),
            "retention_d3_mature_pct": round(100.0 * float(g_mat["ret_d3"].mean()), 2),
            "retention_d7_mature_pct": round(100.0 * float(g_mat["ret_d7"].mean()), 2),
            "retention_d14_mature_pct": round(100.0 * float(g_mat["ret_d14"].mean()), 2),
        }

    # 5. Статистика выдачи и цен
    obj_counts = stream["ObjectType"].value_counts().to_dict()
    ctx_stream = stream[stream["ObjectType"] == 3.0]
    ctx_ctr_pct = float(ctx_stream["IsClick"].mean() * 100.0)
    overall_avg_contact_price = float(pr_after_view["Price"].dropna().mean())
    overall_median_contact_price = float(pr_after_view["Price"].dropna().median())

    return {
        "dataset": "Avito Context Ad Clicks (rel-avito, 2015-04-25 to 2015-05-20)",
        "dq_summary": {
            "raw_events_total": raw_total_events,
            "raw_search_events": raw_searches_cnt,
            "raw_visit_events": raw_visits_cnt,
            "raw_phone_request_events": raw_phones_cnt,
            "clean_events_total": clean_total_events,
            "filtered_events_total": filtered_total_events,
            "filtered_events_pct": round(filtered_pct, 2),
            "null_user_id_events": null_user_searches,
            "bot_ip_events": bot_events_total,
            "client_bounce_duplicates_lt_3s": bounce_events_total,
            "unique_clean_users": s1_users,
            "ads_total": int(len(ads)),
            "ads_valid_price_gt_0": valid_price_ads,
            "ads_zero_or_null_price": invalid_price_ads,
        },
        "funnel_steps": funnel_steps,
        "overall_cr_pct": overall_cr_pct,
        "engagement": {
            "deep_viewers_ge_5": deep_viewers,
            "deep_viewers_share_of_viewers_pct": round(100.0 * deep_viewers / s2_users, 2),
            "fast_converters_lt_5_views": fast_converters,
            "fast_converters_share_of_contacts_pct": round(100.0 * fast_converters / s3_users, 2),
            "avg_dau": round(avg_dau, 1),
            "median_dau": round(median_dau, 1),
            "active_users_26d": mau_26d,
            "dau_mau_stickiness_pct": round(stickiness_pct, 2),
        },
        "retention_mature_cohort": retention_mature_cohort,
        "auth_summary_mature": auth_summary,
        "overall_marketplace_metrics": {
            "avg_contacted_ad_price_rub": round(overall_avg_contact_price, 2),
            "median_contacted_ad_price_rub": round(overall_median_contact_price, 2),
            "search_stream_impressions_total": int(len(stream)),
            "regular_ads_impressions": int(obj_counts.get(1.0, 0)),
            "highlighted_vip_impressions": int(obj_counts.get(2.0, 0)),
            "context_ads_impressions": int(obj_counts.get(3.0, 0)),
            "context_ads_ctr_pct": round(ctx_ctr_pct, 2),
        },
        "segments": segment_rows,
    }


def main():
    output_dir = os.path.dirname(os.path.abspath(__file__))
    db_dir = resolve_data_dir()

    print("=" * 92)
    print("PRODUCT ANALYTICS | EDA КЛИКСТРИМА, ХРОНОЛОГИЧЕСКАЯ ВОРОНКА CJM И RETENTION (rel-avito)")
    print("=" * 92)

    res = analyze_clickstream_funnel_and_retention(db_dir)
    dq = res["dq_summary"]

    print(f"[1] ОЧИСТКА СЫРЫХ ЛОГОВ (SearchInfo + VisitStream + PhoneRequests):")
    print(f"    • Сырой поток: {fmt_int(dq['raw_events_total'])} событий -> Очищено: {fmt_int(dq['clean_events_total'])}")
    print(f"    • Отфильтровано аномалий: {fmt_int(dq['filtered_events_total'])} ({dq['filtered_events_pct']:.2f}%)")
    print(f"      - Бот-трафик (>99.95% IPID): {fmt_int(dq['bot_ip_events'])}")
    print(f"      - Клиентский дребезг (<3 сек): {fmt_int(dq['client_bounce_duplicates_lt_3s'])}")
    print(f"      - Пустой UserID: {fmt_int(dq['null_user_id_events'])}")

    print(f"\n[2] ХРОНОЛОГИЧЕСКАЯ ВОРОНКА CJM (Search -> View -> Contact):")
    for s in res["funnel_steps"]:
        print(
            f"    • {s['step']:<58} | {fmt_int(s['users']):>7} | Шаг CR: {s['step_cr_pct']:>6.2f}% | "
            f"Отвал: {s['dropoff_pct']:>6.2f}% | Сквозн.: {s['cumulative_cr_pct']:>6.2f}%"
        )
    eng = res["engagement"]
    print(
        f"    • Быстрые конверсии (<5 просмотров): {fmt_int(eng['fast_converters_lt_5_views'])} "
        f"({eng['fast_converters_share_of_contacts_pct']:.2f}% всех контактов)"
    )
    print(
        f"    • Активность: avg DAU = {eng['avg_dau']:.1f} | 26d Active = {fmt_int(eng['active_users_26d'])} | "
        f"DAU/MAU Stickiness = {eng['dau_mau_stickiness_pct']:.2f}%"
    )

    ret = res["retention_mature_cohort"]
    print(f"\n[3] RETENTION ЕДИНОЙ ЗРЕЛОЙ КОГОРТЫ (cohort <= {ret['mature_cutoff_date']}, N = {fmt_int(ret['mature_users'])}):")
    print(
        f"    • D1 = {ret['D1_pct']:.2f}% | D3 = {ret['D3_pct']:.2f}% | "
        f"D7 = {ret['D7_pct']:.2f}% | D14 = {ret['D14_pct']:.2f}%"
    )

    auth = res["auth_summary_mature"]
    print(f"\n[4] СЕГМЕНТАЦИЯ ПО ПЕРВИЧНОЙ АВТОРИЗАЦИИ (без look-ahead bias, Retention по зрелой когорте):")
    for k, label in [("authorized_initial", "Авторизованные (1-й вход)"), ("guest_initial", "Гости (1-й вход)")]:
        a = auth[k]
        print(
            f"    • {label:<26} | Польз.: {fmt_int(a['users']):>6} (зрел. {fmt_int(a['mature_users']):>6}) | "
            f"CR: {a['overall_cr_pct']:>5.2f}% | D1: {a['retention_d1_mature_pct']:>5.2f}% | "
            f"D7: {a['retention_d7_mature_pct']:>5.2f}% | D14: {a['retention_d14_mature_pct']:>5.2f}%"
        )

    # Sanity check arithmetic consistency of mature D1
    a1, a0 = auth["authorized_initial"], auth["guest_initial"]
    w_d1 = (
        a1["mature_users"] * a1["retention_d1_mature_pct"]
        + a0["mature_users"] * a0["retention_d1_mature_pct"]
    ) / (a1["mature_users"] + a0["mature_users"])
    print(f"    • Проверка согласованности зрелой когорты: взвеш. D1 = {w_d1:.2f}% vs общий D1 = {ret['D1_pct']:.2f}%")
    print("=" * 92)

    metrics_path = os.path.join(output_dir, "funnel_retention_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=150)
    fig.patch.set_facecolor("white")

    steps_short = [
        "1. Поиск\n(SearchInfo)",
        "2. Просмотр\nкарточки (>=1)",
        "3. Запрос телефона\n(PhoneRequest)",
    ]
    users_vals = [s["users"] for s in res["funnel_steps"]]
    s1_total = res["funnel_steps"][0]["users"]
    bars = axes[0].barh(steps_short[::-1], users_vals[::-1], color=["#2f855a", "#3182ce", "#2b6cb0"])
    axes[0].set_title(
        f"Хронологическая воронка CJM (N = {fmt_int(s1_total)} польз.)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Количество пользователей")
    for bar, s in zip(bars, res["funnel_steps"][::-1]):
        axes[0].text(
            bar.get_width() + 1400,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt_int(s['users'])} (шаг: {s['step_cr_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, max(users_vals) * 1.48)
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)

    seg_names = [s["segment"].replace(" | ", "\n") for s in res["segments"]]
    cr_vals = [s["overall_cr_pct"] for s in res["segments"]]
    d7_vals = [s["retention_d7_mature_pct"] for s in res["segments"]]
    x = np.arange(len(seg_names))
    w = 0.36
    b_cr = axes[1].bar(x - w / 2, cr_vals, width=w, label="Сквозная CR в контакт (%)", color="#2b6cb0")
    b_d7 = axes[1].bar(x + w / 2, d7_vals, width=w, label="Retention D7 зрелой когорты (%)", color="#38a169")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(seg_names, fontsize=8.5)
    axes[1].set_ylim(0, max(max(cr_vals), max(d7_vals)) * 1.28)
    axes[1].set_ylabel("Доля пользователей (%)")
    axes[1].set_title("CR в контакт и Retention D7 (по первичной авторизации)", fontsize=10.5, fontweight="bold")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    for b in list(b_cr) + list(b_d7):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "funnel_retention_dashboard.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
