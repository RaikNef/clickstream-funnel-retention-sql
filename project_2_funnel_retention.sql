-- ============================================================================
-- ПРЕДОБРАБОТКА КЛИКСТРИМА (EDA & DQ), ХРОНОЛОГИЧЕСКАЯ ВОРОНКА CJM И
-- КОГОРТНЫЙ RETENTION (D1/D3/D7/D14) НА СХЕМЕ REL-AVITO
-- Таблицы: SearchInfo, VisitStream, PhoneRequestsStream, AdsInfo, UserInfo
-- СУБД: PostgreSQL / DuckDB
-- Автор: Нефедов Родион (GitHub: github.com/RaikNef)
-- ============================================================================

WITH
-- 1. Выявление аномальных бот-IP (>99.95% перцентиля просмотров карточек с одного IPID)
ip_activity_stats AS (
    SELECT
        IPID,
        COUNT(*) AS ip_views_cnt
    FROM VisitStream
    WHERE IPID IS NOT NULL
    GROUP BY IPID
),

ip_threshold AS (
    SELECT
        PERCENTILE_CONT(0.9995) WITHIN GROUP (ORDER BY ip_views_cnt) AS p9995_views
    FROM ip_activity_stats
),

bot_ip_blacklist AS (
    SELECT
        s.IPID
    FROM ip_activity_stats s
    CROSS JOIN ip_threshold t
    WHERE s.ip_views_cnt > t.p9995_views
),

-- 2. Очистка потока поисковых сессий (отсев пустых UserID, бот-IP и дребезга < 3 сек)
clean_searches AS (
    SELECT
        UserID,
        SearchID,
        SearchDate AS event_ts,
        CAST(SearchDate AS DATE) AS event_date,
        IsUserLoggedOn,
        CategoryID,
        LocationID
    FROM (
        SELECT
            s.UserID,
            s.SearchID,
            s.SearchDate,
            s.IsUserLoggedOn,
            s.CategoryID,
            s.LocationID,
            LAG(s.SearchDate) OVER (
                PARTITION BY s.UserID, s.CategoryID
                ORDER BY s.SearchDate ASC, s.SearchID ASC
            ) AS prev_search_ts
        FROM SearchInfo s
        LEFT JOIN bot_ip_blacklist b ON s.IPID = b.IPID
        WHERE s.UserID IS NOT NULL
          AND b.IPID IS NULL
    ) annotated_s
    WHERE prev_search_ts IS NULL
       OR EXTRACT(EPOCH FROM (SearchDate - prev_search_ts)) >= 3
),

-- 3. Очистка кликстрима просмотров карточек (отсев бот-IP и дублей кликов < 3 сек)
clean_visits AS (
    SELECT
        UserID,
        AdID,
        ViewDate AS event_ts,
        CAST(ViewDate AS DATE) AS event_date
    FROM (
        SELECT
            v.UserID,
            v.AdID,
            v.ViewDate,
            LAG(v.ViewDate) OVER (
                PARTITION BY v.UserID, v.AdID
                ORDER BY v.ViewDate ASC
            ) AS prev_view_ts
        FROM VisitStream v
        LEFT JOIN bot_ip_blacklist b ON v.IPID = b.IPID
        WHERE v.UserID IS NOT NULL
          AND b.IPID IS NULL
    ) annotated_v
    WHERE prev_view_ts IS NULL
       OR EXTRACT(EPOCH FROM (ViewDate - prev_view_ts)) >= 3
),

-- 4. Очистка запросов контакта продавца (+ валидные цены объявлений)
clean_phone_requests AS (
    SELECT
        p.UserID,
        p.AdID,
        p.PhoneRequestDate AS event_ts,
        CAST(p.PhoneRequestDate AS DATE) AS event_date,
        CASE
            WHEN a.Price BETWEEN 100 AND 500000 THEN a.Price
            ELSE NULL
        END AS clean_ad_price_rub
    FROM (
        SELECT
            pr.UserID,
            pr.AdID,
            pr.PhoneRequestDate,
            LAG(pr.PhoneRequestDate) OVER (
                PARTITION BY pr.UserID, pr.AdID
                ORDER BY pr.PhoneRequestDate ASC
            ) AS prev_phone_ts
        FROM PhoneRequestsStream pr
        LEFT JOIN bot_ip_blacklist b ON pr.IPID = b.IPID
        WHERE pr.UserID IS NOT NULL
          AND b.IPID IS NULL
    ) p
    LEFT JOIN AdsInfo a ON p.AdID = a.AdID
    WHERE p.prev_phone_ts IS NULL
       OR EXTRACT(EPOCH FROM (p.PhoneRequestDate - p.prev_phone_ts)) >= 3
),

-- 5. Первичная поисковая сессия (фиксация initial_is_logged_on без look-ahead bias)
user_first_search AS (
    SELECT
        UserID,
        event_ts AS first_search_ts,
        COALESCE(IsUserLoggedOn, 0) AS initial_is_logged_on
    FROM (
        SELECT
            UserID,
            event_ts,
            IsUserLoggedOn,
            ROW_NUMBER() OVER (
                PARTITION BY UserID
                ORDER BY event_ts ASC, SearchID ASC
            ) AS rn
        FROM clean_searches
    ) ranked_s
    WHERE rn = 1
),

-- 6. Хронологические шаги воронки: Поиск -> Просмотр после поиска -> Контакт после просмотра
user_views_after_search AS (
    SELECT
        v.UserID,
        COUNT(*) AS views_after_search_cnt,
        MIN(v.event_ts) AS first_view_ts
    FROM clean_visits v
    INNER JOIN user_first_search s ON v.UserID = s.UserID
    WHERE v.event_ts >= s.first_search_ts
    GROUP BY v.UserID
),

user_phones_after_view AS (
    SELECT
        p.UserID,
        COUNT(*) AS contacts_cnt,
        MIN(p.event_ts) AS first_contact_ts,
        AVG(p.clean_ad_price_rub) AS avg_contact_price_rub
    FROM clean_phone_requests p
    INNER JOIN user_views_after_search v ON p.UserID = v.UserID
    WHERE p.event_ts >= v.first_view_ts
    GROUP BY p.UserID
),

-- 7. Когортный Retention (D1, D3, D7, D14) на той же базе пользователей витрины
user_daily_activity AS (
    SELECT s.UserID, s.event_date
    FROM clean_searches s
    INNER JOIN UserInfo u ON s.UserID = u.UserID
    UNION
    SELECT v.UserID, v.event_date
    FROM clean_visits v
    INNER JOIN user_first_search fs ON v.UserID = fs.UserID
    INNER JOIN UserInfo u ON v.UserID = u.UserID
    UNION
    SELECT p.UserID, p.event_date
    FROM clean_phone_requests p
    INNER JOIN user_first_search fs ON p.UserID = fs.UserID
    INNER JOIN UserInfo u ON p.UserID = u.UserID
),

user_cohorts AS (
    SELECT
        UserID,
        MIN(event_date) AS cohort_date
    FROM user_daily_activity
    GROUP BY UserID
),

user_retention_flags AS (
    SELECT
        c.UserID,
        c.cohort_date,
        MAX(CASE WHEN (a.event_date - c.cohort_date) = 1  THEN 1 ELSE 0 END) AS ret_d1,
        MAX(CASE WHEN (a.event_date - c.cohort_date) = 3  THEN 1 ELSE 0 END) AS ret_d3,
        MAX(CASE WHEN (a.event_date - c.cohort_date) = 7  THEN 1 ELSE 0 END) AS ret_d7,
        MAX(CASE WHEN (a.event_date - c.cohort_date) = 14 THEN 1 ELSE 0 END) AS ret_d14
    FROM user_cohorts c
    INNER JOIN user_daily_activity a ON c.UserID = a.UserID
    GROUP BY c.UserID, c.cohort_date
),

-- 8. Пользовательская витрина воронки CJM и метрик удержания
user_funnel_mart AS (
    SELECT
        u.UserID,
        u.UserAgentOSID,
        fs.initial_is_logged_on,
        COALESCE(v.views_after_search_cnt, 0) AS views_after_search_cnt,
        COALESCE(p.contacts_cnt, 0) AS contacts_cnt,
        p.avg_contact_price_rub,
        1 AS step_1_search,
        CASE WHEN v.UserID IS NOT NULL THEN 1 ELSE 0 END AS step_2_view_card,
        CASE WHEN p.UserID IS NOT NULL THEN 1 ELSE 0 END AS step_3_phone_contact
    FROM UserInfo u
    INNER JOIN user_first_search fs ON u.UserID = fs.UserID
    LEFT JOIN user_views_after_search v ON u.UserID = v.UserID
    LEFT JOIN user_phones_after_view p ON u.UserID = p.UserID
)

-- Финальная витрина: хронологическая воронка и Retention единой зрелой когорты (cohort_date <= 2015-05-06)
SELECT
    CASE
        WHEN m.initial_is_logged_on >= 1 THEN 'Authorized (Initial)'
        ELSE 'Guest (Initial)'
    END AS user_auth_segment,
    COUNT(m.UserID)                                                        AS s1_search_users,
    SUM(m.step_2_view_card)                                                AS s2_view_users,
    ROUND(100.0 * SUM(m.step_2_view_card) / NULLIF(COUNT(m.UserID), 0), 2) AS step_cr_s1_to_s2_pct,
    SUM(m.step_3_phone_contact)                                            AS s3_contact_users,
    ROUND(100.0 * SUM(m.step_3_phone_contact) / NULLIF(SUM(m.step_2_view_card), 0), 2) AS step_cr_s2_to_s3_pct,
    ROUND(100.0 * SUM(m.step_3_phone_contact) / NULLIF(COUNT(m.UserID), 0), 2) AS overall_cr_pct,
    COUNT(CASE WHEN r.cohort_date <= DATE '2015-05-06' THEN 1 END)         AS mature_cohort_users,
    ROUND(100.0 * AVG(CASE WHEN r.cohort_date <= DATE '2015-05-06' THEN r.ret_d1  END), 2) AS retention_d1_mature_pct,
    ROUND(100.0 * AVG(CASE WHEN r.cohort_date <= DATE '2015-05-06' THEN r.ret_d3  END), 2) AS retention_d3_mature_pct,
    ROUND(100.0 * AVG(CASE WHEN r.cohort_date <= DATE '2015-05-06' THEN r.ret_d7  END), 2) AS retention_d7_mature_pct,
    ROUND(100.0 * AVG(CASE WHEN r.cohort_date <= DATE '2015-05-06' THEN r.ret_d14 END), 2) AS retention_d14_mature_pct,
    ROUND(CAST(AVG(m.avg_contact_price_rub) AS NUMERIC), 2)                AS avg_contacted_ad_price_rub
FROM user_funnel_mart m
LEFT JOIN user_retention_flags r ON m.UserID = r.UserID
GROUP BY 1
ORDER BY s1_search_users DESC;
