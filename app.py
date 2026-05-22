import streamlit as st
import pandas as pd
import numpy as np
import datetime
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Cyber Risk Platform", layout="wide")

# Hide streamlit default pages
st.markdown("""
<style>
[data-testid="stSidebarNav"] {display: none;}
</style>
""", unsafe_allow_html=True)

# =========================
# SIDEBAR
# =========================
st.sidebar.title("🔐 Cyber Risk Platform")

menu = st.sidebar.radio(
    "Navigation",
    [
        "📊 Dashboard",
        "⚙️ Simulation",
        "📅 Risk Calendar",
        "🚨 Alerts",
        "📊 Analytics",
        "🧠 Recommendations"
    ]
)

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Paramètres")

traffic = st.sidebar.slider("📡 Trafic réseau", 0, 100, 60)
vulnerabilities = st.sidebar.slider("🐛 Vulnérabilités", 0, 100, 40)
patch_delay = st.sidebar.slider("⏳ Patch delay", 0, 30, 7)
threat = st.sidebar.slider("🔥 Threat level", 0, 100, 50)

event = st.sidebar.selectbox(
    "📅 Contexte",
    ["Normal", "Holiday", "Black Friday", "Major Event"]
)

# =========================
# RISK ENGINE
# =========================
def risk_engine(t, v, p, th, e):
    weights = {
        "Normal": 1.0,
        "Holiday": 1.2,
        "Black Friday": 1.6,
        "Major Event": 1.9
    }

    score = (0.25*t + 0.30*v + 0.20*p*2 + 0.25*th) * weights[e]
    score = np.clip(score, 0, 100)

    if score < 40:
        level = "LOW"
    elif score < 70:
        level = "MEDIUM"
    else:
        level = "HIGH"

    return score, level


score, level = risk_engine(traffic, vulnerabilities, patch_delay, threat, event)

# =========================
# DATA SIMULATION
# =========================
def generate_data(days=30):
    dates = [datetime.date.today() + datetime.timedelta(days=i) for i in range(days)]
    risks = []

    for i in range(days):
        s, _ = risk_engine(
            traffic + np.random.randint(-10, 10),
            vulnerabilities + np.random.randint(-10, 10),
            patch_delay,
            threat + np.random.normal(0, 8),
            event
        )
        risks.append(s)

    df = pd.DataFrame({"Date": dates, "Risk": risks})
    df["Date"] = pd.to_datetime(df["Date"])

    return df


df = generate_data()

# =========================
# DASHBOARD
# =========================
if menu == "📊 Dashboard":

    st.title("📊 Cyber Risk Intelligence Dashboard")

    # =========================
    # FILTRES INTERACTIFS
    # =========================
    st.sidebar.subheader("📊 Dashboard Filters")

    date_range = st.sidebar.slider(
        "Sélection période",
        0, len(df)-1, (0, len(df)-1)
    )

    filtered_df = df.iloc[date_range[0]:date_range[1]]

    # =========================
    # KPI CARDS
    # =========================
    st.markdown("### 📌 Key Risk Indicators")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("🎯 Current Risk", f"{score:.2f}")
    c2.metric("📈 Max Risk", f"{filtered_df['Risk'].max():.2f}")
    c3.metric("📉 Min Risk", f"{filtered_df['Risk'].min():.2f}")
    c4.metric("📊 Avg Risk", f"{filtered_df['Risk'].mean():.2f}")

    st.progress(score / 100)

    # =========================
    # RISK TREND (INTERACTIF)
    # =========================
    st.markdown("---")
    st.subheader("📈 Risk Evolution & Trend")

    filtered_df["Rolling"] = filtered_df["Risk"].rolling(5).mean()

    fig, ax = plt.subplots()

    ax.plot(filtered_df["Date"], filtered_df["Risk"], label="Risk")
    ax.plot(filtered_df["Date"], filtered_df["Rolling"], "--", label="Trend")

    ax.fill_between(
        filtered_df["Date"],
        filtered_df["Risk"],
        where=filtered_df["Risk"] > 75,
        color="red",
        alpha=0.3,
        label="Critical Zone"
    )

    ax.legend()
    st.pyplot(fig)

    # =========================
    # RISK DISTRIBUTION
    # =========================
    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Risk Distribution")

        fig2, ax2 = plt.subplots()
        sns.histplot(filtered_df["Risk"], bins=20, kde=True, ax=ax2)
        st.pyplot(fig2)

    with col2:
        st.subheader("📉 Risk Levels")

        bins = pd.cut(
            filtered_df["Risk"],
            bins=[0, 40, 70, 100],
            labels=["Low", "Medium", "High"]
        )

        dist = bins.value_counts()

        fig3, ax3 = plt.subplots()
        dist.plot(kind="bar", ax=ax3)
        st.pyplot(fig3)

    # =========================
    # HEATMAP (INTENSITÉ)
    # =========================
    st.markdown("---")
    st.subheader("🔥 Risk Heatmap (Intensity Over Time)")

    temp = filtered_df.copy()
    temp["Day"] = temp["Date"].dt.day
    temp["Month"] = temp["Date"].dt.month

    pivot = temp.pivot(index="Month", columns="Day", values="Risk").fillna(0)

    fig4, ax4 = plt.subplots(figsize=(12, 4))
    sns.heatmap(pivot, cmap="coolwarm", ax=ax4)

    st.pyplot(fig4)

    # =========================
    # TOP CRITICAL DAYS
    # =========================
    st.markdown("---")
    st.subheader("🚨 Top Critical Days")

    top_days = filtered_df.sort_values(by="Risk", ascending=False).head(5)

    for _, row in top_days.iterrows():
        st.error(f"{row['Date'].date()} → Risk: {row['Risk']:.2f}")

    # =========================
    # INTERACTIVE EXPLORER
    # =========================
    st.markdown("---")
    st.subheader("🔍 Explore a Specific Day")

    selected_date = st.selectbox(
        "Choisir une date",
        filtered_df["Date"]
    )

    selected_data = filtered_df[filtered_df["Date"] == selected_date]

    if not selected_data.empty:
        r = selected_data.iloc[0]["Risk"]

        st.write(f"📅 Date: {selected_date.date()}")
        st.write(f"📊 Risk Score: {r:.2f}")

        if r > 75:
            st.error("🔴 Critical Risk Day")
        elif r > 50:
            st.warning("🟡 Medium Risk")
        else:
            st.success("🟢 Low Risk")

    # =========================
    # SMART INSIGHTS
    # =========================
    st.markdown("---")
    st.subheader("🧠 Smart Insights")

    if filtered_df["Risk"].mean() > 70:
        st.error("⚠️ Global risk is critical. Immediate action required.")
    elif filtered_df["Risk"].mean() > 50:
        st.warning("⚠️ Risk is increasing. Monitor closely.")
    else:
        st.success("✅ Risk level is stable.")

# =========================
# SIMULATION
# =========================
elif menu == "⚙️ Simulation":

    st.title("⚙️ Real-Time Cyber Risk Simulation")

    st.markdown("### 🔴 Simulation en temps réel du risque cyber")

    # Bouton start/stop
    run = st.checkbox("▶️ Lancer la simulation temps réel")

    # Placeholder pour mise à jour dynamique
    chart_placeholder = st.empty()
    metric_placeholder = st.empty()

    # Initial data
    sim_data = []

    if run:

        for i in range(50):  # nombre d’itérations (temps)

            current_time = datetime.datetime.now()

            # Simulation dynamique
            sim_traffic = np.clip(traffic + np.random.normal(0, 8), 0, 100)
            sim_vuln = np.clip(vulnerabilities + np.random.normal(0, 6), 0, 100)
            sim_threat = np.clip(threat + np.random.normal(0, 10), 0, 100)

            sim_score, sim_level = risk_engine(
                sim_traffic,
                sim_vuln,
                patch_delay,
                sim_threat,
                event
            )

            sim_data.append({
                "Time": current_time,
                "Risk": sim_score
            })

            df_sim = pd.DataFrame(sim_data)

            # =========================
            # METRICS LIVE
            # =========================
            with metric_placeholder.container():

                c1, c2, c3 = st.columns(3)

                c1.metric("⏱ Heure", current_time.strftime("%H:%M:%S"))
                c2.metric("🎯 Risk Score", f"{sim_score:.2f}")
                c3.metric("🚨 Level", sim_level)

            # =========================
            # LIVE CHART
            # =========================
            with chart_placeholder.container():

                fig, ax = plt.subplots()

                ax.plot(df_sim["Time"], df_sim["Risk"], color="blue")

                # zone critique
                ax.fill_between(
                    df_sim["Time"],
                    df_sim["Risk"],
                    where=df_sim["Risk"] > 75,
                    color="red",
                    alpha=0.3
                )

                ax.set_title("Real-Time Risk Evolution")

                st.pyplot(fig)

            # Pause pour effet temps réel
            import time
            time.sleep(1)

    else:
        st.info("Activez la simulation avec la checkbox ci-dessus")

# =========================
# RISK CALENDAR
# =========================
elif menu == "📅 Risk Calendar":

    st.title("📅 Cyber Risk Calendar (Enterprise View)")

    # =========================
    # SELECT DATE
    # =========================
    col1, col2 = st.columns(2)

    current_year = col1.selectbox("Year", list(range(2024, 2031)), index=2)
    current_month = col2.selectbox(
        "Month",
        list(range(1, 13)),
        format_func=lambda x: datetime.date(2023, x, 1).strftime("%B")
    )

    # =========================
    # GENERATE FULL MONTH CALENDAR
    # =========================
    start = datetime.date(current_year, current_month, 1)
    end = (start.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)

    all_days = pd.date_range(start, end - datetime.timedelta(days=1))

    cal_df = pd.DataFrame({"Date": all_days})

    # =========================
    # GENERATE DYNAMIC RISK + ATTACKS
    # =========================
    n = len(cal_df)

    risk_values = []
    attack_flag = []

    for i in range(n):

        base_risk, _ = risk_engine(
            traffic + np.random.randint(-10, 10),
            vulnerabilities + np.random.randint(-10, 10),
            patch_delay,
            threat + np.random.normal(0, 10),
            event
        )

        # random attack simulation
        if np.random.rand() < 0.15:
            base_risk += np.random.uniform(15, 30)
            attack_flag.append(1)
        else:
            attack_flag.append(0)

        risk_values.append(np.clip(base_risk, 0, 100))

    cal_df["Risk"] = risk_values
    cal_df["Attack"] = attack_flag
    cal_df["Day"] = cal_df["Date"].dt.day
    cal_df["Weekday"] = cal_df["Date"].dt.weekday

    # =========================
    # CREATE CALENDAR GRID
    # =========================
    st.subheader("📆 Monthly Calendar View")

    weeks = []
    week = [""] * 7

    for _, row in cal_df.iterrows():
        wd = row["Weekday"]

        week[wd] = (row["Day"], row["Risk"], row["Attack"])

        if wd == 6:
            weeks.append(week)
            week = [""] * 7

    weeks.append(week)

    # =========================
    # DISPLAY CALENDAR
    # =========================
    days_name = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    cols = st.columns(7)
    for i, d in enumerate(days_name):
        cols[i].markdown(f"**{d}**")

    for week in weeks:
        cols = st.columns(7)

        for i, day in enumerate(week):

            if day == "":
                cols[i].write("")
            else:
                d, risk, atk = day

                # color logic
                if risk > 75:
                    color = "red"
                elif risk > 50:
                    color = "orange"
                else:
                    color = "green"

                attack_icon = "🔥" if atk == 1 else ""

                cols[i].markdown(f"""
                <div style="
                    background-color:{color};
                    padding:10px;
                    border-radius:10px;
                    text-align:center;
                    color:white;
                ">
                    <b>{d}</b><br>
                    {risk:.0f}<br>
                    {attack_icon}
                </div>
                """, unsafe_allow_html=True)

    # =========================
    # CRITICAL PERIODS
    # =========================
    st.markdown("---")
    st.subheader("🚨 Critical Periods Detection")

    critical_days = cal_df[cal_df["Risk"] > 75]

    if not critical_days.empty:
        for _, row in critical_days.iterrows():
            st.error(f"🔴 {row['Date'].date()} → Risk: {row['Risk']:.2f}")
    else:
        st.success("✅ No critical periods detected")

    # =========================
    # ATTACK EVENTS
    # =========================
    st.markdown("---")
    st.subheader("🔥 Detected Cyber Attacks")

    attacks = cal_df[cal_df["Attack"] == 1]

    if not attacks.empty:
        for _, row in attacks.iterrows():
            st.warning(f"Attack detected on {row['Date'].date()} | Risk: {row['Risk']:.2f}")
    else:
        st.success("✅ No attack events")

    # =========================
    # RISK TREND (BONUS)
    # =========================
    st.markdown("---")
    st.subheader("📈 Risk Evolution")

    fig, ax = plt.subplots()
    ax.plot(cal_df["Date"], cal_df["Risk"], label="Risk")

    ax.fill_between(
        cal_df["Date"],
        cal_df["Risk"],
        where=cal_df["Attack"] == 1,
        color='red',
        alpha=0.3,
        label="Attack"
    )

    ax.legend()
    st.pyplot(fig)


# =========================
# ALERTS
# =========================
elif menu == "🚨 Alerts":

    st.title("🚨 Advanced Cyber Alerts Center")

    n = len(df)

    # =========================
    # SIMULATION ATTACKS (REBUILD for consistency)
    # =========================
    np.random.seed(42)
    attack = np.zeros(n)

    attack_info = []

    for i in range(3):
        start = np.random.randint(0, n-5)
        duration = np.random.randint(2, 6)

        for d in range(duration):
            idx = start + d
            attack[idx] = 1

            attack_info.append({
                "Date": df["Date"].iloc[idx],
                "Attack_ID": f"ATK-{i+1}",
                "Type": np.random.choice(["DDoS", "Phishing", "Ransomware", "Malware"]),
                "Severity": np.random.choice(["Medium", "High", "Critical"]),
                "RiskScore": df["Risk"].iloc[idx],
                "Main_Factor": np.random.choice(["Traffic", "Vulnerabilities", "Threat"]),
                "Description": "Suspicious anomalous activity detected",
            })

    alert_df = pd.DataFrame(attack_info)

    # =========================
    # GLOBAL STATS
    # =========================
    st.subheader("📊 Alerts Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Alerts", len(alert_df))
    col2.metric("Critical Alerts", (alert_df["Severity"] == "Critical").sum())
    col3.metric("Attack Periods", int(np.sum(attack)))

    # =========================
    # ALERT TABLE
    # =========================
    st.subheader("📋 Detailed Alerts Table")

    st.dataframe(alert_df.sort_values(by="Date"))

    # =========================
    # ALERT VISUAL TIMELINE
    # =========================
    st.subheader("📈 Attack Timeline")

    fig, ax = plt.subplots()
    ax.plot(df["Date"], df["Risk"], label="Risk")

    ax.scatter(
        alert_df["Date"],
        alert_df["RiskScore"],
        color="red",
        label="Alerts"
    )

    ax.legend()
    ax.set_title("Attacks & Alerts Timeline")

    st.pyplot(fig)

    # =========================
    # SEVERITY DISTRIBUTION
    # =========================
    st.subheader("📊 Severity Distribution")

    fig2, ax2 = plt.subplots()
    sns.countplot(x="Severity", data=alert_df, ax=ax2)

    st.pyplot(fig2)

    # =========================
    # ATTACK TYPE DISTRIBUTION
    # =========================
    st.subheader("🎯 Attack Types")

    fig3, ax3 = plt.subplots()
    alert_df["Type"].value_counts().plot(kind="pie", autopct='%1.1f%%', ax=ax3)

    st.pyplot(fig3)

# =========================
# ANALYTICS (DYNAMIQUE)
# =========================
elif menu == "📊 Analytics":

    st.title("📊 Advanced Cyber Analytics")

    n = len(df)

    # ===== VARIABLES DYNAMIQUES =====
    traffic_series = np.clip(traffic + np.random.normal(0, 10, n), 0, 100)
    vuln_series = np.clip(vulnerabilities + np.random.normal(0, 8, n), 0, 100)
    patch_series = np.clip(patch_delay + np.random.normal(0, 2, n), 0, 30)
    threat_series = np.clip(threat + np.random.normal(0, 12, n), 0, 100)

    # ===== ATTACK PERIODS =====
    attack = np.zeros(n)

    for _ in range(3):
        start = np.random.randint(0, n-5)
        duration = np.random.randint(2, 6)
        attack[start:start+duration] = 1

        threat_series[start:start+duration] += np.random.uniform(15, 30)
        vuln_series[start:start+duration] += np.random.uniform(10, 20)

    # ===== DATA =====
    data = pd.DataFrame({
        "Traffic": traffic_series,
        "Vulnerabilities": vuln_series,
        "PatchDelay": patch_series,
        "Threat": threat_series,
        "Attack": attack,
        "Risk": df["Risk"]
    })

    # ===== CORRELATION =====
    st.subheader("🔗 Correlation Matrix")

    fig_corr, ax_corr = plt.subplots()
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm", ax=ax_corr)
    st.pyplot(fig_corr)

    # ===== LINEAR REGRESSION =====
    st.subheader("📈 Linear Regression")

    X = data.drop("Risk", axis=1)
    y = data["Risk"]

    model = LinearRegression()
    model.fit(X, y)

    coef_df = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": model.coef_
    })

    st.dataframe(coef_df)

    pred = model.predict(X)

    fig_lin, ax_lin = plt.subplots()
    ax_lin.scatter(y, pred)
    ax_lin.set_title("Linear Regression")
    st.pyplot(fig_lin)

    # ===== POLYNOMIAL =====
    st.subheader("📊 Polynomial Regression")

    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X)

    model_poly = LinearRegression()
    model_poly.fit(X_poly, y)

    pred_poly = model_poly.predict(X_poly)

    fig_poly, ax_poly = plt.subplots()
    ax_poly.scatter(y, pred_poly, color='green')
    ax_poly.set_title("Polynomial Regression")
    st.pyplot(fig_poly)

    # ===== PERFORMANCE =====
    r2_lin = r2_score(y, pred)
    r2_poly = r2_score(y, pred_poly)

    c1, c2 = st.columns(2)
    c1.metric("R² Linear", f"{r2_lin:.3f}")
    c2.metric("R² Polynomial", f"{r2_poly:.3f}")

    # ===== ATTACK VISUAL =====
    st.subheader("🚨 Attack Periods")

    fig_attack, ax_attack = plt.subplots()
    ax_attack.plot(df["Date"], df["Risk"], label="Risk")

    ax_attack.fill_between(
        df["Date"],
        df["Risk"],
        where=attack == 1,
        color="red",
        alpha=0.3,
        label="Attack"
    )

    ax_attack.legend()
    st.pyplot(fig_attack)

# =========================
# RECOMMENDATIONS
# =========================
elif menu == "🧠 Recommendations":

    st.title("🧠 Cyber Risk Executive Report")

    st.markdown("### 📄 Résumé global du risque")

    avg_risk = df["Risk"].mean()
    max_risk = df["Risk"].max()
    min_risk = df["Risk"].min()

    st.write(f"📊 Risk moyen : **{avg_risk:.2f}**")
    st.write(f"📈 Risque maximum : **{max_risk:.2f}**")
    st.write(f"📉 Risque minimum : **{min_risk:.2f}**")

    # =========================
    # CRITICAL PERIODS
    # =========================
    st.markdown("---")
    st.subheader("🚨 Analyse des périodes critiques")

    critical_days = df[df["Risk"] > 75]

    if not critical_days.empty:
        st.error(f"{len(critical_days)} jours critiques détectés")

        for _, row in critical_days.iterrows():
            st.write(f"🔴 {row['Date'].date()} → Risk: {row['Risk']:.2f}")
    else:
        st.success("✅ Aucune période critique")

    # =========================
    # ALERT SUMMARY
    # =========================
    st.markdown("---")
    st.subheader("🚨 Synthèse des alertes")

    high = (df["Risk"] > 75).sum()
    medium = ((df["Risk"] > 50) & (df["Risk"] <= 75)).sum()

    st.write(f"🔴 Alertes critiques : {high}")
    st.write(f"🟡 Alertes moyennes : {medium}")

    # =========================
    # RISK DRIVERS
    # =========================
    st.markdown("---")
    st.subheader("📊 Facteurs de risque")

    factors = pd.DataFrame({
        "Facteur": ["Traffic", "Vulnérabilités", "Patch Delay", "Threat"],
        "Valeur": [traffic, vulnerabilities, patch_delay, threat]
    })

    dominant_factor = factors.sort_values(by="Valeur", ascending=False).iloc[0]

    st.write(f"⚠️ Facteur dominant : **{dominant_factor['Facteur']}**")

    # =========================
    # GLOBAL INTERPRETATION
    # =========================
    st.markdown("---")
    st.subheader("📌 Interprétation globale")

    if avg_risk > 70:
        st.error("""
        🔴 Niveau de risque global CRITIQUE
        
        L’infrastructure est fortement exposée aux cyberattaques.
        Plusieurs indicateurs montrent une vulnérabilité élevée.
        """)
    elif avg_risk > 50:
        st.warning("""
        🟡 Niveau de risque MODÉRÉ
        
        Des risques significatifs existent et nécessitent une surveillance renforcée.
        """)
    else:
        st.success("""
        🟢 Niveau de risque FAIBLE
        
        L’environnement est globalement maîtrisé avec peu de signaux critiques.
        """)

    # =========================
    # ACTION PLAN
    # =========================
    st.markdown("---")
    st.subheader("🛠️ Plan d'action recommandé")

    if score > 70:
        st.error("""
        🔴 Actions prioritaires :
        - Appliquer immédiatement les correctifs de sécurité
        - Activer une surveillance SOC 24/7
        - Restreindre les accès critiques
        - Analyser les logs en temps réel
        """)

    elif score > 50:
        st.warning("""
        🟡 Actions recommandées :
        - Prioriser la correction des vulnérabilités
        - Surveiller les activités réseau
        - Mettre à jour les systèmes de détection
        """)

    else:
        st.success("""
        🟢 Actions standards :
        - Maintenir les mises à jour
        - Continuer la surveillance
        - Effectuer des audits réguliers
        """)

    # =========================
    # FUTURE RISK PROJECTION
    # =========================
    st.markdown("---")
    st.subheader("📈 Projection du risque")

    future_trend = df["Risk"].rolling(5).mean().iloc[-1]

    st.write(f"Tendance future estimée : **{future_trend:.2f}**")

    if future_trend > avg_risk:
        st.warning("⚠️ Risque en augmentation")
    else:
        st.success("✅ Risque stable ou en baisse")

    # =========================
    # FINAL REPORT
    # =========================
    st.markdown("---")
    st.subheader("📄 Conclusion exécutive")

    st.write(f"""
    Ce rapport montre que l’organisation présente un niveau de risque **{level}**.
    
    - Le risque moyen est de **{avg_risk:.2f}**
    - Le pic de risque atteint **{max_risk:.2f}**
    - Le principal facteur de risque est **{dominant_factor['Facteur']}**
    
    👉 Recommandation globale :
    Adapter les mesures de sécurité en fonction du niveau de risque détecté et renforcer
    la surveillance pendant les périodes critiques identifiées.
    """)