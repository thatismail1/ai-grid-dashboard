"""Overview: the whole story in 30 seconds."""
import plotly.graph_objects as go
import streamlit as st

from lib import i18n
from lib.data import csv
from lib.theme import AFTER, BEFORE, CARBON, COST, STRESS, chart

TR = i18n.lang() == 1
st.title("⚡ " + i18n.t("app_title"))
st.markdown(
    "<div class='takeaway'>" + (
        "Modellenen 2025 şebekesinde 5 GW'lık yapay zekâ filosu, <b>optimal yerleştirilirse</b> hiçbir hattı aşırı "
        "yüklemiyor. <b>Şebeke bilgisiyle planlama</b> ayrıca maliyeti ve tahmini CO₂'yi düşürüyor."
        if TR else
        "In the modelled 2025 grid, a 5 GW AI fleet overloads no line if it is <b>sited optimally</b>. "
        "<b>Grid-aware scheduling</b> then also lowers cost and estimated CO₂.") + "</div>",
    unsafe_allow_html=True)

hourly, hosting = csv("hourly.csv"), csv("hosting_capacity.csv")
eq = csv("equal_service_optimal.csv")
mef_gap = (1 - hourly["mef"].mean() / hourly["aef"].mean()) * 100 if hourly is not None else 26
rec = eq[eq["case"].str.startswith("equal service")].iloc[0] if eq is not None else None
EQ_HELP = ("5 GW fleet at the optimal sites, full year 2025, relative to unscheduled operation. All AI work is done, "
           "nothing is shortened. If reasoning may be shortened by up to 50%: −3.4% cost, −4.4% CO₂."
           if not TR else
           "Optimal sahalardaki 5 GW filo, 2025'in tamamı, planlamasız işletmeye göre. Tüm iş yapılır, hiçbir şey "
           "kısaltılmaz. Akıl yürütme %50'ye kadar kısaltılabilirse: maliyet −%3,4, CO₂ −%4,4.")
ist = hosting[hosting["node"].str.startswith("ISTANBUL")]["hosting_mw"] if hosting is not None else None

c = st.columns(3)
c[0].metric("Marginal vs average carbon" if not TR else "Marjinal ve ortalama karbon", f"−{mef_gap:.0f}%",
            help="Extra AI load in Turkey is met mostly by dam hydro and gas, so its marginal emission factor is "
                 "below the grid average (2025 EPIAS data).")
c[1].metric("Cost, same AI service" if not TR else "Maliyet, aynı hizmet",
            f"{rec['cost_chg_pct']:+.1f}%" if rec is not None else "−1.7%",
            help=EQ_HELP)
c[2].metric("Marginal CO₂, same service" if not TR else "Marjinal CO₂, aynı hizmet",
            f"{rec['co2_marginal_chg_pct']:+.1f}%" if rec is not None else "−2.8%", help=EQ_HELP)
c = st.columns(3)
c[0].metric("AI hosting capacity, Istanbul (median node)" if not TR else "İstanbul barındırma kapasitesi (medyan düğüm)",
            f"{ist.median():,.0f} MW" if ist is not None and len(ist) else "~230 MW",
            help=(f"{(ist <= 250).sum()} of {len(ist)} Istanbul nodes can host 250 MW or less; range "
                  f"{ist.min():,.0f}–{ist.max():,.0f} MW." if ist is not None and len(ist) else None))
c[1].metric("AI hosting capacity, best node" if not TR else "En iyi düğüm barındırma kapasitesi",
            f"{hosting['hosting_mw'].max() / 1000:.1f} GW" if hosting is not None else "3.2 GW",
            help=f"Node: {hosting.loc[hosting['hosting_mw'].idxmax(), 'node']}" if hosting is not None else None)
c[2].metric("5 GW fleet, optimal siting" if not TR else "5 GW filo, optimal yerleşim",
            "0 overloads" if not TR else "0 aşırı yük",
            help="Modelled, all lines in service: Bilkent 116-node grid, full year 2025, no battery. Holds with and without "
                 "scheduling.")

st.markdown("#### " + ("How it works" if not TR else "Nasıl çalışır"))
steps = (["2025 grid data<br><b>EPİAŞ</b>", "Marginal carbon<br><b>per hour</b>", "AI load model<br><b>BurstGPT · ERA5</b>",
          "Scheduler<br><b>cost · carbon · stress</b>", "Turkish grid<br><b>116 nodes · PTDF</b>",
          "Siting + scheduling<br><b>zero overloads</b>"] if not TR else
         ["2025 şebeke verisi<br><b>EPİAŞ</b>", "Saatlik<br><b>marjinal karbon</b>", "YZ yük modeli<br><b>BurstGPT · ERA5</b>",
          "Zamanlayıcı<br><b>maliyet · karbon · stres</b>", "Türkiye şebekesi<br><b>116 düğüm · PTDF</b>",
          "Yerleşim + planlama<br><b>sıfır aşırı yük</b>"])
st.markdown("<div class='flow'>" + " <b>→</b> ".join(f"<div>{s}</div>" for s in steps) + "</div>",
            unsafe_allow_html=True)

st.markdown("#### " + ("The story in four steps" if not TR else "Dört adımda hikâye"))
left, right = st.columns([3, 2])
with left:
    st.markdown("""
1. **Average carbon misleads.** Coal runs flat; extra load is met by dam hydro and gas. Marginal CO₂ is about a
   quarter below the average — and scheduling on the average *raises* grid stress.
2. **Cost, carbon and stress conflict.** The cheapest, cleanest and least-stressed hours differ on almost every
   day. Balanced weights get ≥ 75% of the best possible gain on all three.
3. **Location decides the grid impact.** With a 10% security margin, Istanbul nodes host only ~50–250 MW of AI; the best nodes over 2 GW.
4. **Siting comes first, scheduling second.** Optimal siting alone gives zero modelled overloads for 5 GW, with lines
   limited to 90% of rating. Scheduling cannot fully repair a bad location, but with the same AI service it lowers cost
   by 1.7% and estimated marginal CO₂ by 2.8% relative to unscheduled operation.
""" if not TR else """
1. **Ortalama karbon yanıltır.** Kömür sabit çalışır; ek yükü barajlı hidro ve gaz karşılar. Marjinal CO₂ ortalamanın
   yaklaşık dörtte biri kadar altında — ortalamaya göre planlamak şebeke stresini *artırır*.
2. **Maliyet, karbon ve stres çatışır.** En ucuz, en temiz ve en az stresli saatler neredeyse her gün farklıdır.
   Dengeli ağırlıklar üç hedefte de en iyi kazancın ≥ %75'ini sağlar.
3. **Konum şebeke etkisini belirler.** %10 güvenlik payıyla İstanbul düğümleri ~50–250 MW, en iyi düğümler 2 GW üzeri YZ yükü taşıyabilir.
4. **Önce yerleşim, sonra planlama.** Hatlar kapasitenin %90'ıyla sınırlıyken optimal yerleşim tek başına 5 GW için
   modelde sıfır aşırı yük verir. Planlama kötü bir konumu tam düzeltemez; ama aynı yapay zekâ hizmetiyle, planlamasız
   işletmeye göre maliyeti %1,7, tahmini marjinal CO₂'yi %2,8 düşürür.
""")
with right:
    rows = []
    for f, lab in [("west-heavy", "West-heavy"), ("mixed", "Mixed"), ("hosting-based", "Greedy siting"), ("optimal", "Optimal siting")]:
        g = csv(f"bilkent_{f}_geo_shift.csv")
        if g is not None:
            rows.append((lab, g["overload_mwh"].iloc[0], g["overload_mwh"].iloc[-1]))
    if rows:
        fig = go.Figure()
        fig.add_bar(x=[r[0] for r in rows], y=[r[1] for r in rows], name="unscheduled", marker_color=BEFORE)
        fig.add_bar(x=[r[0] for r in rows], y=[r[2] for r in rows], name="grid-aware", marker_color=AFTER)
        fig.update_layout(title="Overload energy of a 5 GW AI fleet, MWh/yr", barmode="group", yaxis_title="MWh")
        chart(fig, 330)

st.caption("Use **Grid Explorer** for the interactive map and the guided tour. Data: EPİAŞ 2025, BurstGPT, ERA5, "
           "Bilkent 116-node Turkish grid. See **Methods & assumptions** for limitations." if not TR else
           "Etkileşimli harita ve rehberli tur için **Şebeke Gezgini**'ni kullanın. Kısıtlar için **Yöntem ve "
           "varsayımlar** sayfasına bakın.")
_ = (COST, CARBON, STRESS)
