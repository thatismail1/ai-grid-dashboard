"""EN/TR labels. t(key) returns the label in the language chosen in the sidebar."""
import streamlit as st

LABELS = {
    "app_title": ("AI Data Centres & the Turkish Grid", "Yapay Zekâ Veri Merkezleri ve Türkiye Şebekesi"),
    "overview": ("Overview", "Genel Bakış"),
    "explorer": ("Grid Explorer", "Şebeke Gezgini"),
    "carbon": ("Grid & carbon", "Şebeke ve karbon"),
    "load": ("Data-centre load", "Veri merkezi yükü"),
    "scheduler": ("Scheduler lab", "Zamanlayıcı laboratuvarı"),
    "national": ("National scale", "Ulusal ölçek"),
    "fleets": ("Fleet strategies", "Filo stratejileri"),
    "energy": ("Energy measurements", "Enerji ölçümleri"),
    "methods": ("Methods & assumptions", "Yöntem ve varsayımlar"),
    "how": ("How to read this", "Nasıl okunur"),
    "language": ("Language", "Dil"),
    "fleet": ("Fleet", "Filo"),
    "strategy": ("Strategy", "Strateji"),
    "hour": ("Hour of 2025", "2025 saati"),
    "layers": ("Map layers", "Harita katmanları"),
    "lines": ("Transmission lines", "İletim hatları"),
    "nodes": ("Grid nodes (hosting capacity)", "Şebeke düğümleri (barındırma kapasitesi)"),
    "dcs": ("AI data centres", "Yapay zekâ veri merkezleri"),
    "gen": ("Generation by node", "Düğüm bazında üretim"),
    "heat": ("Heat layer", "Isı katmanı"),
    "style": ("Map style", "Harita stili"),
    "view": ("Line colour shows", "Hat rengi gösterir"),
    "now": ("Selected hour", "Seçili saat"),
    "worst": ("Annual max loading", "Yıllık en yüksek yüklenme"),
    "h90": ("Hours over 90%", "%90 üstü saatler"),
    "play": ("▶ Play day", "▶ Günü oynat"),
    "stop": ("■ Stop", "■ Durdur"),
    "tour": ("🎬 Guided tour", "🎬 Rehberli tur"),
    "compare": ("Compare mode", "Karşılaştırma modu"),
    "custom": ("custom", "özel"),
    "total_gw": ("AI fleet", "YZ filosu"),
    "overload_h": ("Overloaded hours / yr", "Aşırı yüklü saat / yıl"),
    "overload_mwh": ("Overload energy", "Aşırı yük enerjisi"),
    "max_load": ("Max line loading", "En yüksek hat yüklenmesi"),
    "battery": ("Battery needed", "Gereken batarya"),
    "cost_co2": ("Cost / CO₂", "Maliyet / CO₂"),
    "stressed": ("Most stressed lines", "En zorlanan hatlar"),
    "summary": ("Download results summary", "Sonuç özetini indir"),
}
STRATEGY_LABELS = {
    "unscheduled": ("Unscheduled", "Planlamasız"),
    "location-aware": ("Location-aware scheduling", "Konum farkındalıklı planlama"),
    "moving-work": ("+ move work between sites", "+ işleri sahalar arası taşı"),
    "request-routing": ("+ route user requests", "+ kullanıcı isteklerini yönlendir"),
}
FLEET_LABELS = {
    "west-heavy": ("West-heavy (4 GW west)", "Batı ağırlıklı (4 GW batı)"),
    "mixed": ("Mixed (3 GW west, 2 GW east)", "Karma (3 GW batı, 2 GW doğu)"),
    "hosting-based": ("Hosting-based siting (greedy)", "Kapasiteye göre yerleşim (açgözlü)"),
    "optimal": ("Optimal siting (MILP)", "Optimal yerleşim (MILP)"),
    "optimal-n1": ("N-1-aware optimal siting (MILP)", "N-1 duyarlı optimal yerleşim (MILP)"),
    "custom": ("Custom fleet", "Özel filo"),
}


def lang() -> int:
    return 1 if st.session_state.get("lang", "EN") == "TR" else 0


def t(key: str) -> str:
    return LABELS.get(key, (key, key))[lang()]


def strategy(key: str) -> str:
    return STRATEGY_LABELS[key][lang()]


def fleet(key: str) -> str:
    return FLEET_LABELS[key][lang()]
