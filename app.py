import streamlit as st
import pandas as pd
import json
from xgboost import XGBRegressor

st.set_page_config(
    page_title="BART Ridership Prediction",
    page_icon="🚆",
    layout="wide"
)

# Ekran tasarımı
st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        rgba(5,20,40,0.15),
        rgba(5,20,40,0.35)
    ),
    url('https://upload.wikimedia.org/wikipedia/commons/e/e6/Golden_Gate_Bridge_around_sunset.JPG');
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMain"] {
    display: flex;
    flex-direction: column;
}

.block-container {
    max-width: 1100px;
    margin: auto;
    padding: 32px;
    background: rgba(255,255,255,0.94);
    backdrop-filter: blur(18px);
    border-radius: 28px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.4);
    color: #102a43;
}

h1, h2, h3, label {
    color: #102a43 !important;
}

[data-testid="stWidgetLabel"] p {
    color: #102a43 !important;
    font-weight: 700;
    font-size: 15px;
}

[data-baseweb="select"] > div {
    background: #f0f6fc;
    color: #102a43;
    border: 1px solid #b8cde0;
    border-radius: 12px;
    min-height: 48px;
    box-shadow: 0 3px 8px rgba(0,0,0,0.08);
}

.stButton button {
    background: linear-gradient(120deg, #0077b6, #00b4d8);
    color: white !important;
    border: none;
    border-radius: 12px;
    min-height: 55px;
    width: 100%;
    font-weight: bold;
    box-shadow: 0 6px 18px rgba(0,119,182,0.35);
}

.stButton button p {
    color: white !important;
    font-size: 17px;
}

.stButton button:hover {
    background: linear-gradient(120deg, #023e8a, #0096c7);
}

[data-testid="stImage"] img {
    border-radius: 15px;
    margin: auto;
}

.result {
    background: linear-gradient(135deg, #023e8a, #00b4d8);
    padding: 20px;
    border-radius: 16px;
    text-align: center;
    color: white;
    margin-top: 15px;
    box-shadow: 0 8px 20px rgba(0,119,182,0.3);
}

</style>
""", unsafe_allow_html=True)


# Modeli yükle
model = XGBRegressor()
model.load_model('bart_model.json')

# Model bilgilerini yükle
with open('model_info.json', encoding='utf-8') as f:
    info = json.load(f)


# Başlık
st.markdown("""
<div style="text-align:center;">
    <h1>🚆 BART Yolcu Sayısı Tahmini</h1>
    <p style="color:#52728c;">
        San Francisco • Machine Learning • XGBoost
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

sol, sag = st.columns([1.3, 1], gap="large")

with sol:

    st.subheader("🚉 Yolculuk Bilgileri")

    col1, col2 = st.columns(2)

    with col1:
        origin = st.selectbox("Kalkış İstasyonu", info['origin'])

    with col2:
        destination = st.selectbox("Varış İstasyonu", info['destination'])

    col3, col4 = st.columns(2)

    with col3:
        day = st.selectbox("Haftanın Günü", info['days'])

    with col4:
        hour = st.selectbox("Saat", info['hours'],
                            format_func=lambda x: f"{x}:00")

    st.write("")

    if st.button("🔍 Yolcu Sayısını Tahmin Et", use_container_width=True):

        data = pd.DataFrame({
            'Origin': [origin],
            'Destination': [destination],
            'Date_Name': [day],
            'Hour': [hour]
        })

        data = pd.get_dummies(data)
        data = data.reindex(columns=info['columns'], fill_value=0)

        prediction = model.predict(data)[0]

        st.markdown(f"""
        <div class="result">
            TAHMİNİ ORTALAMA YOLCU SAYISI
            <div style="font-size:65px;font-weight:bold;">
                {max(0, prediction):.0f}
            </div>
            Yolcu / Saat
        </div>
        """, unsafe_allow_html=True)


with sag:

    st.subheader("🗺️ BART Metro Haritası")

    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/0/08/BART_app_map%2C_September_2017.png",
        width=340
    )

    st.caption("[BART 2017 — CC BY 3.0](https://commons.wikimedia.org/wiki/File:BART_app_map,_September_2017.png)")


st.divider()

st.caption("2016–2017 BART Ridership | XGBoost Regression")
st.caption("Tahmin kapsamı: Hafta içi 17.00–19.59")

st.caption(
    "[Fotoğraf: Weegee010](https://commons.wikimedia.org/wiki/File:Golden_Gate_Bridge_around_sunset.JPG)"
    " — [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)"
)