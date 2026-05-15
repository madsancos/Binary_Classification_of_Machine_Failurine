import streamlit as st
import pandas as pd
import xgboost as xgb
import numpy as np

# SAYFA AYARLARI
st.set_page_config(
    page_title="Makine Arıza Tahmin Paneli",
    page_icon="⚙️",
    layout="wide"
)

# MODELİ YÜKLE
@st.cache_resource
def load_my_model():
    model = xgb.XGBClassifier()
    # Model dosyasının isminin doğruluğundan emin olun
    model.load_model("machine_failure_model.json")
    return model

try:
    model = load_my_model()
except Exception as e:
    st.error(f"Model yüklenemedi! Dosya ismini ve konumunu kontrol edin. Hata: {e}")

# BAŞLIK VE AÇIKLAMA
st.title("⚙️ Makine Arıza Tahmin Paneli")
st.markdown("""
Bu panel, sensör verilerini kullanarak makinenin arıza yapma olasılığını gerçek zamanlı olarak hesaplar.
""")

st.divider()

# GİRİŞ ALANLARI (SIDEBAR)
st.sidebar.header("🛠️ Makine Sensör Verileri")

def user_input_features():
    # Temel Girişler
    type_numeric = st.sidebar.selectbox("Makine Tipi (0:L, 1:M, 2:H)", [0, 1, 2], index=0)
    air_temp = st.sidebar.slider("Hava Sıcaklığı [K]", 290.0, 310.0, 300.0)
    process_temp = st.sidebar.slider("İşlem Sıcaklığı [K]", 300.0, 320.0, 310.0)
    rotational_speed = st.sidebar.number_input("Dönüş Hızı [RPM]", 1000, 3000, 1500)
    torque = st.sidebar.number_input("Tork [Nm]", 0.0, 100.0, 40.0)
    tool_wear = st.sidebar.slider("Takım Aşınması [dk]", 0, 250, 50)
    
    # Risk Faktörleri
    hdf_risk = st.sidebar.selectbox("HDF Riski (0/1)", [0, 1])
    osf_risk = st.sidebar.selectbox("Overstrain Riski (0/1)", [0, 1])
    pwr_risk = st.sidebar.selectbox("Power Failure Riski (0/1)", [0, 1])

    # MÜHENDİSLİK HESAPLAMALARI (Feature Engineering)
    # Modelin beklediği türetilmiş özellikler
    power = (rotational_speed * 2 * np.pi / 60) * torque  # Güç Hesabı
    temp_diff = process_temp - air_temp                  # Sıcaklık Farkı

    # 🔥 MODELİN BEKLEDİĞİ TAM LİSTE VE SIRALAMA
    data = {
        'Air_temperature_K': air_temp,
        'Process_temperature_K': process_temp,
        'Rotational_speed_rpm': rotational_speed,
        'Torque_Nm': torque,
        'Tool_wear_min': tool_wear,
        'Power': power,
        'Temp_Diff': temp_diff,
        'HDF_Risk': hdf_risk,
        'Overstrain_Risk': osf_risk,
        'Power_Failure_Risk': pwr_risk,
        'Type_Numeric': type_numeric
    }
    
    features = pd.DataFrame(data, index=[0])
    
    # Hata almamak için kolon sırasını modelin beklediği şekilde girme
    expected_order = [
        'Air_temperature_K', 'Process_temperature_K', 'Rotational_speed_rpm', 
        'Torque_Nm', 'Tool_wear_min', 'Power', 'Temp_Diff', 
        'HDF_Risk', 'Overstrain_Risk', 'Power_Failure_Risk', 'Type_Numeric'
    ]
    return features[expected_order]

input_df = user_input_features()

# ANA EKRAN: VERİ ÖZETİ VE TAHMİN
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📋 Girilen Parametreler")
    # Kullanıcıya daha temiz bir görünüm sunmak için transpoze ediyoruz
    st.write(input_df.T.rename(columns={0: 'Değer'}))

with col2:
    st.subheader("🔮 Tahmin Analizi")
    
    # Tahmin ve Olasılık Hesaplama
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0][1]

    # Sonuç Görselleştirme
    if prediction == 1:
        st.error(f"⚠️ KRİTİK: Makine Arıza Riski Tespit Edildi!")
        st.metric("Arıza Olasılığı", f"%{prediction_proba*100:.2f}")
        st.warning("Eylem Önerisi: Operasyonu durdurun ve bakım ekibine haber verin.")
    else:
        st.success("✅ DURUM NORMAL: Güvenli çalışma aralığı.")
        st.metric("Arıza Olasılığı", f"%{prediction_proba*100:.2f}")
        st.info("Sistem sensör verilerine dayanarak herhangi bir anomali saptamadı.")

# ALT BİLGİ
st.divider()
st.markdown(
    """
    <div style="text-align: center; color: grey; font-size: 0.8em;">
        Serdar ÖNAL | 2026 | Mühendislik Disipliniyle AI Çözümleri <br>
       
    </div>
    """, 
    unsafe_allow_html=True
)