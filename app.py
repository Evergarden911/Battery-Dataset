import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import pickle

# Library Machine Learning
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# Library Data Mining (Association Rule)
from mlxtend.frequent_patterns import apriori, association_rules

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Battery Decision Support System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- INIT SESSION STATE ---
# Menyimpan model dan scaler agar bisa dipakai di halaman simulasi
state_keys = ['data_raw', 'clf_results', 'assoc_results', 'cluster_results', 
              'clf_scaler', 'cluster_scaler', 'cluster_features']
for key in state_keys:
    if key not in st.session_state:
        st.session_state[key] = None

# --- FUNGSI UTILITIES ---
@st.cache_data
def load_data(file):
    return pd.read_excel(file)

def preprocess_for_association(df):
    """Mengubah data raw menjadi basket type (biner)"""
    df_basket = pd.DataFrame()
    # Target
    if 'CycleLife' in df.columns:
        df_basket['Life_Normal'] = (df['CycleLife'] < 500).astype(int)
        df_basket['Life_High'] = (df['CycleLife'] >= 500).astype(int)
    # Fitur
    df_basket['CapRet_Low'] = (df['CapacityRetention'] < 90).astype(int)
    df_basket['CapRet_High'] = (df['CapacityRetention'] >= 90).astype(int)
    df_basket['Temp_Cold'] = (df['OperatingTemperature'] <= 25).astype(int)
    df_basket['Temp_Hot'] = (df['OperatingTemperature'] > 25).astype(int)
    df_basket['Current_Low'] = (df['ChargingCurrent'] < 0.5).astype(int)
    df_basket['Current_High'] = (df['ChargingCurrent'] > 0.5).astype(int)
    df_basket['DRate_Low'] = (df['DischargeRate'] < 1).astype(int)
    df_basket['DRate_High'] = (df['DischargeRate'] >= 1).astype(int)
    df_basket['Resist_Low'] = (df['InternalResistance'] <= 30).astype(int)
    df_basket['Resist_High'] = (df['InternalResistance'] > 30).astype(int)
    # One hot charging method
    if 'ChargingMethod' in df.columns:
        for method in ['Fast', 'Normal', 'Slow']:
            df_basket[f'Charge_{method}'] = (df['ChargingMethod'] == method).astype(int)
    return df_basket

def get_basket_from_input(input_data):
    """Mengubah input manual simulasi menjadi set item untuk cek aturan"""
    basket_items = set()
    if input_data['CapacityRetention'] < 90: basket_items.add('CapRet_Low')
    else: basket_items.add('CapRet_High')
    
    if input_data['OperatingTemperature'] <= 25: basket_items.add('Temp_Cold')
    else: basket_items.add('Temp_Hot')
    
    if input_data['ChargingCurrent'] < 0.5: basket_items.add('Current_Low')
    else: basket_items.add('Current_High')
    
    if input_data['DischargeRate'] < 1: basket_items.add('DRate_Low')
    else: basket_items.add('DRate_High')
    
    if input_data['InternalResistance'] <= 30: basket_items.add('Resist_Low')
    else: basket_items.add('Resist_High')
    
    basket_items.add(f"Charge_{input_data['ChargingMethod']}")
    return basket_items

# ==============================================================================
# HALAMAN 1: INSIGHT & SIMULASI PREDIKSI
# ==============================================================================
def page_insight():
    st.title("1. Dashboard Insight & Simulasi")
    st.markdown("Pusat intelijen bisnis: Tinjauan hasil model dan simulasi prediksi baterai baru.")
    
    if st.session_state['data_raw'] is None:
        st.warning("⚠️ Silakan Upload Data terlebih dahulu di Sidebar.")
        return

    # Tabs
    tab_sim, tab_a, tab_b, tab_c = st.tabs([
        "🚀 D. Simulasi Prediksi (ALL-IN-ONE)", 
        "A. Insight Klasifikasi", 
        "B. Insight Asosiasi", 
        "C. Insight Clustering"
    ])

    # --- TAB SIMULASI (FITUR BARU) ---
    with tab_sim:
        st.markdown("### 🔋 Simulasi Diagnostik Baterai")
        st.info("Masukkan parameter baterai baru di bawah ini. Sistem akan menggunakan **ketiga model** (Klasifikasi, Clustering, Asosiasi) untuk memberikan analisis lengkap.")
        
        # Form Input
        with st.form("sim_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                in_temp = st.number_input("Suhu Operasional (°C)", 20, 60, 30)
                in_current = st.number_input("Arus Charging (A)", 0.0, 5.0, 3.5)
            with c2:
                in_res = st.number_input("Hambatan Internal (mΩ)", 5.0, 50.0, 20.0)
                in_cap = st.number_input("Kapasitas Retensi (%)", 60.0, 100.0, 85.0)
            with c3:
                in_drate = st.number_input("Discharge Rate", 0.1, 5.0, 1.0)
                in_method = st.selectbox("Metode Charging", ["Fast", "Normal", "Slow"])
            
            btn_predict = st.form_submit_button("Analisis Baterai Ini", type="primary")
        
        if btn_predict:
            # Siapkan Data Input
            input_dict = {
                'CapacityRetention': in_cap, 'ChargingCurrent': in_current,
                'OperatingTemperature': in_temp, 'DischargeRate': in_drate,
                'InternalResistance': in_res, 'ChargingMethod': in_method
            }
            
            st.divider()
            col_res1, col_res2 = st.columns([1, 1.5])

            # 1. HASIL KLASIFIKASI (DECISION TREE)
            with col_res1:
                st.subheader("1. Prediksi Umur (Klasifikasi)")
                if st.session_state['clf_results']:
                    model_clf = st.session_state['clf_results']['model']
                    scaler_clf = st.session_state['clf_scaler']
                    feats_clf = st.session_state['clf_results']['feature_names']
                    
                    # Preprocess Input for Clf
                    df_in = pd.DataFrame([input_dict])
                    df_encoded = pd.get_dummies(df_in, columns=['ChargingMethod'])
                    # Reindex columns to match training
                    # Manual one-hot adjustment
                    input_vec = pd.DataFrame(0, index=[0], columns=feats_clf)
                    input_vec['CapacityRetention'] = in_cap
                    input_vec['ChargingCurrent'] = in_current
                    input_vec['OperatingTemperature'] = in_temp
                    input_vec['DischargeRate'] = in_drate
                    input_vec['InternalResistance'] = in_res
                    if f'ChargingMethod_{in_method}' in feats_clf:
                        input_vec[f'ChargingMethod_{in_method}'] = 1
                    
                    # Scale & Predict
                    X_in_scaled = scaler_clf.transform(input_vec)
                    pred_class = model_clf.predict(X_in_scaled)[0]
                    prob = model_clf.predict_proba(X_in_scaled)
                    
                    # Visual Gauge
                    fig_gauge = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = prob[0][1] * 100 if pred_class == 'Life_High' else prob[0][0] * 100, # Show confidence
                        title = {'text': f"Prediksi: {pred_class}"},
                        gauge = {'axis': {'range': [0, 100]}, 'bar': {'color': "green" if pred_class == 'Life_High' else "red"}}
                    ))
                    fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    if pred_class == 'Life_High':
                        st.success("✅ **Good News:** Baterai diprediksi memiliki umur panjang (>500 siklus).")
                    else:
                        st.error("⚠️ **Warning:** Baterai diprediksi memiliki umur pendek. Cek parameter suhu/arus!")
                else:
                    st.warning("Model Klasifikasi belum dilatih.")

            # 2. HASIL CLUSTERING & ASOSIASI
            with col_res2:
                # CLUSTERING
                st.subheader("2. Profiling (Clustering)")
                if st.session_state['cluster_results']:
                    model_km = st.session_state['cluster_results']['model']
                    scaler_km = st.session_state['cluster_scaler']
                    feats_km = st.session_state['cluster_features']
                    summary_km = st.session_state['cluster_results']['summary']
                    
                    # Scale Input
                    X_km_in = pd.DataFrame([input_dict])[feats_km]
                    X_km_scaled = scaler_km.transform(X_km_in)
                    pred_cluster = model_km.predict(X_km_scaled)[0]
                    
                    st.info(f"📍 Baterai ini masuk ke **Cluster {pred_cluster}**")
                    
                    # Radar Chart: Input vs Cluster Average
                    cluster_avg = summary_km[summary_km['Cluster'] == str(pred_cluster)].iloc[0]
                    
                    categories = feats_km
                    # Normalize for radar chart visibility (min-max visual)
                    # Ini simplifikasi agar grafik terbaca
                    
                    fig_radar = go.Figure()
                    fig_radar.add_trace(go.Scatterpolar(
                        r=[input_dict[f] for f in categories],
                        theta=categories,
                        fill='toself',
                        name='Input Baterai'
                    ))
                    fig_radar.add_trace(go.Scatterpolar(
                        r=[cluster_avg[f] for f in categories],
                        theta=categories,
                        fill='toself',
                        name=f'Rata-rata Cluster {pred_cluster}'
                    ))
                    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True)), showlegend=True, height=300)
                    st.plotly_chart(fig_radar, use_container_width=True)
                    
                else:
                    st.warning("Model Clustering belum dilatih.")

                # ASOSIASI
                st.subheader("3. Cek Aturan (Asosiasi)")
                if st.session_state['assoc_results']:
                    rules = st.session_state['assoc_results']['target_rules']
                    input_basket = get_basket_from_input(input_dict)
                    
                    matched_rules = []
                    for idx, row in rules.iterrows():
                        # Parse antecedents string back to set (simplifikasi dr string yg disimpan)
                        ant_str = row['antecedents'] 
                        ant_set = set(x.strip() for x in ant_str.split(','))
                        
                        if ant_set.issubset(input_basket):
                            matched_rules.append(row)
                    
                    if matched_rules:
                        st.write(f"⚠️ Terdeteksi **{len(matched_rules)} aturan** yang cocok dengan kondisi baterai ini:")
                        for rule in matched_rules[:3]: # Show top 3
                            st.caption(f"👉 Karena **{rule['antecedents']}**, maka cenderung **{rule['consequents']}** (Conf: {rule['confidence']:.2f})")
                    else:
                        st.success("✅ Tidak ada aturan peringatan khusus yang terdeteksi untuk kombinasi parameter ini.")
                else:
                    st.warning("Model Asosiasi belum dijalankan.")

    # --- TAB A, B, C (VISUALISASI STANDAR) ---
    with tab_a:
        res = st.session_state['clf_results']
        if res:
            st.markdown("#### Feature Importance")
            feat_imp = pd.DataFrame({'Fitur': res['feature_names'], 'Score': res['model'].feature_importances_}).sort_values('Score', ascending=True)
            fig_imp = px.bar(feat_imp, x='Score', y='Fitur', orientation='h', title="Variabel Paling Berpengaruh")
            st.plotly_chart(fig_imp, use_container_width=True)
        else: st.info("Belum ada data.")

    with tab_b:
        assoc = st.session_state['assoc_results']
        if assoc:
            rules = assoc['target_rules']
            if not rules.empty:
                st.markdown("#### Peta Aturan (Support vs Confidence)")
                fig_scat = px.scatter(rules, x="support", y="confidence", color="lift", size="lift", hover_data=['antecedents', 'consequents'])
                st.plotly_chart(fig_scat, use_container_width=True)
        else: st.info("Belum ada data.")
        
    with tab_c:
        clust = st.session_state['cluster_results']
        if clust:
            st.markdown("#### Peta Cluster (PCA)")
            fig_pca = px.scatter(clust['df_pca'], x='PC1', y='PC2', color='Cluster', title="Sebaran Kelompok Baterai")
            st.plotly_chart(fig_pca, use_container_width=True)
        else: st.info("Belum ada data.")


# ==============================================================================
# HALAMAN 2: KLASIFIKASI (DENGAN VISUALISASI)
# ==============================================================================
def page_classification():
    st.title("2. Lab Klasifikasi (Decision Tree)")
    st.markdown("Latih model untuk membedakan baterai Awet vs Tidak Awet.")
    
    if st.session_state['data_raw'] is None:
        st.error("Upload data dulu.")
        return
    df = st.session_state['data_raw']
    
    # PARAMETER
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        split = c1.slider("Test Split (%)", 10, 50, 30, 5) / 100
        depth = c2.slider("Max Depth", 1, 15, 4)
        seed = c3.number_input("Random Seed", 42)
        btn_train = st.button("🚀 Train Model", key='btn_cls', type="primary")

    if btn_train:
        with st.spinner("Training..."):
            try:
                # Preprocessing
                df_cls = df.copy()
                df_cls['Life_Category'] = np.where(df_cls['CycleLife'] >= 500, 'Life_High', 'Life_Normal')
                df_encoded = pd.get_dummies(df_cls, columns=['ChargingMethod'], drop_first=True)
                X = df_encoded.drop(['Life_Category', 'CycleLife'], axis=1, errors='ignore')
                y = df_encoded['Life_Category']
                
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=split, random_state=seed)
                
                model = DecisionTreeClassifier(max_depth=depth, random_state=seed)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                # Save State
                st.session_state['clf_results'] = {
                    'model': model, 'accuracy': accuracy_score(y_test, y_pred),
                    'report': classification_report(y_test, y_pred, output_dict=True),
                    'feature_names': X.columns.tolist(),
                    'confusion_matrix': confusion_matrix(y_test, y_pred),
                    'classes': model.classes_
                }
                st.session_state['clf_scaler'] = scaler # Save scaler for prediction
                st.success("Training Selesai!")
            except Exception as e:
                st.error(f"Error: {e}")

    # --- VISUALISASI HASIL PERHITUNGAN (LANGSUNG MUNCUL) ---
    if st.session_state['clf_results']:
        res = st.session_state['clf_results']
        st.divider()
        st.subheader("📊 Visualisasi Hasil Training")
        
        # 1. Confusion Matrix & Metrics
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("**Confusion Matrix**")
            cm = res['confusion_matrix']
            fig_cm = px.imshow(cm, text_auto=True, x=res['classes'], y=res['classes'], 
                             labels=dict(x="Prediksi", y="Aktual"), color_continuous_scale='Blues')
            st.plotly_chart(fig_cm, use_container_width=True)
            st.metric("Akurasi Final", f"{res['accuracy']*100:.2f}%")
        
        with col2:
            st.markdown("**Struktur Pohon Keputusan**")
            # Render tree plot
            fig_tree, ax = plt.subplots(figsize=(12, 6))
            plot_tree(res['model'], feature_names=res['feature_names'], class_names=res['classes'], filled=True, fontsize=8, ax=ax)
            st.pyplot(fig_tree)
            st.caption("Diagram ini menunjukkan logika 'IF-THEN' yang dipelajari model dari data.")

# ==============================================================================
# HALAMAN 3: ASOSIASI (DENGAN VISUALISASI)
# ==============================================================================
def page_association():
    st.title("3. Lab Asosiasi (Apriori)")
    st.markdown("Temukan pola hubungan antar variabel.")
    
    if st.session_state['data_raw'] is None:
        st.error("Upload data dulu.")
        return
    df = st.session_state['data_raw']
    
    # PARAMETER
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        sup = c1.slider("Min Support", 0.01, 0.5, 0.1)
        conf = c2.slider("Min Confidence", 0.1, 1.0, 0.6)
        lift = c3.number_input("Min Lift", 1.0)
        btn_asc = st.button("🔍 Generate Rules", key='btn_asc', type="primary")

    if btn_asc:
        with st.spinner("Mining..."):
            try:
                df_basket = preprocess_for_association(df)
                freq_items = apriori(df_basket, min_support=sup, use_colnames=True)
                
                if not freq_items.empty:
                    rules = association_rules(freq_items, metric="confidence", min_threshold=conf)
                    rules = rules[rules['lift'] >= lift]
                    
                    def is_target(conseq): return bool({'Life_High', 'Life_Normal'}.intersection(conseq))
                    target_rules = rules[rules['consequents'].apply(is_target)].copy()
                    
                    # Formatting
                    for col in ['antecedents', 'consequents']:
                        target_rules[col] = target_rules[col].apply(lambda x: ', '.join(list(x)))
                    
                    st.session_state['assoc_results'] = {'target_rules': target_rules}
                    st.success(f"Selesai! {len(target_rules)} aturan ditemukan.")
                else:
                    st.warning("Tidak ada pola ditemukan.")
            except Exception as e:
                st.error(f"Error: {e}")

    # --- VISUALISASI HASIL PERHITUNGAN ---
    if st.session_state['assoc_results']:
        res = st.session_state['assoc_results']['target_rules']
        st.divider()
        st.subheader("📊 Visualisasi Pola")
        
        if not res.empty:
            c1, c2 = st.columns([2, 1])
            with c1:
                # Scatter Plot Rules
                fig_rules = px.scatter(
                    res, x="support", y="confidence", size="lift", color="lift",
                    hover_data=['antecedents', 'consequents'],
                    title="Distribusi Kekuatan Aturan",
                    labels={'support': 'Frekuensi (Support)', 'confidence': 'Akurasi (Confidence)'}
                )
                st.plotly_chart(fig_rules, use_container_width=True)
            
            with c2:
                st.markdown("**Tabel Detail (Top 5 by Lift)**")
                st.dataframe(res[['antecedents', 'consequents', 'lift']].sort_values('lift', ascending=False).head(10), hide_index=True)
        else:
            st.info("Tidak ada aturan untuk divisualisasikan.")

# ==============================================================================
# HALAMAN 4: CLUSTERING (DENGAN AUTO-ELBOW DETECTION)
# ==============================================================================
def calculate_optimal_k(X, k_min=2, k_max=10):
    """
    Menghitung k optimal menggunakan metode Elbow (Maximum Distance to Line).
    Mengembalikan: k_optimal, list_inertia
    """
    inertias = []
    K_range = range(k_min, k_max + 1)
    
    # 1. Hitung inertia untuk setiap k
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
    
    # 2. Cari titik siku (Elbow) secara matematis
    # Garis lurus dari titik pertama (k_min) ke titik terakhir (k_max)
    p1 = np.array([k_min, inertias[0]])
    p2 = np.array([k_max, inertias[-1]])
    
    distances = []
    for i, k in enumerate(K_range):
        p_current = np.array([k, inertias[i]])
        # Rumus jarak titik ke garis: |(p2-p1) x (p1-p_current)| / |p2-p1|
        dist = np.abs(np.cross(p2-p1, p1-p_current)) / np.linalg.norm(p2-p1)
        distances.append(dist)
    
    # K dengan jarak terbesar adalah sikunya
    best_k_idx = np.argmax(distances)
    best_k = K_range[best_k_idx]
    
    return best_k, inertias, K_range

def page_clustering():
    st.title("4. Lab Clustering (Auto-Elbow)")
    
    if st.session_state['data_raw'] is None:
        st.error("Silakan upload data terlebih dahulu.")
        return

    df = st.session_state['data_raw']
    
    # Pilih Fitur
    default_cols = ['CycleLife', 'CapacityRetention', 'ChargingCurrent', 'OperatingTemperature', 'InternalResistance']
    valid_cols = [c for c in default_cols if c in df.columns]
    
    with st.container(border=True):
        st.subheader("Konfigurasi")
        selected_features = st.multiselect("Pilih Fitur Analisis", df.columns, default=valid_cols)
        
        # Tombol Analisis Awal
        col_btn1, col_btn2 = st.columns([1, 2])
        check_elbow = col_btn1.button("1. Cek & Hitung k Optimal", type="primary")
        
        # Placeholder untuk slider k (nanti diupdate otomatis)
        k_container = st.empty()
        
    # --- PROSES 1: DETEKSI K OPTIMAL ---
    if check_elbow and selected_features:
        with st.spinner("Sedang mencari jumlah cluster optimal..."):
            # Preprocessing data untuk elbow
            X_elbow = df[selected_features].copy()
            scaler_elbow = StandardScaler()
            X_elbow_scaled = scaler_elbow.fit_transform(X_elbow)
            
            # Hitung k optimal
            best_k, inertias, k_range = calculate_optimal_k(X_elbow_scaled)
            
            # Simpan hasil rekomendasi ke session state sementara
            st.session_state['suggested_k'] = best_k
            st.session_state['elbow_data'] = (k_range, inertias)
            
            st.success(f"Sistem merekomendasikan jumlah cluster: k = {best_k}")

    # --- TAMPILKAN GRAFIK ELBOW JIKA ADA ---
    if 'elbow_data' in st.session_state:
        k_range, inertias = st.session_state['elbow_data']
        suggested_k = st.session_state.get('suggested_k', 3)
        
        # Visualisasi Elbow
        fig_elbow = px.line(x=list(k_range), y=inertias, markers=True, 
                          labels={'x': 'Jumlah Cluster (k)', 'y': 'Inertia (Total Error)'},
                          title=f"Metode Elbow (Rekomendasi: k={suggested_k})")
        
        # Tambahkan garis vertikal di k optimal
        fig_elbow.add_vline(x=suggested_k, line_dash="dash", line_color="red", annotation_text="Optimal")
        st.plotly_chart(fig_elbow, use_container_width=True)
        
        # Tampilkan slider k yang sudah ter-set ke nilai optimal
        with k_container:
            # User tetap bisa mengubah jika tidak setuju dengan rekomendasi
            final_k = st.slider("Jumlah Cluster (k)", 2, 10, suggested_k)
            run_clustering = st.button("2. Jalankan Clustering Final")
    else:
        # Tampilan default jika belum cek elbow
        with k_container:
            final_k = st.slider("Jumlah Cluster (k)", 2, 10, 3)
            run_clustering = st.button("2. Jalankan Clustering Final")

    # --- PROSES 2: CLUSTERING FINAL ---
    if run_clustering and selected_features:
        with st.spinner(f"Mengelompokkan data menjadi {final_k} cluster..."):
            try:
                # Preprocessing
                X = df[selected_features].copy()
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                
                # Modeling
                kmeans = KMeans(n_clusters=final_k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X_scaled)
                
                # PCA untuk Visualisasi 2D
                pca = PCA(n_components=2)
                components = pca.fit_transform(X_scaled)
                df_pca = pd.DataFrame(data=components, columns=['PC1', 'PC2'])
                df_pca['Cluster'] = labels.astype(str)
                
                # Summary Statistik
                summary_df = df.loc[X.index].copy()
                summary_df['Cluster'] = labels.astype(str)
                cluster_stats = summary_df.groupby('Cluster')[selected_features].mean().reset_index()
                
                # Simpan Hasil ke Session State Global
                st.session_state['cluster_results'] = {
                    'model': kmeans,
                    'summary': cluster_stats,
                    'df_pca': df_pca,
                    'k': final_k,
                    'silhouette': silhouette_score(X_scaled, labels)
                }
                st.session_state['cluster_scaler'] = scaler
                st.session_state['cluster_features'] = selected_features
                
                st.success("Clustering Selesai! Hasil tersimpan.")
                st.rerun() # Refresh agar hasil langsung muncul di bawah

            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

    # --- TAMPILKAN HASIL AKHIR ---
    if st.session_state['cluster_results']:
        res = st.session_state['cluster_results']
        st.divider()
        st.subheader(f"Profil {res['k']} Cluster Terbentuk")
        
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Rata-rata Parameter per Cluster**")
            st.dataframe(res['summary'].style.background_gradient(cmap='Blues'))
        with c2:
            st.markdown("**Visualisasi Sebaran (PCA)**")
            fig_pca = px.scatter(res['df_pca'], x='PC1', y='PC2', color='Cluster', 
                                title="Peta Kelompok Baterai", template="plotly_white")
            st.plotly_chart(fig_pca, use_container_width=True)

# ==============================================================================
# ROUTING
# ==============================================================================
st.sidebar.title("Navigasi")
pg = st.sidebar.radio("Menu", ["1. Insight & Simulasi", "2. Klasifikasi", "3. Asosiasi", "4. Clustering"])
st.sidebar.divider()
upl = st.sidebar.file_uploader("Upload Battery_dataset.xlsx", type=["xlsx"])
if upl:
    try:
        df = load_data(upl)
        if 'CycleLife' in df.columns:
            st.session_state['data_raw'] = df
            st.sidebar.success(f"Data OK ({len(df)} baris)")
    except: pass

if pg == "1. Insight & Simulasi": page_insight()
elif pg == "2. Klasifikasi": page_classification()
elif pg == "3. Asosiasi": page_association()
elif pg == "4. Clustering": page_clustering()