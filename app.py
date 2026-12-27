"""Web klasifikasi penyakit mata dari citra fundus (UAP Machine Learning).

Jalankan:  streamlit run app.py
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(
    page_title="Klasifikasi Penyakit Mata · Citra Fundus",
    page_icon="assets/favicon.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#0E5A6B"
MUTED = "#C9D2D8"

# --------------------------------------------------------------------------- #
# Gaya tampilan
# --------------------------------------------------------------------------- #
st.markdown(
    f"""
    <style>
    .block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px;}}
    [data-testid="stDecoration"] {{display: none;}}

    /* Bar aplikasi */
    .appbar {{display: flex; justify-content: space-between; align-items: center; background: #0B3C49;
              color: #fff; border-radius: 10px; padding: .7rem 1.2rem; margin-bottom: 1rem;}}
    .appbar .brand {{display: flex; align-items: center; gap: .65rem; font-weight: 600; font-size: 1rem;}}
    .appbar .logo {{width: 28px; height: 28px; border-radius: 7px; background: #fff;
                    display: flex; align-items: center; justify-content: center;}}
    .appbar .brand small {{font-weight: 400; opacity: .7; font-size: .82rem; margin-left: .2rem;}}
    .appbar .meta {{font-size: .8rem; opacity: .8;}}

    /* Header halaman */
    .hero {{display: flex; justify-content: space-between; align-items: center; gap: 2.5rem;
            background: #F1F6F7; border: 1px solid #DCE7EA; border-radius: 10px;
            padding: 1.5rem 1.6rem; margin-bottom: .4rem;}}
    .hero .overline {{font-size: .72rem; letter-spacing: .08em; text-transform: uppercase;
                      color: #3E6E79; font-weight: 600; margin-bottom: .45rem;}}
    .hero h1 {{font-size: 1.8rem; font-weight: 600; margin: 0; padding: 0; color: #1B2A33; line-height: 1.25;}}
    .hero .lead {{color: #4A5A65; margin: .5rem 0 0 0; max-width: 620px; font-size: .95rem; line-height: 1.55;}}
    .stats {{display: grid; grid-template-columns: repeat(3, minmax(118px, 1fr)); gap: .7rem; flex-shrink: 0;}}
    .stat {{background: #fff; border: 1px solid #DCE7EA; border-top: 3px solid {ACCENT};
            border-radius: 8px; padding: .7rem .9rem;}}
    .stat .v {{font-size: 1.4rem; font-weight: 600; color: #1B2A33; line-height: 1.15;}}
    .stat .k {{font-size: .74rem; color: #5F6F7A; margin-top: .25rem; white-space: nowrap;}}

    /* Judul bagian */
    .section-label {{font-size: .75rem; letter-spacing: .08em; text-transform: uppercase; color: #5F6F7A;
                     font-weight: 600; margin: .2rem 0 .7rem 0;}}

    /* Kartu hasil */
    .result {{border: 1px solid #E2E7EB; border-radius: 8px; background: #fff; margin-bottom: 1rem; overflow: hidden;}}
    .result .rhead {{padding: .85rem 1.15rem .8rem 1.15rem; border-bottom: 1px solid #E2E7EB;}}
    .result .rbody {{padding: .85rem 1.15rem .9rem 1.15rem;}}
    .result .model {{font-size: .74rem; color: #5F6F7A; text-transform: uppercase; letter-spacing: .06em;}}
    .result .cls {{display: flex; align-items: center; gap: .55rem; font-size: 1.55rem; font-weight: 600;
                   color: #1B2A33; margin-top: .2rem;}}
    .result .dot {{width: 11px; height: 11px; border-radius: 50%; display: inline-block;}}
    .result .row {{display: flex; justify-content: space-between; font-size: .85rem; color: #4A5A65;}}
    .result .row b {{color: #1B2A33; font-weight: 600;}}
    .track {{background: #EDF1F3; border-radius: 3px; height: 6px; margin: .4rem 0 .7rem 0;}}
    .fill {{background: {ACCENT}; border-radius: 3px; height: 6px;}}

    /* Catatan */
    .note {{background: #F4F6F8; border: 1px solid #E2E7EB; border-left: 3px solid {ACCENT}; border-radius: 8px; padding: .85rem 1rem;
            font-size: .9rem; color: #33434D; line-height: 1.55;}}
    .note b {{color: #1B2A33;}}
    .muted, p.muted, span.muted {{font-size: .82rem !important; color: #5F6F7A; line-height: 1.5;}}
    .footer {{margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #E2E7EB;
              font-size: .8rem; color: #5F6F7A; display: flex; justify-content: space-between;}}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Memuat model (sekali saja, lalu disimpan di cache)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Memuat model...")
def get_model(name: str):
    model = core.load_model(name)
    grad_model = core.build_gradcam_model(model, name)
    dummy = np.zeros((core.IMG_SIZE, core.IMG_SIZE, 3), dtype=np.uint8)
    core.predict(model, dummy)          # pemanasan supaya prediksi pertama tidak lambat
    core.gradcam(grad_model, dummy, 0)
    return model, grad_model


# --------------------------------------------------------------------------- #
# Komponen tampilan
# --------------------------------------------------------------------------- #
def ribuan(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def persen(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%".replace(".", ",")


def section(text: str):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def result_card(model_name: str, prob: np.ndarray, infer_ms: float):
    idx = int(prob.argmax())
    info = core.CLASS_INFO[core.CLASS_NAMES[idx]]
    conf = float(prob[idx])
    st.markdown(
        f"""
        <div class="result">
            <div class="rhead" style="background:{info['color']}12;">
                <div class="model">Hasil prediksi · {model_name}</div>
                <div class="cls"><span class="dot" style="background:{info['color']}"></span>{info['label']}</div>
            </div>
            <div class="rbody">
                <div class="row"><span>Tingkat keyakinan</span><b>{persen(conf)}</b></div>
                <div class="track"><div class="fill" style="width:{conf * 100:.1f}%"></div></div>
                <div class="row"><span>Waktu inferensi</span><span>{infer_ms:.0f} ms</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if conf < 0.60:
        st.warning(
            "Keyakinan model di bawah 60%. Citra mungkin kurang jelas, bukan citra fundus, "
            "atau memiliki ciri lebih dari satu kelas.",
            icon=":material/info:",
        )


def prob_chart(prob: np.ndarray):
    top = int(prob.argmax())
    df = pd.DataFrame({
        "Kelas": [core.label_id(c) for c in core.CLASS_NAMES],
        "Probabilitas": prob,
        "Warna": [ACCENT if i == top else MUTED for i in range(len(prob))],
        "Teks": [persen(p) for p in prob],
    })
    base = alt.Chart(df).encode(y=alt.Y("Kelas:N", sort="-x", title=None,
                                        axis=alt.Axis(labelFontSize=12, labelColor="#33434D", ticks=False, domain=False)))
    bars = base.mark_bar(height=16, cornerRadiusEnd=2).encode(
        x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 1.12]), axis=None),
        color=alt.Color("Warna:N", scale=None),
        tooltip=[alt.Tooltip("Kelas:N"), alt.Tooltip("Teks:N", title="Probabilitas")],
    )
    text = base.mark_text(align="left", dx=6, fontSize=12, color="#4A5A65").encode(x="Probabilitas:Q", text="Teks:N")
    chart = (bars + text).properties(height=150, title=alt.TitleParams("Probabilitas per kelas", anchor="start",
                                                                        fontSize=12, color="#5F6F7A", fontWeight=500))
    st.altair_chart(chart.configure_view(strokeWidth=0), width="stretch")


def gradcam_view(model_name: str, img_224: np.ndarray, prob: np.ndarray, alpha: float):
    _, grad_model = get_model(model_name)
    idx = int(prob.argmax())
    cam = core.gradcam(grad_model, img_224, idx)
    overlay, heat = core.overlay_heatmap(img_224, cam, alpha)
    c1, c2, c3 = st.columns(3)
    c1.image(img_224, caption="Citra input (224 × 224)", width="stretch")
    c2.image(overlay, caption=f"Overlay Grad-CAM · {core.label_id(core.CLASS_NAMES[idx])}", width="stretch")
    c3.image(heat, caption="Heatmap", width="stretch")


def class_note(class_name: str):
    info = core.CLASS_INFO[class_name]
    st.markdown(
        f"""<div class="note"><b>{info['label']}.</b> {info['desc']}<br>
        <b>Ciri pada citra fundus:</b> {info['ciri']}</div>""",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("#### :material/tune: Pengaturan")
    mode = st.radio(
        "Model",
        ["MobileNetV2", "DenseNet121", "Bandingkan keduanya"],
        captions=["Model utama, ringan dan cepat", "Model pembanding, akurasi tertinggi", "Tampilkan dua model berdampingan"],
        key="mode",
    )
    show_cam = st.toggle("Tampilkan Grad-CAM", value=True, help="Visualisasi area citra yang paling memengaruhi prediksi.")
    alpha = st.slider("Intensitas heatmap", 0.2, 0.8, 0.45, 0.05, disabled=not show_cam)

    st.divider()
    st.markdown("**:material/leaderboard: Performa pada data uji**")
    perf = pd.DataFrame(
        {"Akurasi": [persen(core.METADATA["models"][n]["metrics"]["Accuracy"], 2) for n in core.MODEL_NAMES],
         "F1": [f"{core.METADATA['models'][n]['metrics']['F1-score (macro)']:.3f}".replace(".", ",") for n in core.MODEL_NAMES]},
        index=core.MODEL_NAMES,
    )
    st.dataframe(perf, width="stretch")
    st.caption(f"Dievaluasi pada {ribuan(core.METADATA['split']['test'])} citra uji yang tidak digunakan saat pelatihan.")

selected_models = core.MODEL_NAMES if mode == "Bandingkan keduanya" else [mode]

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
best_acc = max(core.METADATA["models"][n]["metrics"]["Accuracy"] for n in core.MODEL_NAMES)
total = sum(core.METADATA["split"].values())
st.markdown(
    f"""
    <div class="appbar">
        <div class="brand">
            <div class="logo"><svg width="17" height="17" viewBox="0 0 24 24"><path fill="#0B3C49"
            d="M12 5C6.6 5 2.3 8.5 1 12c1.3 3.5 5.6 7 11 7s9.7-3.5 11-7c-1.3-3.5-5.6-7-11-7zm0 11.5a4.5 4.5 0 1 1 0-9 4.5 4.5 0 0 1 0 9zm0-7a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z"/></svg></div>
            EyeScan <small>Klasifikasi Citra Fundus</small>
        </div>
        <div class="meta">Laboratorium Informatika · Universitas Muhammadiyah Malang</div>
    </div>
    <div class="hero">
        <div>
            <div class="overline">Ujian Akhir Praktikum · Machine Learning</div>
            <h1>Klasifikasi Penyakit Mata dari Citra Fundus</h1>
            <p class="lead">Klasifikasi otomatis katarak, retinopati diabetik, glaukoma, dan mata normal
            menggunakan Convolutional Neural Network MobileNetV2 dengan DenseNet121 sebagai pembanding.</p>
        </div>
        <div class="stats">
            <div class="stat"><div class="v">{persen(best_acc, 2)}</div><div class="k">Akurasi terbaik</div></div>
            <div class="stat"><div class="v">{len(core.CLASS_NAMES)}</div><div class="k">Kelas penyakit</div></div>
            <div class="stat"><div class="v">{ribuan(total)}</div><div class="k">Citra dataset</div></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_eval, tab_about = st.tabs([":material/visibility: Klasifikasi", ":material/photo_library: Klasifikasi Batch",
     ":material/monitoring: Evaluasi Model", ":material/info: Tentang"])

# --------------------------------------------------------------------------- #
# Tab 1: klasifikasi satu citra
# --------------------------------------------------------------------------- #
with tab_single:
    left, right = st.columns([1, 2], gap="medium")
    left, right = left.container(border=True), right.container(border=True)

    with left:
        section("Citra input")
        source = st.segmented_control("Sumber citra", ["Unggah citra", "Contoh data uji"], default="Unggah citra",
                                      key="source", label_visibility="collapsed")
        img_rgb, img_name = None, None
        if source == "Contoh data uji":
            examples = core.list_examples()
            choice = st.selectbox("Pilih citra contoh", list(examples), key="example")
            if choice:
                img_rgb, img_name = core.read_image(examples[choice].read_bytes()), choice
        else:
            up = st.file_uploader("Unggah citra fundus (JPG atau PNG)", type=["jpg", "jpeg", "png"])
            if up is not None:
                try:
                    img_rgb, img_name = core.read_image(up), up.name
                except Exception:
                    st.error("File tidak dapat dibaca sebagai gambar. Gunakan file JPG atau PNG.")

        if img_rgb is not None:
            st.image(img_rgb, caption=f"{img_name} · {img_rgb.shape[1]} × {img_rgb.shape[0]} px", width="stretch")
        st.markdown(
            '<p class="muted">Model dilatih khusus untuk citra fundus (foto retina). '
            "Foto mata dari luar atau gambar lain akan menghasilkan prediksi yang tidak bermakna.</p>",
            unsafe_allow_html=True,
        )

    with right:
        section("Hasil klasifikasi")
        if img_rgb is None:
            st.markdown(
                '<div class="note">Unggah citra fundus atau pilih salah satu contoh dari data uji untuk melihat hasil klasifikasi.</div>',
                unsafe_allow_html=True,
            )
        else:
            img_224 = core.preprocess(img_rgb)
            results = {}
            for name in selected_models:
                model, _ = get_model(name)
                results[name] = core.predict(model, img_224)

            if len(selected_models) == 1:
                name = selected_models[0]
                prob, ms = results[name]
                c1, c2 = st.columns([1, 1.15], gap="medium")
                with c1:
                    result_card(name, prob, ms)
                with c2:
                    prob_chart(prob)
                class_note(core.CLASS_NAMES[int(prob.argmax())])
                if show_cam:
                    st.write("")
                    section("Interpretasi model (Grad-CAM)")
                    gradcam_view(name, img_224, prob, alpha)
            else:
                cols = st.columns(2, gap="medium")
                for col, name in zip(cols, selected_models):
                    prob, ms = results[name]
                    with col:
                        result_card(name, prob, ms)
                        prob_chart(prob)
                preds = {n: core.CLASS_NAMES[int(results[n][0].argmax())] for n in selected_models}
                if len(set(preds.values())) == 1:
                    st.success(f"Kedua model memberikan prediksi yang sama: **{core.label_id(next(iter(preds.values())))}**.",
                               icon=":material/check_circle:")
                else:
                    st.warning("Prediksi kedua model berbeda: "
                               + "; ".join(f"{n} **{core.label_id(c)}**" for n, c in preds.items())
                               + ". Citra ini termasuk kasus sulit.", icon=":material/compare_arrows:")
                best = max(selected_models, key=lambda n: results[n][0].max())
                class_note(preds[best])
                if show_cam:
                    st.write("")
                    section("Interpretasi model (Grad-CAM)")
                    for name in selected_models:
                        st.markdown(f"**{name}**")
                        gradcam_view(name, img_224, results[name][0], alpha)

            if show_cam:
                st.caption("Warna merah menunjukkan area yang paling berpengaruh terhadap prediksi, biru paling sedikit. "
                           "Pada kasus glaukoma, model yang baik umumnya berfokus pada optic disc.")

# --------------------------------------------------------------------------- #
# Tab 2: klasifikasi batch
# --------------------------------------------------------------------------- #
with tab_batch:
    section("Klasifikasi beberapa citra sekaligus")
    st.caption(f"Model aktif: {', '.join(selected_models)}. Ubah melalui panel pengaturan di sebelah kiri.")
    files = st.file_uploader("Unggah beberapa citra fundus", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if files:
        names, imgs, failed = [], [], []
        for f in files:
            try:
                imgs.append(core.preprocess(core.read_image(f)))
                names.append(f.name)
            except Exception:
                failed.append(f.name)
        if failed:
            st.warning("File berikut tidak dapat dibaca: " + ", ".join(failed))
        if imgs:
            table = pd.DataFrame({"File": names})
            with st.spinner(f"Memproses {len(imgs)} citra..."):
                for name in selected_models:
                    model, _ = get_model(name)
                    probs = core.predict_batch(model, imgs)
                    table[f"Prediksi {name}"] = [core.label_id(core.CLASS_NAMES[i]) for i in probs.argmax(1)]
                    table[f"Keyakinan {name}"] = probs.max(1)

            main = selected_models[0]
            counts = table[f"Prediksi {main}"].value_counts()
            mcols = st.columns(len(core.CLASS_NAMES) + 1)
            mcols[0].metric("Total citra", len(table))
            for col, cls in zip(mcols[1:], core.CLASS_NAMES):
                col.metric(core.label_id(cls), int(counts.get(core.label_id(cls), 0)))

            fmt = {c: (lambda v: persen(v)) for c in table.columns if c.startswith("Keyakinan")}
            st.dataframe(table.style.format(fmt), width="stretch", hide_index=True)
            st.download_button("Unduh hasil (CSV)", table.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_klasifikasi.csv", mime="text/csv", icon=":material/download:")

            st.write("")
            section("Pratinjau")
            grid = st.columns(4)
            for i, (n, im) in enumerate(zip(names, imgs)):
                grid[i % 4].image(im, caption=f"{n} · {table.loc[i, f'Prediksi {main}']} "
                                              f"({persen(table.loc[i, f'Keyakinan {main}'], 0)})", width="stretch")

# --------------------------------------------------------------------------- #
# Tab 3: evaluasi model
# --------------------------------------------------------------------------- #
with tab_eval:
    ev = core.METADATA["evaluation"]
    mob, den = ev["MobileNetV2"], ev["DenseNet121"]
    size_m, size_d = core.model_file_mb("MobileNetV2"), core.model_file_mb("DenseNet121")

    section("Ringkasan performa pada data uji")
    c = st.columns(4)
    c[0].metric("Akurasi MobileNetV2", persen(mob["Accuracy"], 2), border=True)
    c[1].metric("Akurasi DenseNet121", persen(den["Accuracy"], 2),
                f"{(den['Accuracy'] - mob['Accuracy']) * 100:+.2f} poin".replace(".", ","), border=True)
    c[2].metric("Ukuran MobileNetV2", f"{size_m:.1f} MB".replace(".", ","), border=True)
    c[3].metric("Ukuran DenseNet121", f"{size_d:.1f} MB".replace(".", ","),
                f"{size_d / size_m:.1f}× lebih besar".replace(".", ","), delta_color="inverse", border=True)

    table = pd.DataFrame(ev).T[["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)",
                                "Parameter (juta)", "Waktu training (menit)"]]
    table.index.name = "Model"
    st.dataframe(
        table.style.format({"Accuracy": lambda v: persen(v, 2),
                            "Precision (macro)": lambda v: f"{v:.4f}".replace(".", ","),
                            "Recall (macro)": lambda v: f"{v:.4f}".replace(".", ","),
                            "F1-score (macro)": lambda v: f"{v:.4f}".replace(".", ","),
                            "Parameter (juta)": lambda v: f"{v:.2f}".replace(".", ","),
                            "Waktu training (menit)": lambda v: f"{v:.1f}".replace(".", ",")})
             .highlight_max(subset=["Accuracy", "F1-score (macro)"], color="#DCEBEE"),
        width="stretch",
    )
    st.caption("TTA (Test-Time Augmentation): prediksi citra asli dan citra yang dibalik horizontal, lalu dirata-rata. "
               "Ensemble: rata-rata probabilitas kedua model.")

    st.markdown(
        """<div class="note"><b>Analisis.</b> DenseNet121 mencapai akurasi tertinggi, sedangkan MobileNetV2
        memiliki jumlah parameter dan ukuran file sekitar tiga kali lebih kecil serta waktu pelatihan yang lebih singkat.
        Terdapat <i>trade-off</i> antara akurasi dan efisiensi: DenseNet121 sesuai bila akurasi menjadi prioritas,
        sedangkan MobileNetV2 sesuai untuk lingkungan dengan sumber daya terbatas. TTA dan ensemble tidak meningkatkan
        akurasi pada dataset ini. Kelas yang paling sulit bagi kedua model adalah <b>glaukoma</b>, yang paling sering
        tertukar dengan kelas <b>normal</b>.</div>""",
        unsafe_allow_html=True,
    )
    st.write("")

    def show_asset(filename: str, caption: str):
        path = core.ASSET_DIR / filename
        if path.exists():
            st.image(str(path), caption=caption, width="stretch")

    sub = st.tabs(["Confusion matrix", "Kurva pelatihan", "F1 per kelas", "Riwayat percobaan",
                   "Grad-CAM", "Kesalahan klasifikasi", "Dataset"])
    with sub[0]:
        show_asset("confusion_matrix.png", "Confusion matrix MobileNetV2 dan DenseNet121")
        show_asset("confusion_matrix_ensemble.png", "Confusion matrix ensemble + TTA")
    with sub[1]:
        show_asset("MobileNetV2_akurasi_loss.png", "MobileNetV2 (garis putus-putus menandai awal fine-tuning)")
        show_asset("DenseNet121_akurasi_loss.png", "DenseNet121 (garis putus-putus menandai awal fine-tuning)")
    with sub[2]:
        show_asset("f1_per_kelas.png", "F1-score per kelas")
    with sub[3]:
        show_asset("riwayat_percobaan.png", "Percobaan 1 (fine-tuning 15 epoch) dibandingkan Percobaan 2 "
                                            "(30 epoch, lebih banyak layer dibuka, TTA dan ensemble)")
    with sub[4]:
        show_asset("gradcam.png", "Grad-CAM pada satu citra uji dari setiap kelas")
    with sub[5]:
        show_asset("MobileNetV2_salah_klasifikasi.png", "Contoh kesalahan klasifikasi MobileNetV2")
        show_asset("DenseNet121_salah_klasifikasi.png", "Contoh kesalahan klasifikasi DenseNet121")
    with sub[6]:
        show_asset("distribusi_kelas.png", "Distribusi kelas")
        show_asset("contoh_citra.png", "Contoh citra setiap kelas")
        show_asset("contoh_augmentasi.png", "Contoh augmentasi pada data latih")

# --------------------------------------------------------------------------- #
# Tab 4: tentang
# --------------------------------------------------------------------------- #
with tab_about:
    a, b = st.columns([1.3, 1], gap="large")
    split = core.METADATA["split"]
    with a:
        section("Tentang proyek")
        st.markdown(
            f"""
Aplikasi ini dikembangkan sebagai Ujian Akhir Praktikum mata kuliah Machine Learning, Laboratorium
Informatika Universitas Muhammadiyah Malang, dengan judul *Klasifikasi Penyakit Mata Berdasarkan Citra
Digital Menggunakan Convolutional Neural Network dengan Arsitektur MobileNetV2*.

**Dataset.** [Eye Diseases Classification (Kaggle)]({core.METADATA['dataset']}) berisi 4.217 citra fundus
(4.213 setelah duplikat dihapus) dalam empat kelas. Data dibagi dengan rasio 70:15:15 menjadi
{ribuan(split['train'])} citra latih, {ribuan(split['validation'])} citra validasi, dan {ribuan(split['test'])} citra uji.

**Metode.**
- Transfer learning dari bobot ImageNet dengan pelatihan dua tahap: ekstraksi fitur, lalu fine-tuning layer atas.
- Augmentasi data latih: flip horizontal, rotasi, zoom, kontras, dan kecerahan.
- MobileNetV2 sebagai model utama dan DenseNet121 sebagai model pembanding.
- Grad-CAM untuk menjelaskan area citra yang memengaruhi prediksi.
"""
        )
    with b:
        section("Kelas yang dikenali")
        for cls in core.CLASS_NAMES:
            info = core.CLASS_INFO[cls]
            st.markdown(
                f"<p style='margin-bottom:.7rem'><span class='dot' style='display:inline-block;width:9px;height:9px;"
                f"border-radius:50%;background:{info['color']};margin-right:.45rem'></span><b>{info['label']}</b><br>"
                f"<span class='muted'>{info['desc']}</span></p>",
                unsafe_allow_html=True,
            )
    st.info("Aplikasi ini merupakan proyek akademik dan bukan alat diagnosis medis. Hasil prediksi tidak "
            "menggantikan pemeriksaan oleh dokter spesialis mata.", icon=":material/info:")

st.markdown(
    """<div class="footer"><span>Rachel Amanda Fausta · 202310370311386</span>
    <span>Laboratorium Informatika · Universitas Muhammadiyah Malang</span></div>""",
    unsafe_allow_html=True,
)
