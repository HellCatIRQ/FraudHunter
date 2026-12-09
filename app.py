from pathlib import Path

import pandas as pd
import streamlit as st

from fraud_model import ID_COLUMN, TARGET_COLUMN, count_iqr_outliers, load_model, predict_transactions

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "fraud_model.joblib"
TRAIN_CSV = BASE_DIR / "iraq_fraud_train.csv"
TEST_CSV = BASE_DIR / "iraq_fraud_test.csv"

st.set_page_config(
    page_title="درع | مراقبة الاحتيال",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False

dark_mode = bool(st.session_state["dark_mode"])

st.markdown(
    """
    <style>
    :root {
        --ink: #14243a;
        --muted: #748197;
        --blue: #3658d4;
        --teal: #17a887;
        --line: #e7ecf3;
        --surface: #ffffff;
    }

    html, body, [class*="css"], button, input, textarea, select {
        font-family: 'Segoe UI', Tahoma, Arial, sans-serif;
    }
    .stApp {
        direction: rtl;
        background:
            radial-gradient(ellipse at 86% 0%, rgba(84, 112, 225, .08), transparent 34rem),
            #f5f7fb;
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] { direction: rtl; }
    [data-testid="stMainBlockContainer"] { max-width: 1440px; padding: 2rem 2.4rem 3rem; }
    [data-testid="stSidebar"] {
        direction: rtl;
        background: #101c32;
        border: 0;
    }
    [data-testid="stSidebar"][data-collapsed="true"] { overflow: hidden !important; }
    [data-testid="stSidebar"][data-collapsed="true"] [data-testid="stSidebarContent"] {
        display: none !important;
    }
    [data-testid="stSidebarResizeHandle"] { display: none !important; }
    [data-testid="stSidebar"] * { color: #edf2ff; }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #d3ddf2; }
    [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBar"] { background: #31415e; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #aab8d0; line-height: 1.8; }
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }

    .hero {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
        min-height: 220px;
        margin: .2rem 0 1.4rem;
        padding: 2.3rem 2.7rem;
        border: 1px solid rgba(255,255,255,.1);
        border-radius: 28px;
        color: #fff;
        background: linear-gradient(118deg, #111e35 0%, #1b3155 57%, #344cb1 100%);
        box-shadow: 0 20px 50px rgba(27, 46, 85, .16);
    }
    .hero:after {
        content: "";
        position: absolute;
        left: -90px;
        bottom: -180px;
        width: 390px;
        height: 390px;
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 50%;
        box-shadow: 0 0 0 35px rgba(255,255,255,.025), 0 0 0 75px rgba(255,255,255,.02);
    }
    .hero-copy { z-index: 1; }
    .hero-kicker {
        display: inline-flex;
        align-items: center;
        gap: .55rem;
        margin-bottom: .85rem;
        color: #c5d2f3;
        font-size: .88rem;
        font-weight: 600;
    }
    .live-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #4fe0b0;
        box-shadow: 0 0 0 5px rgba(79,224,176,.13);
    }
    .hero h1 {
        margin: 0;
        color: #fff;
        font-size: clamp(2rem, 3.2vw, 3rem);
        line-height: 1.25;
        font-weight: 700;
        letter-spacing: -.04em;
    }
    .hero p {
        max-width: 670px;
        margin: .8rem 0 0;
        color: #c4cfe4;
        font-size: 1rem;
        line-height: 1.9;
    }
    .hero-icon {
        z-index: 1;
        display: grid;
        place-items: center;
        flex: 0 0 108px;
        width: 108px;
        height: 108px;
        border: 1px solid rgba(255,255,255,.2);
        border-radius: 30px;
        background: rgba(255,255,255,.09);
        font-size: 3.5rem;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.15);
    }
    .model-chip {
        display: inline-flex;
        gap: .5rem;
        align-items: center;
        margin-top: 1.15rem;
        padding: .48rem .8rem;
        border: 1px solid rgba(255,255,255,.17);
        border-radius: 999px;
        background: rgba(255,255,255,.09);
        color: #e7ecff;
        font-size: .83rem;
        white-space: nowrap;
    }
    .section-heading {
        margin: 1.7rem 0 .25rem;
        color: var(--ink);
        font-size: 1.28rem;
        font-weight: 700;
    }
    .section-subtitle { margin: 0 0 1rem; color: var(--muted); font-size: .93rem; }
    [data-testid="stMetric"] {
        min-height: 126px;
        padding: 1.1rem 1.25rem;
        border: 1px solid var(--line);
        border-radius: 18px;
        background: var(--surface);
        box-shadow: 0 5px 18px rgba(26,42,73,.035);
        text-align: right;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: .86rem; }
    [data-testid="stMetricValue"] { color: var(--ink); font-size: 1.85rem; font-weight: 700; }
    [data-testid="stTabs"] { margin-top: 1.4rem; }
    [data-testid="stTabs"] [role="tablist"] {
        gap: .5rem;
        padding: .45rem;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: #edf1f7;
    }
    [data-testid="stTabs"] button[role="tab"] {
        min-height: 46px;
        border-radius: 12px;
        color: #627087;
        font-weight: 600;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #20345d;
        background: #fff;
        box-shadow: 0 2px 8px rgba(25,39,66,.08);
    }
    [data-testid="stTabs"] [data-testid="stTabContent"] { padding: 1.1rem .1rem; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line) !important;
        border-radius: 20px !important;
        background: #fff;
        box-shadow: 0 8px 26px rgba(26,42,73,.045);
    }
    [data-testid="stForm"] { border: 0; padding: 0; }
    [data-testid="stWidgetLabel"] p { color: #34445d; font-weight: 600; }
    input, textarea, [data-baseweb="select"] > div {
        border-radius: 11px !important;
    }
    [data-testid="stFormSubmitButton"] button,
    [data-testid="stDownloadButton"] button {
        min-height: 46px;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(105deg, #3459d5, #5473e2);
        color: #fff;
        font-weight: 700;
        box-shadow: 0 7px 16px rgba(53,88,212,.18);
        transition: transform .18s ease, box-shadow .18s ease;
    }
    [data-testid="stFormSubmitButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 20px rgba(53,88,212,.25);
        color: #fff;
    }
    [data-testid="stProgressBar"] > div > div { background: linear-gradient(90deg, #20b38a, #e6a23c, #e05b65); }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
    .result-label { color: var(--muted); font-size: .9rem; }
    .footer-note {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid var(--line);
        color: #8792a4;
        font-size: .82rem;
        text-align: center;
    }
    @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] { padding: 1rem 1rem 2rem; }
        .hero { display: block; min-height: 0; padding: 1.5rem; border-radius: 21px; }
        .hero-icon { display: none; }
        .hero-copy { max-width: 100%; overflow-wrap: anywhere; }
        .hero p { font-size: .9rem; }
        .model-chip { max-width: 100%; white-space: normal; flex-wrap: wrap; }
        [data-testid="stHorizontalBlock"] {
            display: grid !important;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: .7rem;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            width: auto !important;
            min-width: 0 !important;
            flex: none !important;
        }
        [data-testid="stTabs"] [role="tablist"] { flex-wrap: wrap; }
        [data-testid="stMetric"] { min-height: 105px; padding: .9rem; }
        [data-testid="stMetricValue"] { font-size: 1.45rem; }
    }
    @media (max-width: 480px) {
        .hero { padding: 1.35rem; }
        .hero h1 { font-size: 1.7rem; }
        [data-testid="stHorizontalBlock"] { grid-template-columns: minmax(0, 1fr); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if dark_mode:
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background: #0b1220 !important;
            color: #e4ebf6 !important;
        }
        [data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"] {
            background: #121d2f !important;
            border-color: #29364c !important;
            color: #e4ebf6 !important;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p,
        [data-testid="stMetricValue"], [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMarkdownContainer"] h4, [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
            color: #d3deef !important;
        }
        [data-testid="stTabs"] [role="tablist"] {
            background: #111b2b !important;
            border-color: #29364c !important;
        }
        [data-testid="stTabs"] button[role="tab"] { color: #b7c4d9 !important; }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            background: #263650 !important;
            color: #f3f6fc !important;
        }
        input, textarea, [data-baseweb="select"] > div,
        [data-testid="stNumberInput"] button {
            background: #111b2b !important;
            border-color: #34425a !important;
            color: #e4ebf6 !important;
        }
        [data-testid="stDataFrame"], [data-testid="stFileUploader"] {
            background: #121d2f !important;
            border-color: #29364c !important;
        }
        [data-testid="stAlert"] { color: #edf2fb !important; }
        .section-heading { color: #edf2fb !important; }
        .section-subtitle, .footer-note { color: #9cabc1 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

if not MODEL_PATH.is_file():
    st.error("ما لكيت النموذج المدرّب. شغّل `python train.py` بالبداية.")
    st.stop()

bundle = load_model(MODEL_PATH)
metrics = bundle["metrics"]
selected_metrics = metrics["cross_validation_metrics"][metrics["selected_model"]]
selected_confusion = selected_metrics["confusion_matrix"]
validation_fraud_count = selected_confusion[1][0] + selected_confusion[1][1]
detected_fraud_count = selected_confusion[1][1]

st.markdown(
    f"""
    <section class="hero">
        <div class="hero-copy">
            <div class="hero-kicker"><span class="live-dot"></span> نظام مراقبة المعاملات</div>
            <h1>درع — أمان أذكى لمدفوعاتك</h1>
            <p>حلّل المعاملات، اكتشف إشارات الاحتيال، وراجع النتائج من لوحة واحدة مبنية على بيانات التحدي العراقي.</p>
            <span class="model-chip"><span>✦ النموذج النشط:</span><b dir="ltr">{metrics["selected_model"]}</b></span>
        </div>
        <div class="hero-icon">🛡️</div>
    </section>
    """,
    unsafe_allow_html=True,
)

appearance_col, _ = st.columns([1, 5])
appearance_col.toggle("🌙 الوضع الداكن", key="dark_mode")

metric_columns = st.columns(4)
metric_columns[0].metric("F1 — تحقق 5 طيات", f"{selected_metrics['f1']:.1%}", help="مقياس توازن الدقة والاسترجاع على تحقق متقاطع طبقي.")
metric_columns[1].metric(
    "اكتشاف الاحتيال — Recall",
    f"{selected_metrics['recall']:.1%}",
    help=f"اكتشف النموذج {detected_fraud_count} من {validation_fraud_count} حالة احتيال خارج طيات التدريب.",
)
metric_columns[2].metric("دقة التنبيهات — Precision", f"{selected_metrics['precision']:.1%}", help="نسبة التنبيهات الصحيحة في التحقق المتقاطع.")
metric_columns[3].metric("حالات التدريب", f"{metrics['fraud_rows']} / {metrics['training_rows']}", help="عدد الحالات الاحتيالية من مجموع بيانات التدريب.")
st.caption(
    f"الأداء المعروض من تحقق طبقي بـ{metrics['cross_validation_folds']} طيات: "
    f"اكتُشفت {detected_fraud_count} من {validation_fraud_count} حالة احتيال. "
    "هذا تقدير على البيانات المتاحة، وليس ضماناً للأداء على معاملات جديدة."
)

with st.sidebar:
    st.markdown("## ⚙️ إعدادات الفحص")
    st.caption("غيّر حد القرار حسب حاجتك: خفض الحد يلتقط حالات أكثر وقد يزيد الإنذارات.")
    threshold = st.slider(
        "حد الاشتباه",
        min_value=0.10,
        max_value=0.90,
        value=float(bundle.get("threshold", 0.5)),
        step=0.05,
        format="%.2f",
    )
    st.markdown("---")
    st.markdown("### 🧠 النموذج")
    st.markdown(f"**{metrics['selected_model']}**")
    st.caption(f"تدرّب على {metrics['training_rows']} معاملة، منها {metrics['fraud_rows']} احتيالية.")
    st.markdown("---")
    st.caption("درع أداة مساعدة للفرز، والنتيجة لا تستبدل المراجعة البشرية.")

tab_single, tab_batch, tab_about = st.tabs(
    ["🔎  فحص معاملة", "📂  فحص ملف CSV", "📊  نظرة على البيانات"]
)

with tab_single:
    st.markdown('<div class="section-heading">فحص معاملة جديدة</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-subtitle">أدخل تفاصيل العملية، وسيحسب النموذج احتمال الاشتباه فوراً.</p>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        with st.form("single_transaction"):
            identity_col, transaction_col = st.columns(2)
            with identity_col:
                st.markdown("#### 🧾 معلومات المعاملة")
                transaction_id = st.text_input("رقم المعاملة", value="DEMO-001")
                city = st.selectbox(
                    "المدينة",
                    ["Baghdad", "Basra", "Erbil", "Najaf", "Karbala", "Nineveh", "Sulaymaniyah"],
                )
                payment = st.selectbox(
                    "وسيلة الدفع",
                    ["QiCard", "ZainCash", "AsiaHawala", "MasterCard_Rafidain", "FIB_Card"],
                )
                merchant = st.selectbox(
                    "فئة التاجر",
                    [
                        "Online_Shopping",
                        "Electronics",
                        "Restaurant",
                        "Supermarket",
                        "Travel_Booking",
                        "Telecom_Recharge",
                        "Fuel_Station",
                    ],
                )
            with transaction_col:
                st.markdown("#### 📱 الجهاز والنشاط")
                device = st.selectbox(
                    "نوع الجهاز", ["Android", "iOS", "Web_Browser", "POS_Terminal"]
                )
                hour = st.slider("ساعة العملية", 0, 23, 14)
                amount = st.number_input("المبلغ (دينار عراقي)", min_value=0.0, value=100000.0, step=10000.0)
                distance = st.number_input("المسافة عن المنزل (كم)", min_value=0.0, value=5.0, step=1.0)
                activity_col, age_col, ip_col = st.columns(3)
                tx_count = activity_col.number_input("عمليات آخر ساعة", min_value=0, value=1)
                account_age = age_col.number_input("عمر الحساب (يوم)", min_value=0, value=365)
                foreign_ip = ip_col.selectbox(
                    "IP أجنبي؟", [0, 1], format_func=lambda value: "نعم" if value else "لا"
                )
            submitted = st.form_submit_button("حلّل المعاملة  ←", type="primary", use_container_width=True)

    if submitted:
        transaction = pd.DataFrame(
            [
                {
                    ID_COLUMN: transaction_id.strip() or "UNKNOWN",
                    "City": city,
                    "Payment_Method": payment,
                    "Merchant_Category": merchant,
                    "Device_Type": device,
                    "Hour_of_Day": hour,
                    "Amount_IQD": amount,
                    "Distance_From_Home_km": distance,
                    "Tx_Count_Last_1H": tx_count,
                    "Account_Age_Days": account_age,
                    "Is_Foreign_IP": foreign_ip,
                }
            ]
        )
        prediction = predict_transactions(transaction, bundle, threshold).iloc[0]
        probability = float(prediction["Fraud_Probability"])
        flagged = bool(prediction[TARGET_COLUMN])
        with st.container(border=True):
            st.markdown("#### نتيجة التحليل")
            result_col, probability_col = st.columns([1.5, 1])
            with result_col:
                if flagged:
                    st.error("⚠️ تجاوزت المعاملة حد الاشتباه — يوصى بمراجعتها.")
                else:
                    st.success("✓ المعاملة دون حد الاشتباه المحدد حالياً.")
                st.caption(f"رقم المعاملة: {transaction_id.strip() or 'UNKNOWN'}")
            with probability_col:
                st.metric("احتمال الاحتيال التقديري", f"{probability:.1%}")
                st.progress(probability, text=f"حد الاشتباه: {threshold:.0%}")
        st.caption("النتيجة تقدير آلي للمساندة فقط، وليست قراراً نهائياً برفض الدفع.")

with tab_batch:
    st.markdown('<div class="section-heading">فحص مجموعة معاملات</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-subtitle">ارفع CSV بالأعمدة المطلوبة، وراجع الحالات المشتبه بها ثم نزّل ملف التسليم.</p>',
        unsafe_allow_html=True,
    )
    if TEST_CSV.is_file():
        sample_data = pd.read_csv(TEST_CSV).head(5).to_csv(index=False).encode("utf-8")
        st.download_button(
            "تنزيل ملف تجريبي للأعمدة المطلوبة",
            data=sample_data,
            file_name="sample_transactions.csv",
            mime="text/csv",
        )
    uploaded_file = st.file_uploader("اختر ملف CSV", type=["csv"], help="يجب أن يحتوي على Transaction_ID وحقول بيانات المعاملة.")
    if uploaded_file is not None:
        try:
            batch = pd.read_csv(uploaded_file)
            results = predict_transactions(batch, bundle, threshold)
            flagged = int(results[TARGET_COLUMN].sum())
            total = len(results)
            summary_col1, summary_col2, summary_col3 = st.columns(3)
            summary_col1.metric("إجمالي العمليات", total)
            summary_col2.metric("تجاوزت حد الاشتباه", flagged)
            summary_col3.metric("دون حد الاشتباه", total - flagged)
            st.dataframe(
                results,
                width="stretch",
                hide_index=True,
                column_config={
                    "Fraud_Probability": st.column_config.ProgressColumn(
                        "احتمال الاحتيال",
                        format="percent",
                        min_value=0,
                        max_value=1,
                    )
                },
            )
            submission = results.loc[:, [ID_COLUMN, TARGET_COLUMN]].to_csv(index=False).encode("utf-8")
            st.download_button(
                "تنزيل ملف التسليم",
                data=submission,
                file_name="submission_track2.csv",
                mime="text/csv",
                type="primary",
            )
        except (ValueError, KeyError, pd.errors.ParserError) as error:
            st.error(f"تعذر تحليل الملف: {error}")

with tab_about:
    st.markdown('<div class="section-heading">صورة سريعة عن بيانات التحدي</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-subtitle">توزيع الفئات، جودة البيانات، وأداء النموذج على مجموعة التحقق.</p>',
        unsafe_allow_html=True,
    )
    if TRAIN_CSV.is_file():
        training = pd.read_csv(TRAIN_CSV)
        normal_count = int((training[TARGET_COLUMN] == 0).sum())
        fraud_count = int((training[TARGET_COLUMN] == 1).sum())
        chart_col, summary_col = st.columns([1.2, 1])
        with chart_col:
            with st.container(border=True):
                st.markdown("#### توازن الفئات")
                total_count = normal_count + fraud_count
                for label, count in (("سليمة", normal_count), ("احتيالية", fraud_count)):
                    st.progress(
                        count / total_count if total_count else 0,
                        text=f"{label} · {count:,} معاملة",
                    )
        with summary_col:
            with st.container(border=True):
                st.markdown("#### جودة البيانات")
                st.metric("إجمالي المعاملات", len(training))
                quality_col1, quality_col2 = st.columns(2)
                quality_col1.metric("قيم مفقودة", int(training.isna().sum().sum()))
                quality_col2.metric("قيم شاذة مرصودة", count_iqr_outliers(training))
                st.caption(f"نسبة الاحتيال في بيانات التدريب: {fraud_count / len(training):.1%}")
    with st.container(border=True):
        st.markdown("#### مقارنة النماذج — تحقق متقاطع 5 طيات")
        evaluation_rows = []
        for model_name, scores in metrics["cross_validation_metrics"].items():
            evaluation_rows.append(
                {
                    "النموذج": model_name,
                    "Precision": scores["precision"],
                    "Recall": scores["recall"],
                    "F1": scores["f1"],
                    "ROC-AUC": scores["roc_auc"],
                }
            )
        st.dataframe(
            pd.DataFrame(evaluation_rows).set_index("النموذج"),
            width="stretch",
            column_config={
                column: st.column_config.NumberColumn(format="percent")
                for column in ["Precision", "Recall", "F1", "ROC-AUC"]
            },
        )
    st.info(
        "تم تنظيف القيم غير المنطقية، تعويض المفقودات، ترميز الفئات، ومقارنة النماذج "
        "على تقسيم تحقق طبقي. أسماء الأعمدة المستخدمة تطابق CSV الفعلي، وليس الأسماء المختلفة "
        "الواردة في بعض أجزاء ملف PDF."
    )

st.markdown(
    '<div class="footer-note">درع • نموذج تجريبي للمساعدة على اكتشاف الاحتيال — راجع التنبيهات قبل اتخاذ أي إجراء.</div>',
    unsafe_allow_html=True,
)
