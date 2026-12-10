"""SpamLens — interactive academic demo. Run: python -m streamlit run app.py"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.nltk_setup import ensure_nltk_resources
ensure_nltk_resources()
from src.preprocessing import preprocess
from src.inference import ROOT, ASSETS, FEATURES, REPS, artifact, predict_preprocessed, patterns, pairwise, contributions, extra_measures
from src.demo_emails import DEMOS, SIM_DEMOS

st.set_page_config(page_title='SpamLens | Email Intelligence', page_icon='🔷', layout='wide', initial_sidebar_state='expanded')
BLUE='#2458D3'; NAVY='#14243D'; TEAL='#087D83'; RED='#C94351'; GRAY='#64748B'
COLORS=['#2458D3','#087D83','#8B5CF6']
st.markdown('''<style>
.block-container{max-width:1440px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#FFFFFF;border-right:1px solid #E1E7F0}
[data-testid="stSidebar"] .stRadio label{padding:5px 0}
[data-testid="stMetric"]{background:white;border:1px solid #DFE6F2;border-radius:14px;padding:16px 18px;min-height:110px}
[data-testid="stMetricValue"]{font-size:1.8rem;letter-spacing:-.04em;color:#14243D}
.stButton>button,.stDownloadButton>button{border-radius:9px;font-weight:600}
[data-testid="stDataFrame"]{border-radius:10px}
.hero{background:linear-gradient(120deg,#14243D,#2458D3);border-radius:18px;padding:28px 32px;color:#fff;margin-bottom:24px}
.hero h1{color:#fff;font-size:2.15rem;margin:5px 0 10px;letter-spacing:-.04em}.hero p{color:#E2ECFF;margin:0;font-size:1rem;max-width:850px}
.eyebrow{font-size:.72rem;letter-spacing:.15em;font-weight:700;text-transform:uppercase;color:#C4D9FF}
.brand{font-size:1.7rem;font-weight:800;letter-spacing:-.06em;color:#14243D}.brand span{color:#2458D3}
.smallnote{color:#64748B;font-size:.82rem} .stTabs [data-baseweb="tab-list"]{gap:12px;flex-wrap:wrap}.stTabs [data-baseweb="tab"]{font-weight:600}
</style>''',unsafe_allow_html=True)

@st.cache_data
def read_csv(name): return pd.read_csv(ASSETS/name)
@st.cache_data
def meta(): return json.loads((ASSETS/'metadata.json').read_text())

def hero(num,title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">SPAMLENS / {num}</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)

def metrics(items):
    for col,(label,value,help_text) in zip(st.columns(len(items)),items): col.metric(label,value,help=help_text)

_plot_counter = 0
def showfig(fig):
    global _plot_counter
    _plot_counter += 1
    fig.update_layout(template='plotly_white',font=dict(family='Arial',color=NAVY,size=12),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='white',margin=dict(l=16,r=16,t=38,b=24),legend_title_text='',hoverlabel=dict(bgcolor='white',font_color=NAVY))
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'responsive':True},key=f'chart_{_plot_counter}')

def figure_file(name,caption=''):
    p=ASSETS/'figures'/name
    if p.exists(): st.image(str(p),caption=caption,use_container_width=True)

def rep_select(key,index=1): return st.selectbox('Text representation',list(REPS),index=index,format_func=REPS.get,key=key)

def load_demo_form(prefix):
    options=['Custom email']+list(DEMOS)
    def changed():
        s,b=DEMOS.get(st.session_state[prefix+'_demo'],('',''))
        st.session_state[prefix+'_subject']=s; st.session_state[prefix+'_body']=b
    st.selectbox('Load a built-in example',options,key=prefix+'_demo',on_change=changed)
    subject=st.text_input('Subject',key=prefix+'_subject',max_chars=1000)
    body=st.text_area('Email content',key=prefix+'_body',height=155,max_chars=20000)
    return subject,body

def safe_text(t):
    # Plain text, not clickable HTML; demo/user supplied text only.
    st.code(t or '(empty)',language=None)

def show_trace(trace):
    metrics([('Original words',len(trace['raw'].split()),'Whitespace-separated original words'),('Cleaned tokens',len(trace['tokens']),'Treebank tokenizer'),('Retained tokens',len(trace['filtered']),'After removing stopwords')])
    with st.expander('01  Original combined subject + message',expanded=False): safe_text(trace['raw'])
    with st.expander('02  Lowercase, HTML, URL, email and symbol removal',expanded=True): safe_text(trace['cleaned'])
    with st.expander('03  Tokenization & stopword removal',expanded=True):
        a,b=st.columns(2)
        with a: st.caption('All tokens'); safe_text(' | '.join(trace['tokens']))
        with b: st.caption('Removed stopwords'); safe_text(' | '.join(trace['removed']))
        st.caption('Negation words no, not and nor are preserved.'); safe_text(trace['clean'])
    with st.expander('04  Morphological normalization',expanded=True):
        a,b=st.columns(2)
        with a: st.caption('Porter stemming'); safe_text(trace['stemmed'])
        with b: st.caption('WordNet lemmatization'); safe_text(trace['lemmatized'])
        if trace['tags']:
            st.dataframe(pd.DataFrame({'Token':trace['filtered'],'POS':[t[1] for t in trace['tags']],'Stem':trace['stemmed'].split(),'Lemma':trace['lemmatized'].split()}),hide_index=True,use_container_width=True)

def scores(): return read_csv('ai_assisted_cluster_scores.csv')

def cluster_name(c,rep):
    if rep!='lemmatized': return f'Cluster {c}'
    s=scores(); v=s.loc[s.cluster==int(c),'cluster_name']; return str(v.iloc[0]) if len(v) else f'Cluster {c}'

def show_patterns(trace):
    st.caption('Pattern matching uses the full-dataset lemmatized TF-IDF vectorizer and its matching K-Means model, independently of the classifier representation.')
    res=patterns(trace['lemmatized'])
    if res is None: st.warning('No informative overlap with the spam centroids.'); return
    df,km_id=res; df=df.copy(); df['Pattern']=[cluster_name(c,'lemmatized') for c in df.Cluster]
    showfig(px.bar(df.sort_values('Cosine similarity'),x='Cosine similarity',y='Pattern',orientation='h',color_discrete_sequence=[TEAL],range_x=[0,1],hover_data=['Cluster']))
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.info(f'Standard K-Means Euclidean assignment: Cluster {km_id}. Cosine ranking and Euclidean assignment may differ because centroids are not normalized.')
    st.caption('An exploratory match, not a verified subtype or phishing diagnosis.')

def overview():
    import base64
    import inspect

    m = meta()
    ev = read_csv('evaluation_summary.csv')
    best = ev.loc[ev.knn_accuracy.idxmax()]

    spam = m['classes']['spam']
    ham = m['classes']['ham']
    total = m['cleaned']

    k_results = read_csv('k_selection_results.csv')

    eligible = (
        k_results[k_results.k >= 5]
        .groupby('k')
        .silhouette.mean()
    )

    cluster_k = int(eligible.idxmax())

    tuning = read_csv('knn_validation_k_selection.csv')

    chosen = tuning.sort_values(
        ['f1', 'k'],
        ascending=[False, True]
    ).iloc[0]

    knn_k = int(chosen.k)
    best_rep = str(best.representation)

    cm = np.asarray(m['confusion_matrices'][best_rep])
    correct = int(np.trace(cm))

    rep_names = {
        'clean': 'Clean',
        'stemmed': 'Stemmed',
        'lemmatized': 'Lemmatized'
    }

    def html(markup):
        st.markdown(
            ''.join(line.strip() for line in markup.splitlines()),
            unsafe_allow_html=True
        )

    # ==========================================
    # OVERVIEW STYLING
    # ==========================================

    html('''<style>

    .ov-hero {
        background: radial-gradient(
            ellipse at 90% 15%,
            #193663 0%,
            #0d192e 42%,
            #080f20 80%
        );
        border-radius: 22px;
        padding: 32px;
        color: #ffffff;
        margin-bottom: 12px;
        overflow: hidden;
    }

    .ov-top {
        display: flex;
        align-items: center;
        gap: 20px;
    }

    .ov-copy {
        flex: 1;
        min-width: 0;
    }

    .ov-eyebrow {
        color: #93c5fd;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
    }

    .ov-hero h1 {
        font-size: clamp(28px, 3.4vw, 48px);
        line-height: 1.12;
        letter-spacing: -1.8px;
        color: white;
        margin: 15px 0;
    }

    .ov-hero h1 span {
        color: #60a5fa;
    }

    .ov-hero p {
        color: #b7c8e2;
        font-size: 15px;
        line-height: 1.65;
        margin: 0 0 15px;
    }

    .ov-art {
        width: 30%;
        max-width: 260px;
        min-width: 130px;
    }

    .ov-tags {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }

    .ov-tags span {
        border: 1px solid #344a69;
        background: #15243b;
        padding: 5px 10px;
        border-radius: 7px;
        color: #c7d9f3;
        font-size: 12px;
    }

    .ov-kpis {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin-top: 26px;
        border-top: 1px solid #30415c;
        padding-top: 22px;
    }

    .ov-kpi {
        padding: 14px;
        background: #ffffff08;
        border: 1px solid #30415c;
        border-radius: 12px;
        min-width: 0;
    }

    .ov-kpi b {
        display: block;
        font-size: clamp(23px, 2.4vw, 34px);
        color: #ffffff;
        letter-spacing: -1px;
    }

    .ov-kpi small {
        display: block;
        color: #b6c8e3;
        font-size: 12px;
    }

    .ov-kpi em {
        display: block;
        color: #93c5fd;
        font-style: normal;
        font-size: 11px;
        margin-top: 6px;
    }

    .ov-insight {
        background: white;
        border: 1px solid #e0e7f1;
        border-left: 3px solid #2458d3;
        border-radius: 12px;
        padding: 16px;
        color: #334155;
        line-height: 1.55;
        font-size: 14px;
        min-height: 112px;
    }

    .ov-insight b {
        display: block;
        color: #14243d;
        margin-bottom: 6px;
    }

    .ov-stat {
        background: white;
        border: 1px solid #e0e7f1;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 6px;
    }

    .ov-stat b {
        display: block;
        font-size: 28px;
        color: #14243d;
    }

    .ov-stat small {
        color: #64748b;
        font-size: 13px;
    }

    .ov-stage-title {
        font-size: 12px;
        font-weight: 700;
        color: #2458d3;
        letter-spacing: 1.4px;
    }

    .ov-output {
        background: #edf3ff;
        border: 1px solid #dce7fb;
        border-radius: 12px;
        padding: 15px;
        color: #14243d;
        margin-top: 10px;
    }

    .ov-output small {
        display: block;
        color: #2458d3;
        font-weight: 700;
        font-size: 11px;
        letter-spacing: 1px;
        margin-bottom: 5px;
    }

    [class*="st-key-ovstage_"] button {
        min-height: 58px;
        border-radius: 11px;
        justify-content: flex-start;
        padding: 12px;
        font-weight: 600;
    }

    [class*="st-key-ovstage_"] button[kind="primary"],
    [class*="st-key-ovstage_"] button[data-testid="stBaseButton-primary"] {
        background: #14243d !important;
        color: white !important;
        border-color: #14243d !important;
    }

    @media(max-width:850px) {
        .ov-kpis {
            grid-template-columns: repeat(2,minmax(0,1fr));
        }
        .ov-art {width: 24%}
        .ov-hero {padding: 23px}
    }

    @media(max-width:520px) {
        .ov-art {display: none}
        .ov-hero {padding: 18px}
        .ov-kpi {padding: 10px}
    }

    </style>''')

    # ==========================================
    # ANIMATED NETWORK VISUAL
    # ==========================================

    svg = '''<svg xmlns="http://www.w3.org/2000/svg"
        viewBox="0 0 240 240">

        <g fill="none" stroke="#60a5fa"
           stroke-opacity=".28" stroke-dasharray="4 6">

            <circle cx="120" cy="120" r="48"/>
            <circle cx="120" cy="120" r="77"/>
            <circle cx="120" cy="120" r="105"/>

            <path d="M120 120L30 48
                     M120 120L185 32
                     M120 120L218 110
                     M120 120L193 198
                     M120 120L47 197
                     M120 120L19 130"/>
        </g>

        <g fill="#60a5fa">
            <circle cx="30" cy="48" r="5"/>
            <circle cx="185" cy="32" r="4"/>
            <circle cx="218" cy="110" r="5"/>
            <circle cx="193" cy="198" r="4"/>
            <circle cx="47" cy="197" r="5"/>
            <circle cx="19" cy="130" r="4"/>
        </g>

        <circle cx="120" cy="120" r="45"
                fill="none" stroke="#60a5fa"
                stroke-width="2">

            <animate attributeName="r"
                values="45;105" dur="3.5s"
                repeatCount="indefinite"/>

            <animate attributeName="opacity"
                values=".7;0" dur="3.5s"
                repeatCount="indefinite"/>

        </circle>

        <rect x="68" y="79" width="100" height="73"
              rx="13" fill="#14243d"
              stroke="#93c5fd" stroke-width="2"/>

        <path d="M77 91L118 122L159 91"
              fill="none" stroke="#93c5fd"
              stroke-width="3" stroke-linejoin="round"/>

        <circle cx="159" cy="153" r="24"
                fill="#0d192e" stroke="#60a5fa"
                stroke-width="4"/>

        <path d="M176 170L194 188"
              stroke="#60a5fa" stroke-width="7"
              stroke-linecap="round"/>

        <path d="M148 153L156 161L171 145"
              fill="none" stroke="#93c5fd"
              stroke-width="3" stroke-linecap="round"
              stroke-linejoin="round"/>

    </svg>'''

    image = base64.b64encode(svg.encode()).decode()

    # ==========================================
    # HERO + KPI CARDS
    # ==========================================

    html(f'''
    <div class="ov-hero">

        <div class="ov-top">

            <div class="ov-copy">

                <div class="ov-eyebrow">
                    EMAIL INTELLIGENCE PLATFORM
                </div>

                <h1>
                    Uncover the intelligence<br>
                    <span>behind every email.</span>
                </h1>

                <p>
                    Detect spam, measure textual similarity
                    and discover recurring patterns through
                    classical data mining and explainable
                    machine learning.
                </p>

                <div class="ov-tags">
                    <span>TF-IDF</span>
                    <span>Cosine Similarity</span>
                    <span>K-Means</span>
                    <span>KNN</span>
                </div>

            </div>

            <img class="ov-art"
                 src="data:image/svg+xml;base64,{image}"
                 alt="Email analysis network">

        </div>

        <div class="ov-kpis">

            <div class="ov-kpi">
                <small>Prepared Emails</small>
                <b>{total:,}</b>
                <em>Enron-Spam corpus</em>
            </div>

            <div class="ov-kpi">
                <small>Best Test Accuracy</small>
                <b>{best.knn_accuracy:.2%}</b>
                <em>{rep_names[best_rep]} TF-IDF +
                    Cosine KNN (K={knn_k})</em>
            </div>

            <div class="ov-kpi">
                <small>Spam Clusters</small>
                <b>{cluster_k}</b>
                <em>Per representation</em>
            </div>

            <div class="ov-kpi">
                <small>Text Representations</small>
                <b>{len(REPS)}</b>
                <em>Clean / Stemmed / Lemmatized</em>
            </div>

        </div>

    </div>
    ''')

    # ==========================================
    # DATASET EXPLORER
    # ==========================================

    st.subheader('Dataset Explorer')

    a, b = st.columns([1, 2])

    with a:

        st.markdown('**Class Distribution**')

        df = pd.DataFrame({
            'Class': ['Spam', 'Ham'],
            'Emails': [spam, ham]
        })

        fig = px.pie(
            df,
            names='Class',
            values='Emails',
            hole=.65,
            color='Class',
            color_discrete_map={
                'Spam': BLUE,
                'Ham': TEAL
            }
        )

        fig.update_traces(
            textinfo='percent',
            sort=False
        )

        fig.add_annotation(
            text=f'<b>{total:,}</b><br>Emails',
            x=.5,
            y=.5,
            showarrow=False,
            font=dict(size=17, color=NAVY)
        )

        fig.update_layout(
            height=350,
            legend=dict(
                orientation='h',
                y=-.12
            )
        )

        showfig(fig)

        st.caption(
            f'Spam: {spam:,} | Ham: {ham:,}'
        )

        html('''
        <div class="ov-insight">
            <b>Balanced Dataset</b>
            Both classes are nearly equally represented,
            reducing concerns about major class imbalance.
        </div>
        ''')

    with b:

        st.markdown('**Email Length Distribution**')

        hist = read_csv('word_histogram.csv').copy()
        hist['Class'] = hist['Class'].str.capitalize()

        fig = px.bar(
            hist,
            x='Words',
            y='Count',
            color='Class',
            barmode='overlay',
            opacity=.65,
            color_discrete_map={
                'Spam': BLUE,
                'Ham': TEAL
            },
            labels={
                'Words': 'Words per prepared email (bin midpoint)'
            }
        )

        fig.update_layout(
            height=350,
            legend=dict(
                orientation='h',
                y=1.12
            ),
            hovermode='x unified'
        )

        showfig(fig)

        st.caption(
            "Overlapping bars create a blended shade; "
            "there are only two classes. "
            f"Display capped at {m['word_histogram_cutoff']:,} "
            "words (99th percentile)."
        )

        html('''
        <div class="ov-insight">
            <b>Right-Skewed Distribution</b>
            Most emails are relatively short.
            Spam and ham lengths overlap, so length
            alone is insufficient for classification.
        </div>
        ''')

    # ==========================================
    # DATA QUALITY
    # ==========================================

    st.subheader('Data Quality')

    def stat(col, label, value):
        with col:
            html(f'''
            <div class="ov-stat">
                <small>{label}</small>
                <b>{value}</b>
            </div>
            ''')

    for col, (label, value) in zip(
        st.columns(3),
        [
            ('Original Emails', f"{m['original']:,}"),
            ('Exact Duplicate Raw Rows',
             m['raw_exact_duplicate_rows']),
            ('Removed Rows', m['original'] - total)
        ]
    ):
        stat(col, label, value)

    st.markdown('**Missing Values in Original Data**')

    missing = m['raw_missing']

    for col, (label, value) in zip(
        st.columns(3),
        [
            ('Subject', missing['Subject']),
            ('Message', missing['Message']),
            (
                'Other Columns',
                sum(
                    v for k, v in missing.items()
                    if k not in ('Subject', 'Message')
                )
            )
        ]
    ):
        stat(col, label, value)

    st.caption(
        'Exact duplicate rows are not the same '
        'as duplicate email text.'
    )


    # ==========================================
    # PRESENTATION PROJECT PIPELINE
    # ==========================================

    html('''
    <style>

    .sl-deck {
        background:
            radial-gradient(
                ellipse at top right,
                #142B4B,
                #0B1425 55%
            );
        border: 1px solid #263B58;
        border-radius: 20px;
        padding: 30px;
        margin: 14px 0;
        color: #F1F5F9;
    }

    .sl-deck * {
        box-sizing: border-box;
    }

    .sl-deck-kicker {
        color: #60A5FA;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 10px;
    }

    .sl-deck-title {
        font-size: clamp(24px, 3vw, 36px);
        font-weight: 750;
        letter-spacing: -1px;
        line-height: 1.2;
        color: #F8FAFC;
        margin-bottom: 8px;
    }

    .sl-deck-subtitle {
        color: #A9BBD2;
        font-size: 14px;
        line-height: 1.6;
        margin-bottom: 25px;
    }

    .sl-deck-progress {
        height: 4px;
        background: #233550;
        border-radius: 20px;
        overflow: hidden;
        margin-bottom: 26px;
    }

    .sl-deck-progress-fill {
        height: 100%;
        background: linear-gradient(
            90deg, #3B82F6, #2DD4BF
        );
        border-radius: 20px;
    }

    .sl-deck-grid {
        display: grid;
        grid-template-columns: 1fr 1.1fr;
        gap: 28px;
        align-items: center;
    }

    .sl-deck-section {
        color: #60A5FA;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.7px;
        margin: 18px 0 10px;
    }

    .sl-deck-point {
        display: flex;
        gap: 11px;
        align-items: flex-start;
        font-size: 14px;
        line-height: 1.6;
        color: #D5DFED;
        margin-bottom: 12px;
    }

    .sl-deck-dot {
        width: 7px;
        height: 7px;
        flex-shrink: 0;
        border-radius: 50%;
        background: #60A5FA;
        margin-top: 8px;
    }

    .sl-deck-why {
        color: #B6C7DC;
        font-size: 14px;
        line-height: 1.7;
    }

    .sl-deck-visual {
        background: #0D192C;
        border: 1px solid #263B58;
        border-radius: 16px;
        padding: 20px;
    }

    .sl-deck-visual-label {
        color: #8EA7C6;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-bottom: 16px;
    }

    .sl-deck-flow {
        display: flex;
        flex-direction: column;
        gap: 8px;
    }

    .sl-deck-node {
        border: 1px solid #314965;
        background: #14243D;
        padding: 14px;
        border-radius: 10px;
        text-align: center;
        color: #E2E8F0;
        font-size: 13px;
    }

    .sl-deck-node strong {
        display: block;
        color: #F8FAFC;
        font-size: 22px;
        margin-bottom: 4px;
    }

    .sl-deck-arrow {
        color: #60A5FA;
        font-size: 20px;
        text-align: center;
        line-height: 1.2;
    }

    .sl-deck-metrics {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 10px;
    }

    .sl-deck-metric {
        background: #14243D;
        border: 1px solid #293F5C;
        border-radius: 11px;
        padding: 14px;
        min-width: 0;
    }

    .sl-deck-metric-value {
        font-size: clamp(18px, 2.2vw, 26px);
        font-weight: 750;
        letter-spacing: -0.7px;
        color: #F1F5F9;
        overflow-wrap: anywhere;
    }

    .sl-deck-metric-label {
        color: #A3B6D0;
        font-size: 11px;
        margin-top: 5px;
    }

    .sl-deck-bar-label {
        display: flex;
        justify-content: space-between;
        gap: 10px;
        color: #D5DFED;
        font-size: 12px;
        margin: 14px 0 7px;
    }

    .sl-deck-bar {
        height: 8px;
        border-radius: 8px;
        background: #233550;
        overflow: hidden;
    }

    .sl-deck-bar-fill {
        height: 100%;
        border-radius: 8px;
    }

    .sl-deck-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 12px 0;
    }

    .sl-deck-tag {
        background: #14243D;
        border: 1px solid #314965;
        color: #BFDBFE;
        border-radius: 7px;
        padding: 7px 11px;
        font-size: 12px;
    }

    .sl-deck-result {
        border-top: 1px solid #2B405C;
        padding-top: 20px;
        margin-top: 25px;
        display: flex;
        align-items: center;
        gap: 20px;
    }

    .sl-deck-result-number {
        color: #5EEAD4;
        font-size: clamp(26px, 3.2vw, 40px);
        font-weight: 750;
        letter-spacing: -1.4px;
        line-height: 1.1;
        flex-shrink: 0;
    }

    .sl-deck-result-label {
        color: #5EEAD4;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-bottom: 6px;
    }

    .sl-deck-result-text {
        color: #C4D3E6;
        font-size: 13px;
        line-height: 1.6;
    }

    .sl-deck-note {
        color: #91A6C1;
        font-size: 11px;
        line-height: 1.6;
        margin-top: 15px;
    }

    .sl-deck-split {
        display: flex;
        overflow: hidden;
        height: 30px;
        border-radius: 7px;
        margin: 14px 0;
    }

    .sl-deck-split span {
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 11px;
        font-weight: 700;
        color: white;
    }

    @media (max-width: 850px) {

        .sl-deck-grid {
            grid-template-columns: 1fr;
            gap: 20px;
        }

        .sl-deck {
            padding: 20px;
        }

        .sl-deck-result {
            flex-direction: column;
            align-items: flex-start;
            gap: 10px;
        }

    }

    </style>
    ''')

    st.subheader("Project Pipeline")

    st.caption(
        "Research methodology · Six stages "
        "from raw data to evaluated results"
    )

    deck_stages = [
        "Data",
        "Preprocessing",
        "TF-IDF",
        "Similarity",
        "Clustering",
        "Classification"
    ]

    if "sl_deck_stage" not in st.session_state:
        st.session_state["sl_deck_stage"] = 0

    def select_deck_stage(index):
        st.session_state["sl_deck_stage"] = index

    current = int(st.session_state["sl_deck_stage"])

    if current not in range(6):
        current = 0
        st.session_state["sl_deck_stage"] = 0

    for start_index in (0, 3):

        for j, col in enumerate(st.columns(3)):

            i = start_index + j

            col.button(
                f"{i+1:02d}  {deck_stages[i]}",
                key=f"sl_deck_nav_{i}",
                type="primary" if current == i else "secondary",
                use_container_width=True,
                on_click=select_deck_stage,
                args=(i,)
            )

    # ------------------------------------------
    # REUSABLE PRESENTATION COMPONENTS
    # ------------------------------------------

    def deck_metric(value, label):

        return f'''
        <div class="sl-deck-metric">
            <div class="sl-deck-metric-value">
                {value}
            </div>
            <div class="sl-deck-metric-label">
                {label}
            </div>
        </div>
        '''

    def deck_bar(label, value, maximum, display, color):

        width = (
            min(100, max(0, value / maximum * 100))
            if maximum > 0 else 0
        )

        return f'''
        <div class="sl-deck-bar-label">
            <span>{label}</span>
            <strong>{display}</strong>
        </div>
        <div class="sl-deck-bar">
            <div class="sl-deck-bar-fill"
                style="width:{width:.2f}%;
                background:{color};">
            </div>
        </div>
        '''

    def deck_slide(
        number,
        title,
        subtitle,
        points,
        why,
        visual,
        result,
        result_text,
        note=""
    ):

        bullets = "".join(
            f'''
            <div class="sl-deck-point">
                <span class="sl-deck-dot"></span>
                <span>{point}</span>
            </div>
            '''
            for point in points
        )

        note_html = (
            f'<div class="sl-deck-note">{note}</div>'
            if note else ""
        )

        html(f'''
        <div class="sl-deck">

            <div class="sl-deck-kicker">
                METHODOLOGY / {number:02d} OF 06
            </div>

            <div class="sl-deck-title">
                {title}
            </div>

            <div class="sl-deck-subtitle">
                {subtitle}
            </div>

            <div class="sl-deck-progress">
                <div class="sl-deck-progress-fill"
                    style="width:{number/6*100:.2f}%">
                </div>
            </div>

            <div class="sl-deck-grid">

                <div>

                    <div class="sl-deck-section">
                        WHAT WE DID
                    </div>

                    {bullets}

                    <div class="sl-deck-section">
                        WHY IT MATTERS
                    </div>

                    <div class="sl-deck-why">
                        {why}
                    </div>

                </div>

                <div class="sl-deck-visual">
                    {visual}
                </div>

            </div>

            <div class="sl-deck-result">

                <div class="sl-deck-result-number">
                    {result}
                </div>

                <div>
                    <div class="sl-deck-result-label">
                        KEY RESULT
                    </div>

                    <div class="sl-deck-result-text">
                        {result_text}
                    </div>
                </div>

            </div>

            {note_html}

        </div>
        ''')

    # ==========================================
    # 01 - DATA PREPARATION
    # ==========================================

    if current == 0:

        visual = f'''
        <div class="sl-deck-visual-label">
            DATA PREPARATION FLOW
        </div>

        <div class="sl-deck-flow">

            <div class="sl-deck-node">
                <strong>{m["original"]:,}</strong>
                Original email records
            </div>

            <div class="sl-deck-arrow">↓</div>

            <div class="sl-deck-node">
                Missing values · Subject + Body · Empty records
            </div>

            <div class="sl-deck-arrow">↓</div>

            <div class="sl-deck-node">
                <strong>{total:,}</strong>
                Prepared email records
            </div>

        </div>

        <div class="sl-deck-metrics"
            style="margin-top:14px">

            {deck_metric(f"{spam:,}", "Spam emails")}
            {deck_metric(f"{ham:,}", "Ham emails")}

        </div>
        '''

        deck_slide(
            1,
            "Data Preparation & EDA",
            "Building a reliable foundation for text mining.",
            [
                "Combined the email subject and message body.",
                "Handled missing values and removed unusable records.",
                "Explored class distribution and email lengths."
            ],
            "Reliable input data is essential for meaningful "
            "similarity analysis and model evaluation.",
            visual,
            f"{total:,}",
            "Prepared emails with approximately balanced "
            "spam and ham classes."
        )

    # ==========================================
    # 02 - TEXT PREPROCESSING
    # ==========================================

    elif current == 1:

        vocab = ev.set_index(
            "representation"
        )["vocab_size_before_tfidf"]

        clean_vocab = int(vocab.loc["clean"])
        stem_vocab = int(vocab.loc["stemmed"])
        lemma_vocab = int(vocab.loc["lemmatized"])

        reduction = (
            (clean_vocab - stem_vocab)
            / clean_vocab * 100
        )

        visual = f'''
        <div class="sl-deck-visual-label">
            THREE TEXT REPRESENTATIONS
        </div>

        <div class="sl-deck-node">
            Cleaned & tokenized text
        </div>

        <div class="sl-deck-arrow">↓</div>

        <div class="sl-deck-tags">
            <span class="sl-deck-tag">Clean</span>
            <span class="sl-deck-tag">Porter Stemming</span>
            <span class="sl-deck-tag">WordNet Lemmatization</span>
        </div>

        <div class="sl-deck-visual-label"
            style="margin-top:22px">
            VOCABULARY COMPARISON
        </div>

        {deck_bar(
            "Clean",
            clean_vocab,
            clean_vocab,
            f"{clean_vocab:,}",
            "#60A5FA"
        )}

        {deck_bar(
            "Stemmed",
            stem_vocab,
            clean_vocab,
            f"{stem_vocab:,}",
            "#2DD4BF"
        )}

        {deck_bar(
            "Lemmatized",
            lemma_vocab,
            clean_vocab,
            f"{lemma_vocab:,}",
            "#A78BFA"
        )}
        '''

        deck_slide(
            2,
            "Text Preprocessing",
            "Reducing noise while comparing normalization methods.",
            [
                "Normalized text and removed unnecessary symbols.",
                "Applied tokenization and stopword removal.",
                "Created three independent text representations."
            ],
            "Different word forms can represent similar concepts. "
            "Normalization reduces vocabulary variation and "
            "helps reveal recurring patterns.",
            visual,
            f"{reduction:.2f}%",
            "Vocabulary reduction using stemming "
            "compared with clean text.",
            "Stemming and lemmatization are alternative methods, "
            "not consecutive preprocessing steps."
        )

    # ==========================================
    # 03 - FEATURE EXTRACTION
    # ==========================================

    elif current == 2:

        visual = f'''
        <div class="sl-deck-visual-label">
            TEXT TO NUMERICAL FEATURES
        </div>

        <div class="sl-deck-flow">

            <div class="sl-deck-node">
                "Win a free prize"
            </div>

            <div class="sl-deck-arrow">↓</div>

            <div class="sl-deck-tags">
                <span class="sl-deck-tag">win</span>
                <span class="sl-deck-tag">free</span>
                <span class="sl-deck-tag">prize</span>
                <span class="sl-deck-tag">free prize</span>
            </div>

            <div class="sl-deck-arrow">↓</div>

            <div class="sl-deck-node">
                <strong>TF × IDF</strong>
                Weighted numerical vector
            </div>

        </div>

        <div class="sl-deck-metrics"
            style="margin-top:15px">

            {deck_metric("1–2", "N-gram range")}
            {deck_metric("10,000", "Maximum features")}
            {deck_metric("L2", "Normalization")}
            {deck_metric("CSR", "Sparse matrix")}

        </div>
        '''

        deck_slide(
            3,
            "TF-IDF Feature Extraction",
            "Transforming unstructured text into numerical vectors.",
            [
                "Used TF-IDF to represent informative terms.",
                "Included individual words and two-word phrases.",
                "Generated a sparse feature matrix for each representation."
            ],
            "Machine learning algorithms require numerical input. "
            "TF-IDF gives greater importance to informative terms "
            "and reduces the influence of common words.",
            visual,
            "10,000",
            f"Features per exploratory representation, "
            f"forming a {total:,} × 10,000 matrix.",
            "Classification uses separate vectorizers fitted "
            "only on training data."
        )

    # ==========================================
    # 04 - COSINE SIMILARITY
    # ==========================================

    elif current == 3:

        sim = read_csv(
            "similarity_representation_comparison.csv"
        )

        row = sim.loc[
            sim["representation"] == "stemmed"
        ].iloc[0]

        visual = f'''
        <div class="sl-deck-visual-label">
            COSINE SIMILARITY
        </div>

        <svg viewBox="0 0 320 145"
            style="width:100%;max-height:175px">

            <line x1="35" y1="120"
                x2="285" y2="120"
                stroke="#334155"
                stroke-width="1.5"/>

            <line x1="35" y1="120"
                x2="35" y2="12"
                stroke="#334155"
                stroke-width="1.5"/>

            <line x1="35" y1="120"
                x2="265" y2="55"
                stroke="#60A5FA"
                stroke-width="3.5"/>

            <line x1="35" y1="120"
                x2="235" y2="18"
                stroke="#2DD4BF"
                stroke-width="3.5"/>

            <circle cx="265" cy="55" r="5"
                fill="#60A5FA"/>

            <circle cx="235" cy="18" r="5"
                fill="#2DD4BF"/>

            <path d="M91 104 A58 58 0 0 0 86 94"
                fill="none"
                stroke="#CBD5E1"
                stroke-width="1.5"/>

            <text x="102" y="98"
                fill="#CBD5E1"
                font-size="14">θ</text>

            <text x="275" y="52"
                fill="#60A5FA"
                font-size="12">A</text>

            <text x="244" y="16"
                fill="#2DD4BF"
                font-size="12">B</text>

        </svg>

        <div class="sl-deck-note">
            Smaller angle → higher cosine similarity
        </div>

        <div class="sl-deck-visual-label"
            style="margin-top:20px">
            RECORDED MEAN SIMILARITY · STEMMED
        </div>

        <div class="sl-deck-metrics">

            {deck_metric(
                f'{row["spam-spam mean"]:.4f}',
                "Spam – Spam"
            )}

            {deck_metric(
                f'{row["ham-ham mean"]:.4f}',
                "Ham – Ham"
            )}

            {deck_metric(
                f'{row["spam-ham mean"]:.4f}',
                "Spam – Ham"
            )}

            {deck_metric("4,000", "Sampled emails")}

        </div>
        '''

        deck_slide(
            4,
            "Cosine Similarity Analysis",
            "Measuring similarity between email content.",
            [
                "Compared TF-IDF vectors using cosine similarity.",
                "Sampled 2,000 spam and 2,000 ham emails.",
                "Compared within-class and cross-class similarity."
            ],
            "Cosine similarity compares vector direction "
            "rather than magnitude, making it useful "
            "for emails of different lengths.",
            visual,
            "4,000",
            "Sampled emails showed higher average within-class "
            "similarity than cross-class similarity across "
            "all three representations.",
            "Absolute similarity values remain low because "
            "email content is highly diverse."
        )

    # ==========================================
    # 05 - CLUSTERING
    # ==========================================

    elif current == 4:

        lemma_sil = float(
            ev.loc[
                ev.representation == "lemmatized",
                "silhouette"
            ].iloc[0]
        )

        visual = f'''
        <div class="sl-deck-visual-label">
            UNSUPERVISED PATTERN DISCOVERY
        </div>

        <svg viewBox="0 0 320 180"
            style="width:100%;max-height:200px">

            <circle cx="75" cy="60" r="39"
                fill="#60A5FA" fill-opacity=".06"
                stroke="#60A5FA" stroke-dasharray="4 4"/>

            <circle cx="235" cy="55" r="38"
                fill="#2DD4BF" fill-opacity=".06"
                stroke="#2DD4BF" stroke-dasharray="4 4"/>

            <circle cx="155" cy="133" r="37"
                fill="#A78BFA" fill-opacity=".06"
                stroke="#A78BFA" stroke-dasharray="4 4"/>

            {
                "".join(
                    f'<circle cx="{x}" cy="{y}" r="4" fill="{c}"/>'
                    for x, y, c in [
                        (55,45,"#60A5FA"),
                        (80,40,"#60A5FA"),
                        (92,68,"#60A5FA"),
                        (60,78,"#60A5FA"),
                        (210,42,"#2DD4BF"),
                        (245,32,"#2DD4BF"),
                        (250,72,"#2DD4BF"),
                        (218,70,"#2DD4BF"),
                        (135,115,"#A78BFA"),
                        (175,112,"#A78BFA"),
                        (165,150,"#A78BFA"),
                        (132,148,"#A78BFA")
                    ]
                )
            }

            <circle cx="75" cy="60" r="7" fill="#60A5FA"/>
            <circle cx="235" cy="55" r="7" fill="#2DD4BF"/>
            <circle cx="155" cy="133" r="7" fill="#A78BFA"/>

        </svg>

        <div class="sl-deck-visual-label">
            EXAMPLES OF DISCOVERED THEMES
        </div>

        <div class="sl-deck-tags">
            <span class="sl-deck-tag">Banking phishing</span>
            <span class="sl-deck-tag">Lottery & prizes</span>
            <span class="sl-deck-tag">Investment offers</span>
            <span class="sl-deck-tag">Software promotions</span>
        </div>

        <div class="sl-deck-metrics">

            {deck_metric(f"{spam:,}", "Spam emails")}
            {deck_metric(str(cluster_k), "Selected clusters")}
            {deck_metric(f"{lemma_sil:.4f}", "Lemma silhouette")}
            {deck_metric("K-Means", "Algorithm")}

        </div>
        '''

        deck_slide(
            5,
            "Spam Pattern Discovery",
            "Discovering recurring spam themes without subtype labels.",
            [
                "Applied K-Means to known spam emails only.",
                "Selected K using silhouette-based comparison.",
                "Interpreted clusters using top terms and sampled emails."
            ],
            "Spam detection tells us whether an email is spam. "
            "Clustering helps us understand recurring themes "
            "within the spam category.",
            visual,
            f"{cluster_k} clusters",
            "Recurring themes were identified, including "
            "phishing, lottery messages and promotional campaigns.",
            "Illustrative cluster diagram. Actual silhouette scores "
            "are low, and some clusters contain mixed themes."
        )

    # ==========================================
    # 06 - CLASSIFICATION & EVALUATION
    # ==========================================

    elif current == 5:

        visual = f'''
        <div class="sl-deck-visual-label">
            SUPERVISED SPAM CLASSIFICATION
        </div>

        <div class="sl-deck-flow">

            <div class="sl-deck-node">
                New email
            </div>

            <div class="sl-deck-arrow">↓</div>

            <div class="sl-deck-node">
                Preprocessing + TF-IDF
            </div>

            <div class="sl-deck-arrow">↓</div>

            <div class="sl-deck-node">
                <strong>KNN · K = {knn_k}</strong>
                Cosine distance + majority voting
            </div>

        </div>

        <div class="sl-deck-metrics"
            style="margin-top:15px">

            {deck_metric(
                f"{best.knn_accuracy:.2%}",
                "Best test accuracy"
            )}

            {deck_metric(
                f"{best.knn_f1:.2%}",
                "Best model F1-score"
            )}

            {deck_metric(
                f'{m["test"]:,}',
                "Test emails"
            )}

            {deck_metric(
                rep_names[best_rep],
                "Best representation"
            )}

        </div>

        <div class="sl-deck-visual-label"
            style="margin-top:20px">
            DATA SPLIT DURING MODEL SELECTION
        </div>

        <div class="sl-deck-split">

            <span style="width:64%;background:#2563EB">
                64%
            </span>

            <span style="width:16%;background:#7C3AED">
                16%
            </span>

            <span style="width:20%;background:#0D9488">
                20%
            </span>

        </div>

        <div class="sl-deck-note">
            Training · Validation · Testing
        </div>
        '''

        deck_slide(
            6,
            "Spam Classification & Evaluation",
            "Predicting spam or ham using similarity-based learning.",
            [
                "Trained KNN using cosine distance.",
                "Selected five neighbors using validation F1-score.",
                "Evaluated accuracy, precision, recall and F1-score "
                "on held-out test data."
            ],
            "Similar emails often share the same class. "
            "KNN uses nearby labeled examples to make "
            "interpretable predictions.",
            visual,
            f"{best.knn_accuracy:.2%}",
            f"{rep_names[best_rep]} achieved the strongest "
            f"observed test accuracy, with {correct:,} "
            f"correct predictions.",
            "KNN and K-Means are separate models. "
            "Test accuracy is not a guarantee of real-world "
            "performance; duplicate-text overlap remains a limitation."
        )


    # ==========================================
    # PRESENTATION RESEARCH RESULTS
    # ==========================================

    REP_COLORS = {
        "Clean": "#60A5FA",
        "Stemmed": "#2DD4BF",
        "Lemmatized": "#A78BFA"
    }

    REP_ORDER = [
        "Clean",
        "Stemmed",
        "Lemmatized"
    ]

    def research_chart(fig, key, height=320):

        fig.update_layout(
            template="plotly_dark",
            height=height,
            paper_bgcolor="#0D192C",
            plot_bgcolor="#0D192C",
            font=dict(
                family="Arial",
                color="#D5DFED",
                size=12
            ),
            margin=dict(
                l=45,
                r=25,
                t=65,
                b=55
            ),
            title=dict(
                font=dict(
                    size=16,
                    color="#F1F5F9"
                ),
                x=0.04
            ),
            legend=dict(
                orientation="h",
                y=-0.20,
                x=0
            ),
            legend_title_text="",
            hoverlabel=dict(
                bgcolor="#14243D",
                font_color="#FFFFFF"
            )
        )

        fig.update_xaxes(
            gridcolor="#223550",
            linecolor="#314965",
            zeroline=False
        )

        fig.update_yaxes(
            gridcolor="#223550",
            linecolor="#314965",
            zeroline=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            theme=None,
            key=f"sl_research_{key}",
            config={
                "displaylogo": False,
                "displayModeBar": False,
                "responsive": True
            }
        )

    def research_heading(title, description):

        html(f"""
        <div style="
            margin-top:22px;
            margin-bottom:15px;
        ">
            <div style="
                color:#64748B;
                font-size:10px;
                font-weight:700;
                letter-spacing:2px;
            ">
                RESEARCH EVIDENCE
            </div>

            <div style="
                font-size:24px;
                font-weight:750;
                margin:6px 0;
            ">
                {title}
            </div>

            <div style="
                color:#64748B;
                font-size:13px;
            ">
                {description}
            </div>
        </div>
        """)

    def research_insight(text):

        html(f"""
        <div style="
            background:#14243D;
            border-left:3px solid #2DD4BF;
            border-radius:8px;
            padding:15px 18px;
            margin:8px 0 18px;
        ">
            <div style="
                color:#5EEAD4;
                font-size:10px;
                font-weight:700;
                letter-spacing:1.5px;
                margin-bottom:6px;
            ">
                KEY FINDING
            </div>

            <div style="
                color:#E2E8F0;
                font-size:14px;
                line-height:1.6;
            ">
                {text}
            </div>
        </div>
        """)

    def research_metrics(items):

        cols = st.columns(len(items))

        for col, (label, value) in zip(cols, items):

            with col:

                html(f"""
                <div class="sl-deck-metric">
                    <div class="sl-deck-metric-value">
                        {value}
                    </div>

                    <div class="sl-deck-metric-label">
                        {label}
                    </div>
                </div>
                """)

    def representation_bar(
        data,
        metric,
        title,
        ylabel,
        decimals=2,
        suffix=""
    ):

        data = data.copy()

        data["Representation"] = (
            data["representation"].map(rep_names)
        )

        data["Display"] = data[metric].map(
            lambda x: f"{x:,.{decimals}f}{suffix}"
        )

        fig = px.bar(
            data,
            x="Representation",
            y=metric,
            color="Representation",
            text="Display",
            color_discrete_map=REP_COLORS,
            category_orders={
                "Representation": REP_ORDER
            },
            title=title,
            labels={metric: ylabel}
        )

        fig.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        fig.update_layout(
            showlegend=False
        )

        fig.update_yaxes(
            rangemode="tozero"
        )

        return fig

    # ==========================================
    # STAGE 01 — DATA PREPARATION RESULTS
    # ==========================================

    if current == 0:

        research_heading(
            "Dataset Analysis",
            "Class balance, email lengths and data quality."
        )

        a, b = st.columns([1, 1.5])

        with a:

            fig = go.Figure(
                go.Pie(
                    labels=["Spam", "Ham"],
                    values=[spam, ham],
                    hole=0.70,
                    marker=dict(
                        colors=[
                            "#60A5FA",
                            "#2DD4BF"
                        ]
                    ),
                    textinfo="percent",
                    sort=False
                )
            )

            fig.add_annotation(
                text=f"<b>{total:,}</b><br>Emails",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=20)
            )

            fig.update_layout(
                title="Class Distribution"
            )

            research_chart(
                fig,
                "data_distribution",
                340
            )

        with b:

            hist = read_csv(
                "word_histogram.csv"
            ).copy()

            hist["Class"] = (
                hist["Class"].str.capitalize()
            )

            fig = px.bar(
                hist,
                x="Words",
                y="Count",
                color="Class",
                barmode="overlay",
                opacity=0.65,
                color_discrete_map={
                    "Spam": "#60A5FA",
                    "Ham": "#2DD4BF"
                },
                title="Email Length Distribution",
                labels={
                    "Words": "Words per email (bin midpoint)",
                    "Count": "Email count"
                }
            )

            research_chart(
                fig,
                "data_lengths",
                340
            )

        research_insight(
            "Spam and ham are approximately balanced. "
            "Email lengths overlap substantially, "
            "so length alone cannot reliably distinguish "
            "spam from legitimate emails."
        )

        with st.expander(
            "Data quality & cleaning results"
        ):

            research_metrics([
                ("Original emails", f'{m["original"]:,}'),
                ("Prepared emails", f"{total:,}"),
                ("Removed records", f'{m["original"]-total:,}'),
                (
                    "Exact duplicate raw rows",
                    m["raw_exact_duplicate_rows"]
                )
            ])

            missing = pd.DataFrame({
                "Field": list(m["raw_missing"].keys()),
                "Missing values": list(
                    m["raw_missing"].values()
                )
            })

            fig = px.bar(
                missing,
                x="Field",
                y="Missing values",
                text_auto=True,
                title="Missing Values Before Cleaning",
                color_discrete_sequence=["#60A5FA"]
            )

            research_chart(
                fig,
                "data_missing"
            )

            st.dataframe(
                read_csv("length_summary.csv"),
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Exact duplicate rows are different "
                "from duplicate email text."
            )

    # ==========================================
    # STAGE 02 — PREPROCESSING RESULTS
    # ==========================================

    elif current == 1:

        research_heading(
            "Preprocessing Comparison",
            "How normalization affects vocabulary size."
        )

        v = ev[
            [
                "representation",
                "vocab_size_before_tfidf"
            ]
        ].copy()

        baseline = float(
            v.loc[
                v.representation == "clean",
                "vocab_size_before_tfidf"
            ].iloc[0]
        )

        v["Reduction (%)"] = (
            100 * (
                1 - v.vocab_size_before_tfidf / baseline
            )
        )

        a, b = st.columns(2)

        with a:

            fig = representation_bar(
                v,
                "vocab_size_before_tfidf",
                "Vocabulary Size",
                "Unique terms",
                decimals=0
            )

            research_chart(
                fig,
                "pre_vocab"
            )

        with b:

            fig = representation_bar(
                v,
                "Reduction (%)",
                "Vocabulary Reduction",
                "Reduction (%)",
                decimals=2,
                suffix="%"
            )

            research_chart(
                fig,
                "pre_reduction"
            )

        research_insight(
            "Stemming produces the largest vocabulary "
            "reduction because it aggressively merges "
            "different word forms. Lemmatization preserves "
            "more linguistically meaningful words."
        )

        st.markdown("#### Preprocessing Example")

        example = (
            "Customers are receiving discounted offers!"
        )

        trace = preprocess("", example)

        st.caption(f"Original text: {example}")

        cols = st.columns(3)

        for col, rep in zip(
            cols,
            ["clean", "stemmed", "lemmatized"]
        ):

            with col:

                st.markdown(
                    f"**{rep_names[rep]}**"
                )

                st.code(
                    trace[rep] or "(empty)",
                    language=None
                )

        st.caption(
            "Stemming and lemmatization are "
            "independent alternatives."
        )

    # ==========================================
    # STAGE 03 — TF-IDF RESULTS
    # ==========================================

    elif current == 2:

        research_heading(
            "Feature Matrix Analysis",
            "Comparing the numerical representations."
        )

        sparsity = pd.DataFrame([
            {
                "representation": r,
                "Sparsity (%)":
                    m["representations"][r]["sparsity"]
            }
            for r in [
                "clean",
                "stemmed",
                "lemmatized"
            ]
        ])

        sparsity["Nonzero (%)"] = (
            100 - sparsity["Sparsity (%)"]
        )

        a, b = st.columns(2)

        with a:

            fig = representation_bar(
                sparsity,
                "Sparsity (%)",
                "Matrix Sparsity",
                "Zero entries (%)",
                decimals=2,
                suffix="%"
            )

            fig.update_yaxes(
                range=[0, 110]
            )

            research_chart(
                fig,
                "tfidf_sparsity"
            )

        with b:

            fig = representation_bar(
                sparsity,
                "Nonzero (%)",
                "Nonzero Features",
                "Nonzero entries (%)",
                decimals=2,
                suffix="%"
            )

            research_chart(
                fig,
                "tfidf_density"
            )

        research_insight(
            "Approximately 99% of the matrix entries "
            "are zero. Sparse CSR storage avoids storing "
            "every zero explicitly and reduces memory usage."
        )

        with st.expander(
            "TF-IDF configuration & matrix statistics"
        ):

            parameters = pd.DataFrame([
                ["Maximum features", "10,000"],
                ["N-gram range", "1–2"],
                ["Minimum document frequency", "2"],
                ["Maximum document frequency", "95%"],
                ["Sublinear TF", "Enabled"],
                ["Normalization", "L2"],
                ["Storage format", "CSR sparse matrix"]
            ], columns=["Parameter", "Value"])

            st.dataframe(
                parameters,
                hide_index=True,
                use_container_width=True
            )

            stats = pd.DataFrame(
                m["representations"]
            ).T.drop(
                columns=["svd_variance"],
                errors="ignore"
            )

            st.dataframe(
                stats,
                use_container_width=True
            )

            st.latex(
                r"TF=1+\ln(c),\quad "
                r"IDF=1+\ln\frac{1+N}{1+DF}"
            )

            st.latex(
                r"w=TF\times IDF"
            )

            st.caption(
                "The final feature vectors are L2-normalized. "
                "Classification uses a separate train-fitted "
                "TF-IDF vectorizer."
            )

    # ==========================================
    # STAGE 04 — SIMILARITY RESULTS
    # ==========================================

    elif current == 3:

        research_heading(
            "Email Similarity Analysis",
            "Comparing similarity within and between classes."
        )

        sim = read_csv(
            "similarity_representation_comparison.csv"
        ).copy()

        sim["Representation"] = (
            sim.representation.map(rep_names)
        )

        long = sim.melt(
            id_vars="Representation",
            value_vars=[
                "spam-spam mean",
                "ham-ham mean",
                "spam-ham mean"
            ],
            var_name="Pair",
            value_name="Mean similarity"
        )

        long["Pair"] = long["Pair"].map({
            "spam-spam mean": "Spam – Spam",
            "ham-ham mean": "Ham – Ham",
            "spam-ham mean": "Spam – Ham"
        })

        fig = px.bar(
            long,
            x="Representation",
            y="Mean similarity",
            color="Pair",
            barmode="group",
            text_auto=".4f",
            title="Mean Cosine Similarity",
            color_discrete_map={
                "Spam – Spam": "#60A5FA",
                "Ham – Ham": "#2DD4BF",
                "Spam – Ham": "#A78BFA"
            },
            category_orders={
                "Representation": REP_ORDER
            }
        )

        research_chart(
            fig,
            "sim_pair_comparison",
            370
        )

        n = read_csv(
            "similarity_nearest_neighbour.csv"
        ).copy()

        n["Representation"] = (
            n.representation.map(rep_names)
        )

        n["Class"] = (
            n["class"].astype(str).str.capitalize()
        )

        fig = px.bar(
            n,
            x="Representation",
            y="mean_nearest_neighbour_sim",
            color="Class",
            barmode="group",
            text_auto=".3f",
            title="Mean Nearest-Neighbor Similarity",
            labels={
                "mean_nearest_neighbour_sim":
                    "Mean nearest-neighbor similarity"
            },
            color_discrete_map={
                "Spam": "#60A5FA",
                "Ham": "#2DD4BF"
            },
            category_orders={
                "Representation": REP_ORDER
            }
        )

        research_chart(
            fig,
            "sim_neighbors",
            350
        )

        research_insight(
            "Within-class mean similarity is higher "
            "than cross-class mean similarity. "
            "Nearest-neighbor analysis also helps reveal "
            "repeated email templates and campaigns."
        )

        with st.expander(
            "Similarity heatmap & detailed statistics"
        ):

            figure_file(
                "similarity_heatmap.png",
                "Original notebook similarity heatmap"
            )

            st.dataframe(
                read_csv("similarity_statistics.csv"),
                hide_index=True,
                use_container_width=True
            )

            st.latex(
                r"\cos(A,B)=\frac{A\cdot B}"
                r"{\|A\|\|B\|}"
            )

    # ==========================================
    # STAGE 05 — CLUSTERING RESULTS
    # ==========================================

    elif current == 4:

        research_heading(
            "Clustering & Pattern Evaluation",
            "Cluster selection, discovered themes and quality."
        )

        k = k_results.copy()

        k["Representation"] = (
            k.representation.map(rep_names)
        )

        a, b = st.columns(2)

        with a:

            fig = px.line(
                k,
                x="k",
                y="silhouette",
                color="Representation",
                markers=True,
                title="Silhouette Analysis",
                color_discrete_map=REP_COLORS,
                labels={
                    "k": "Number of clusters",
                    "silhouette": "Silhouette score"
                }
            )

            fig.add_vline(
                x=cluster_k,
                line_dash="dash",
                line_color="#CBD5E1",
                annotation_text=f"K = {cluster_k}"
            )

            research_chart(
                fig,
                "cluster_k_selection",
                350
            )

        with b:

            fig = px.line(
                k,
                x="k",
                y="inertia",
                color="Representation",
                markers=True,
                title="Elbow Curve",
                color_discrete_map=REP_COLORS,
                labels={
                    "k": "Number of clusters",
                    "inertia": "Within-cluster SSE"
                }
            )

            fig.add_vline(
                x=cluster_k,
                line_dash="dash",
                line_color="#CBD5E1"
            )

            research_chart(
                fig,
                "cluster_elbow",
                350
            )

        research_insight(
            f"K = {cluster_k} achieved the highest mean "
            "silhouette among eligible tested values. "
            "It is the selected configuration, not proof "
            "of a globally optimal number of clusters."
        )

        d = read_csv(
            "cluster_details.csv"
        )

        d = d[
            d.representation == "lemmatized"
        ].copy()

        d["Pattern"] = [
            cluster_name(c, "lemmatized")
            for c in d.cluster
        ]

        d["Cluster"] = (
            d.cluster.astype(str)
        )

        d = d.sort_values(
            "size",
            ascending=False
        )

        fig = px.bar(
            d,
            x="Cluster",
            y="size",
            hover_data=[
                "Pattern",
                "cohesion",
                "coverage"
            ],
            title="Discovered Cluster Distribution",
            labels={"size": "Number of spam emails"},
            color_discrete_sequence=["#60A5FA"]
        )

        fig.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=d.Cluster.tolist()
        )

        research_chart(
            fig,
            "cluster_distribution",
            370
        )

        st.markdown("#### Pattern Evaluation")

        sc = scores()

        sample = (
            sc.correct.sum() / sc.checked.sum()
        )

        weighted = np.average(
            sc.correct / sc.checked,
            weights=sc.cluster_size
        )

        research_metrics([
            (
                "Reviewed emails",
                f"{int(sc.checked.sum()):,}"
            ),
            (
                "Matching themes",
                f"{int(sc.correct.sum()):,}"
            ),
            (
                "Sample agreement",
                f"{sample:.2%}"
            ),
            (
                "Size-weighted agreement",
                f"{weighted:.2%}"
            )
        ])



        with st.expander(
            "Cluster visualization & quality metrics"
        ):

            points = read_csv(
                "cluster_map.csv"
            )

            points = points[
                points.representation == "lemmatized"
            ].copy()

            points["Cluster"] = (
                points.cluster.astype(str)
            )

            fig = px.scatter(
                points,
                x="SVD 1",
                y="SVD 2",
                color="Cluster",
                opacity=0.65,
                render_mode="webgl",
                title="Actual Cluster Projection",
                color_discrete_sequence=(
                    px.colors.qualitative.Alphabet
                )
            )

            fig.update_traces(
                marker=dict(size=5)
            )

            fig.update_layout(
                showlegend=False
            )

            research_chart(
                fig,
                "cluster_projection",
                450
            )

            variance = sum(
                m["representations"][
                    "lemmatized"
                ]["svd_variance"]
            )

            st.caption(
                f"2D Truncated SVD projection: "
                f"{variance:.2%} explained variance. "
                "This is only a projection of the "
                "high-dimensional clusters."
            )

            quality = [
                (
                    "silhouette",
                    "Silhouette Score",
                    "Higher is better"
                ),
                (
                    "davies_bouldin",
                    "Davies-Bouldin Index",
                    "Lower is better"
                ),
                (
                    "calinski_harabasz",
                    "Calinski-Harabasz Index",
                    "Higher is better"
                ),
                (
                    "balance",
                    "Cluster Balance",
                    "Normalized entropy"
                ),
                (
                    "ratio (cohesion / separation)",
                    "Cohesion Ratio",
                    "Higher is better"
                ),
                (
                    "size-weighted precision %",
                    "Top-word Coverage",
                    "Coverage (%)"
                )
            ]

            for i in range(0, len(quality), 2):

                cols = st.columns(2)

                for col, item in zip(
                    cols,
                    quality[i:i+2]
                ):

                    metric, title, ylabel = item

                    with col:

                        fig = representation_bar(
                            ev,
                            metric,
                            title,
                            ylabel,
                            decimals=4 if metric ==
                                "silhouette" else 2
                        )

                        research_chart(
                            fig,
                            f"cluster_metric_{i}_{metric}"
                        )

            st.caption(
                "Low silhouette indicates weak separation. "
                "Top-word coverage is not classification "
                "precision."
            )

            st.markdown(
                "#### Cross-representation Agreement"
            )

            st.dataframe(
                read_csv("cluster_agreement.csv"),
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "ARI and NMI measure agreement between "
                "cluster assignments, not subtype accuracy."
            )

        with st.expander(
            "Discovered patterns & thematic review"
        ):

            st.caption(
                "AI-assisted thematic evaluation, "
                "not independent human-validated accuracy."
            )


            st.dataframe(
                d[
                    [
                        "cluster",
                        "Pattern",
                        "size",
                        "cohesion",
                        "coverage",
                        "top_terms"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

            theme = sc.copy()

            theme["Cluster"] = (
                theme.cluster.astype(str)
            )

            fig = px.bar(
                theme,
                x="Cluster",
                y="agreement_%",
                color="cluster_size",
                color_continuous_scale="Blues",
                hover_data=["cluster_name"],
                title="Theme Agreement by Cluster",
                labels={
                    "agreement_%": "Agreement (%)"
                }
            )

            fig.update_yaxes(
                range=[0, 100]
            )

            research_chart(
                fig,
                "cluster_theme_review",
                370
            )

            st.caption(
                "The heterogeneous residual cluster "
                "reduces the size-weighted agreement."
            )

    # ==========================================
    # STAGE 06 — CLASSIFICATION RESULTS
    # ==========================================

    elif current == 5:

        research_heading(
            "Classification Performance",
            "Held-out test results and model selection."
        )

        classification_cards = "".join(
            f'''
            <div style="
                background:#14243D;
                border:1px solid #293F5C;
                border-radius:16px;
                padding:28px;
                min-height:145px;
                display:flex;
                flex-direction:column;
                justify-content:center;
            ">
                <div style="
                    font-size:38px;
                    font-weight:750;
                    color:#F1F5F9;
                    letter-spacing:-1px;
                    margin-bottom:12px;
                ">
                    {value}
                </div>

                <div style="
                    color:#A3B6D0;
                    font-size:15px;
                ">
                    {label}
                </div>
            </div>
            '''
            for label, value in [
                ("Accuracy", f"{best.knn_accuracy:.2%}"),
                ("Precision", f"{best.knn_precision:.2%}"),
                ("Recall", f"{best.knn_recall:.2%}"),
                ("F1-score", f"{best.knn_f1:.2%}")
            ]
        )

        html(f'''
        <div style="
            display:grid;
            grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
            gap:24px;
            margin-top:12px;
            padding-bottom:32px;
        ">
            {classification_cards}
        </div>
        ''')


        p = ev.melt(
            id_vars="representation",
            value_vars=[
                "knn_accuracy",
                "knn_precision",
                "knn_recall",
                "knn_f1"
            ],
            var_name="Metric",
            value_name="Score"
        )

        p["Score"] *= 100

        p["Representation"] = (
            p.representation.map(rep_names)
        )

        p["Metric"] = p.Metric.map({
            "knn_accuracy": "Accuracy",
            "knn_precision": "Precision",
            "knn_recall": "Recall",
            "knn_f1": "F1-score"
        })

        fig = px.bar(
            p,
            x="Metric",
            y="Score",
            color="Representation",
            barmode="group",
            text_auto=".2f",
            title="Classification Results by Representation",
            color_discrete_map=REP_COLORS
        )

        fig.update_yaxes(
            range=[0, 108],
            ticksuffix="%"
        )

        research_chart(
            fig,
            "clf_comparison",
            380
        )

        st.markdown(
            "#### Confusion Matrix — Best Model"
        )

        cm = np.asarray(
            m["confusion_matrices"][best_rep]
        )

        tn, fp, fn, tp = cm.ravel()

        a, b = st.columns([1.2, 1])

        with a:

            fig = px.imshow(
                cm,
                x=["Ham", "Spam"],
                y=["Ham", "Spam"],
                text_auto=True,
                color_continuous_scale=[
                    "#14243D",
                    "#2563EB",
                    "#60A5FA"
                ],
                labels={
                    "x": "Predicted class",
                    "y": "Actual class",
                    "color": "Emails"
                },
                title=(
                    f"{rep_names[best_rep]} "
                    "Confusion Matrix"
                ),
                aspect="auto"
            )

            research_chart(
                fig,
                "clf_confusion",
                350
            )

        with b:

            research_metrics([
                ("True negatives", f"{tn:,}"),
                ("True positives", f"{tp:,}")
            ])

            st.write("")

            research_metrics([
                ("False positives", f"{fp:,}"),
                ("False negatives", f"{fn:,}")
            ])

            st.write("")

            research_metrics([
                (
                    "Correct predictions",
                    f"{tn+tp:,}"
                ),
                (
                    "Wrong predictions",
                    f"{fp+fn:,}"
                )
            ])

        research_insight(
            f"{rep_names[best_rep]} achieved "
            f"{best.knn_accuracy:.2%} test accuracy "
            f"with {fp+fn:,} incorrect predictions. "
            "The differences between representations "
            "are small."
        )

        with st.expander(
            "KNN hyperparameter tuning & data split"
        ):

            tune = tuning.melt(
                id_vars="k",
                value_vars=["accuracy", "f1"],
                var_name="Metric",
                value_name="Score"
            )

            tune["Score"] *= 100

            tune["Metric"] = tune.Metric.map({
                "accuracy": "Validation accuracy",
                "f1": "Validation F1"
            })

            fig = px.line(
                tune,
                x="k",
                y="Score",
                color="Metric",
                markers=True,
                title="KNN Hyperparameter Selection",
                color_discrete_sequence=[
                    "#60A5FA",
                    "#2DD4BF"
                ],
                labels={
                    "k": "Number of neighbors",
                    "Score": "Validation score (%)"
                }
            )

            fig.add_vline(
                x=knn_k,
                line_dash="dash",
                line_color="#CBD5E1",
                annotation_text=f"K = {knn_k}"
            )

            research_chart(
                fig,
                "clf_tuning",
                350
            )

            st.caption(
                "K was selected using lemmatized "
                "validation F1, then reused across "
                "the three representations."
            )

            st.dataframe(
                tuning,
                hide_index=True,
                use_container_width=True
            )

            split = pd.DataFrame({
                "Split": [
                    "Training",
                    "Validation",
                    "Testing"
                ],
                "Emails": [
                    21545,
                    5387,
                    6733
                ]
            })

            fig = px.bar(
                split,
                x="Split",
                y="Emails",
                color="Split",
                text_auto=True,
                title="Data Split During Model Selection",
                color_discrete_sequence=[
                    "#60A5FA",
                    "#A78BFA",
                    "#2DD4BF"
                ]
            )

            fig.update_layout(
                showlegend=False
            )

            research_chart(
                fig,
                "clf_split"
            )

            st.caption(
                f"After tuning, the final models were "
                f"refitted on {m['train']:,} development "
                f"emails and evaluated on {m['test']:,} "
                "held-out emails."
            )

        with st.expander(
            "All classification results"
        ):

            results = ev[
                [
                    "representation",
                    "knn_accuracy",
                    "knn_precision",
                    "knn_recall",
                    "knn_f1"
                ]
            ].copy()

            results.columns = [
                "Representation",
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score"
            ]

            results["Representation"] = (
                results.Representation.map(rep_names)
            )

            for c in results.columns[1:]:

                results[c] = results[c].map(
                    lambda x: f"{x:.2%}"
                )

            st.dataframe(
                results,
                hide_index=True,
                use_container_width=True
            )

            cols = st.columns(3)

            for col, rep in zip(
                cols,
                ["clean", "stemmed", "lemmatized"]
            ):

                with col:

                    matrix = np.asarray(
                        m["confusion_matrices"][rep]
                    )

                    fig = px.imshow(
                        matrix,
                        x=["Ham", "Spam"],
                        y=["Ham", "Spam"],
                        text_auto=True,
                        color_continuous_scale="Blues",
                        title=rep_names[rep],
                        aspect="auto"
                    )

                    fig.update_layout(
                        coloraxis_showscale=False
                    )

                    research_chart(
                        fig,
                        f"clf_cm_{rep}",
                        260
                    )

        with st.expander(
            "Scientific limitations & future work"
        ):

            st.markdown(
                "- Identical email text may occur in "
                "both training and test partitions.\n"
                "- Historical email data may differ "
                "from modern spam campaigns.\n"
                "- TF-IDF captures lexical patterns, "
                "not deep semantic meaning.\n"
                "- KNN prediction cost increases "
                "with the training dataset size.\n"
                "- Clustering has weak separation "
                "and no verified subtype ground truth."
            )

            st.markdown("**Future improvements**")

            st.write(
                "Duplicate-aware splitting, newer datasets, "
                "independent human validation, semantic "
                "embeddings and additional classifiers."
            )


    # ==========================================
    # PRESENTATION NAVIGATION
    # ==========================================

    prev, mid, nxt = st.columns([1, 1, 1])

    prev.button(
        "← Previous",
        key="sl_deck_previous",
        disabled=current == 0,
        on_click=select_deck_stage,
        args=(max(0, current-1),),
        use_container_width=True
    )

    mid.markdown(
        f'<div style="text-align:center;'
        f'padding:9px;color:#94A3B8;'
        f'font-size:13px">'
        f'{current+1} / 6</div>',
        unsafe_allow_html=True
    )

    nxt.button(
        "Next →",
        key="sl_deck_next",
        disabled=current == 5,
        on_click=select_deck_stage,
        args=(min(5, current+1),),
        use_container_width=True
    )


def detection():
    import base64
    from html import escape

    # ==========================================
    # UI HELPERS
    # ==========================================

    def html(markup):
        st.markdown(
            ''.join(line.strip() for line in markup.splitlines()),
            unsafe_allow_html=True
        )

    def text_panel(label, value):
        value = escape(str(value or "(empty)"))
        value = value.replace(chr(10), "&#10;").replace(chr(13), "")

        html(f'''
        <div class="sd-text">
            <small>{escape(label)}</small>
            <div>{value}</div>
        </div>
        ''')

    def stat(label, value, note=''):
        html(f'''
        <div class="sd-stat">
            <small>{escape(label)}</small>
            <b>{escape(str(value))}</b>
            <em>{escape(note)}</em>
        </div>
        ''')

    def bar(label, value, color=BLUE, note=''):
        width = max(0.0, min(1.0, float(value))) * 100

        html(f'''
        <div class="sd-bar">

            <div class="sd-line">
                <b>{escape(str(label))}</b>
                <strong>{value:.4f}</strong>
            </div>

            <div class="sd-track">
                <div style="
                    width:{width:.2f}%;
                    background:{color}">
                </div>
            </div>

            <small>{escape(note)}</small>

        </div>
        ''')

    def chart(fig, key, height):
        fig.update_layout(
            template='plotly_white',
            height=height,
            font=dict(
                family='Arial',
                color=NAVY,
                size=12
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='white',
            margin=dict(l=10,r=25,t=12,b=12),
            legend_title_text=''
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key=key,
            config={
                'displayModeBar':False,
                'displaylogo':False,
                'responsive':True
            }
        )

    with st.container(key='sl_detection'):

        # ==========================================
        # PAGE STYLING
        # ==========================================

        html('''<style>

        .sd-hero {
            background: radial-gradient(
                ellipse at 90% 15%,
                #193663 0%,
                #0d192e 42%,
                #080f20 80%
            );
            border-radius: 22px;
            padding: 30px 34px;
            color: white;
            margin-bottom: 8px;
            overflow: hidden;
        }

        .sd-top {
            display: flex;
            align-items: center;
            gap: 24px;
        }

        .sd-copy {
            flex: 1;
            min-width: 0;
        }

        .sd-eyebrow {
            font-size: 11px;
            letter-spacing: 2px;
            color: #93c5fd;
            font-weight: 700;
        }

        .sd-hero h1 {
            color: #ffffff;
            font-size: clamp(28px,3.4vw,48px);
            letter-spacing: -1.5px;
            line-height: 1.1;
            margin: 14px 0;
        }

        .sd-hero h1 span {
            color: #60a5fa;
        }

        .sd-hero p {
            color: #b7c8e2;
            font-size: 15px;
            line-height: 1.6;
            margin: 0 0 14px;
        }

        .sd-art {
            width: 27%;
            max-width: 230px;
            min-width: 120px;
        }

        .sd-tags {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }

        .sd-tags span {
            background: #15243b;
            border: 1px solid #344a69;
            border-radius: 7px;
            padding: 5px 10px;
            color: #c7d9f3;
            font-size: 12px;
        }

        .sd-flow {
            display: grid;
            grid-template-columns: repeat(3,minmax(0,1fr));
            gap: 12px;
            border-top: 1px solid #30415c;
            margin-top: 18px;
            padding-top: 16px;
        }

        .sd-flow b {
            display: block;
            color: #ffffff;
            font-size: 14px;
        }

        .sd-flow small {
            color: #a9bddb;
            font-size: 12px;
        }

        .sd-report {
            display: flex;
            align-items: center;
            gap: 20px;
            background: #0d192e;
            color: #ffffff;
            border-radius: 18px;
            padding: 22px 25px;
            margin: 8px 0 14px;
        }

        .sd-symbol {
            width: 64px;
            height: 64px;
            border-radius: 18px;
            display: grid;
            place-items: center;
            flex-shrink: 0;
        }

        .sd-symbol svg {
            width: 36px;
            height: 36px;
        }

        .sd-report small {
            color: #a9bddb;
            font-size: 11px;
            letter-spacing: 1.3px;
            font-weight: 700;
        }

        .sd-report h2 {
            font-size: clamp(23px,2.8vw,34px);
            margin: 5px 0;
            line-height: 1.15;
        }

        .sd-report p {
            color: #cbd5e1;
            font-size: 14px;
            margin: 0;
        }

        .sd-stat,
        .sd-text,
        .sd-bar,
        .sd-match {
            background: white;
            border: 1px solid #e0e7f1;
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 6px;
            color: #14243d;
        }

        .sd-stat small,
        .sd-text small,
        .sd-bar small,
        .sd-match small {
            display: block;
            color: #64748b;
            font-size: 12px;
        }

        .sd-stat b {
            display: block;
            font-size: clamp(19px,2vw,26px);
            line-height: 1.4;
            letter-spacing: -.6px;
        }

        .sd-stat em {
            display: block;
            color: #64748b;
            font-size: 11px;
            font-style: normal;
        }

        .sd-text div {
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            max-height: 220px;
            overflow: auto;
            line-height: 1.6;
            font-size: 14px;
            margin-top: 7px;
        }

        .sd-line {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            font-size: 14px;
            margin-bottom: 9px;
        }

        .sd-line b {
            overflow-wrap: anywhere;
        }

        .sd-line strong {
            font-variant-numeric: tabular-nums;
            flex-shrink: 0;
        }

        .sd-track {
            height: 9px;
            background: #eaf0f7;
            border-radius: 6px;
            overflow: hidden;
        }

        .sd-track div {
            height: 100%;
            border-radius: 6px;
        }

        .sd-bar small {
            margin-top: 6px;
        }

        .sd-votes {
            display: grid;
            gap: 7px;
            margin: 10px 0;
        }

        .sd-vote {
            text-align: center;
            border-radius: 9px;
            padding: 11px 4px;
            font-weight: 700;
            font-size: 12px;
        }

        .sd-vote small {
            display: block;
            font-size: 10px;
            opacity: .85;
            margin-bottom: 4px;
        }

        .sd-match {
            border-left: 4px solid #2458d3;
            background: #edf3ff;
        }

        .sd-match b {
            display: block;
            font-size: 20px;
            margin-top: 6px;
            overflow-wrap: anywhere;
        }

        .st-key-sl_detection [data-baseweb="tab-list"] {
            gap: 6px;
            background: white;
            border: 1px solid #e0e7f1;
            border-radius: 12px;
            padding: 6px;
            flex-wrap: wrap;
        }

        .st-key-sl_detection [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 9px 13px;
            color: #475569;
            min-height: 42px;
            font-weight: 600;
        }

        .st-key-sl_detection
        [data-baseweb="tab"][aria-selected="true"] {
            background: #14243d;
            color: white;
        }

        .st-key-sl_detection
        [data-baseweb="tab"][aria-selected="true"] p {
            color: white;
        }

        .st-key-sl_detection [data-baseweb="tab-highlight"],
        .st-key-sl_detection [data-baseweb="tab-border"] {
            display: none;
        }

        @media(max-width:700px) {
            .sd-hero {padding:22px}
            .sd-art {width:23%;min-width:90px}
            .sd-flow {gap:6px}
            .sd-report {padding:16px;gap:12px}
        }

        @media(max-width:480px) {
            .sd-art {display:none}
            .sd-flow small {display:none}
            .sd-symbol {width:46px;height:46px}
        }

        </style>''')

        # ==========================================
        # ANIMATED EMAIL SCANNER
        # ==========================================

        svg = '''<svg xmlns="http://www.w3.org/2000/svg"
            viewBox="0 0 220 210">

            <g fill="none"
               stroke="#60a5fa"
               stroke-opacity=".28"
               stroke-dasharray="4 6">

                <circle cx="110" cy="105" r="54"/>
                <circle cx="110" cy="105" r="77"/>
                <circle cx="110" cy="105" r="99"/>

            </g>

            <rect x="35" y="58"
                  width="143" height="96"
                  rx="13" fill="#15243b"
                  stroke="#60a5fa" stroke-width="2"/>

            <path d="M45 70L106 115L168 70
                     M45 143L85 103
                     M168 143L128 103"
                  fill="none"
                  stroke="#93c5fd"
                  stroke-width="2"/>

            <path d="M24 83V46H61
                     M152 46H190V83
                     M24 130V167H61
                     M152 167H190V130"
                  fill="none"
                  stroke="#60a5fa"
                  stroke-width="3"
                  stroke-linecap="round"/>

            <g>

                <rect x="25" y="58"
                      width="165" height="18"
                      fill="#60a5fa" opacity=".13"/>

                <path d="M25 67H190"
                      stroke="#60a5fa"
                      stroke-width="2"/>

                <animateTransform
                    attributeName="transform"
                    type="translate"
                    values="0 0;0 76;0 0"
                    dur="3s"
                    repeatCount="indefinite"/>

            </g>

            <path d="M164 119L190 129V151
                     Q190 172 164 185
                     Q138 172 138 151V129Z"
                  fill="#0d192e"
                  stroke="#60a5fa"
                  stroke-width="2.5"/>

            <path d="M151 151L161 161L178 141"
                  fill="none"
                  stroke="#93c5fd"
                  stroke-width="4"
                  stroke-linecap="round"
                  stroke-linejoin="round"/>

        </svg>'''

        art = base64.b64encode(svg.encode()).decode()

        # ==========================================
        # HERO SECTION
        # ==========================================

        html(f'''
        <div class="sd-hero">

            <div class="sd-top">

                <div class="sd-copy">

                    <div class="sd-eyebrow">
                        SPAMLENS / EMAIL INTELLIGENCE
                    </div>

                    <h1>
                        Look beyond<br>
                        <span>the inbox.</span>
                    </h1>

                    <p>
                        Detect spam, inspect textual evidence
                        and understand how the nearest
                        neighbors determine the prediction.
                    </p>

                    <div class="sd-tags">
                        <span>Live Detection</span>
                        <span>Explainable Classification</span>
                        <span>Cosine KNN</span>
                    </div>

                </div>

                <img class="sd-art"
                     src="data:image/svg+xml;base64,{art}"
                     alt="Animated email scanner">

            </div>

            <div class="sd-flow">

                <div>
                    <b>01 / Analyze</b>
                    <small>Inspect email content</small>
                </div>

                <div>
                    <b>02 / Compare</b>
                    <small>Find nearest neighbors</small>
                </div>

                <div>
                    <b>03 / Explain</b>
                    <small>Understand the prediction</small>
                </div>

            </div>

        </div>
        ''')

        # ==========================================
        # EMAIL INPUT
        # ==========================================

        st.subheader('Scan an email')

        a,b = st.columns([2,1])

        with a:

            subject,body = load_demo_form('detect')

        with b:

            rep = rep_select('det_rep')

            st.caption(
                'Default: Porter stemming '
                '(highest recorded test F1). '
                'All three trained classifiers are available.'
            )

            st.caption(
                'Text is processed in this session; '
                'submitted emails are not intentionally '
                'saved by the app.'
            )

        if st.button(
            'Analyze email',
            type='primary',
            key='detect_go'
        ):

            if not (subject.strip() or body.strip()):

                st.warning('Enter an email or load a demo.')
                return

            trace = preprocess(subject,body)

            result = predict_preprocessed(
                trace[rep],
                rep
            )

            st.session_state['detection_result'] = (
                trace,
                result,
                rep
            )

        if 'detection_result' not in st.session_state:
            return

        trace,result,used = st.session_state[
            'detection_result'
        ]

        pred = result['prediction']

        st.caption(
            f'Last analyzed input | {REPS[used]} | '
            'Click Analyze email after changes.'
        )

        # ==========================================
        # DYNAMIC CLASSIFICATION REPORT
        # ==========================================

        if pred == 'Spam':

            accent = '#fb7185'
            bg = '#39212c'
            title = 'Spam Detected'

            desc = (
                'The classifier predicts spam '
                'based on nearest-neighbor voting.'
            )

            mark = '<path d="M12 7V12M12 16H12.01"/>'

        elif pred == 'Ham':

            accent = '#34d399'
            bg = '#123c36'
            title = 'Classified as Ham'

            desc = (
                'The classifier predicts a legitimate '
                'email based on nearest-neighbor voting.'
            )

            mark = '<path d="M8 12L11 15L16 9"/>'

        else:

            accent = '#fbbf24'
            bg = '#40331d'
            title = 'Insufficient Evidence'

            desc = (
                'There is not enough lexical overlap '
                'for a reliable classification.'
            )

            mark = '<path d="M12 7V12M12 16H12.01"/>'

        html(f'''
        <div class="sd-report">

            <div class="sd-symbol"
                 style="background:{bg}">

                <svg viewBox="0 0 24 24"
                     fill="none"
                     stroke="{accent}"
                     stroke-width="1.8"
                     stroke-linecap="round"
                     stroke-linejoin="round">

                    <path d="M12 2L21 6V12
                             C21 17 17 20 12 22
                             C7 20 3 17 3 12V6Z"/>

                    {mark}

                </svg>

            </div>

            <div>

                <small>EMAIL CLASSIFICATION REPORT</small>

                <h2 style="color:{accent}">
                    {title}
                </h2>

                <p>{desc}</p>

            </div>

        </div>
        ''')

        # ==========================================
        # ANALYSIS TABS
        # ==========================================

        tabs = st.tabs([
            'Prediction',
            'Preprocessing',
            'TF-IDF Features',
            'Nearest Neighbors',
            'Pattern Matching'
        ])

        # ==========================================
        # TAB 1: PREDICTION
        # ==========================================

        with tabs[0]:

            if 'neighbors' in result:

                n = result['neighbors']

                k = int(result['k'])

                spam_votes = int(result['spam_votes'])

                ham_votes = k - spam_votes

                agreement = (
                    f'{(spam_votes if pred=="Spam" else ham_votes)/k:.0%}'
                    if pred in ('Spam','Ham')
                    else 'N/A'
                )

                items = [

                    (
                        'Neighbor agreement',
                        agreement,
                        'Not a calibrated probability'
                    ),

                    (
                        'Average similarity',
                        f'{n["Cosine similarity"].mean():.4f}',
                        'Across nearest neighbors'
                    ),

                    (
                        'Max similarity',
                        f'{result["max_similarity"]:.4f}',
                        'Closest training vector'
                    ),

                    (
                        'Classifier',
                        f'KNN | K={k}',
                        REPS[used]
                    )

                ]

                for col,item in zip(st.columns(4),items):

                    with col:
                        stat(*item)

                st.markdown('**Nearest-neighbor voting**')

                tiles = []

                for _,row in n.iterrows():

                    if row['Label'] == 'Spam':

                        color = '#be4059'
                        back = '#fff0f3'

                    else:

                        color = '#087d68'
                        back = '#e9f8f3'

                    tiles.append(f'''
                    <div class="sd-vote"
                         style="
                         color:{color};
                         background:{back}">

                        <small>
                            #{int(row["Neighbor"])}
                        </small>

                        {escape(str(row["Label"]).upper())}

                    </div>
                    ''')

                html(
                    f'<div class="sd-votes" style="'
                    f'grid-template-columns:repeat({k},minmax(0,1fr))">'
                    + ''.join(tiles)
                    + '</div>'
                )

                st.caption(
                    f'{spam_votes} Spam | '
                    f'{ham_votes} Ham | '
                    f'{result["nnz"]:,} non-zero TF-IDF features. '
                    'Vote share is not a calibrated probability.'
                )

                if result['max_similarity'] < .15:

                    st.warning(
                        'Low lexical overlap. '
                        'Treat this result cautiously. '
                        'The 0.15 warning threshold is '
                        'illustrative, not calibrated.'
                    )

            else:

                st.warning(
                    'No known TF-IDF features. '
                    'No reliable vote can be reported.'
                )

            st.caption(
                'Academic demonstration only. '
                'A Ham prediction does not establish '
                'that an email or its links are safe.'
            )

        # ==========================================
        # TAB 2: PREPROCESSING VISUALIZER
        # ==========================================

        with tabs[1]:

            st.markdown('**Text transformation**')

            items = [

                (
                    'Original words',
                    len(trace['raw'].split()),
                    'Combined subject and message'
                ),

                (
                    'Cleaned tokens',
                    len(trace['tokens']),
                    'Treebank tokenizer'
                ),

                (
                    'Retained tokens',
                    len(trace['filtered']),
                    'After stopword removal'
                )

            ]

            for col,item in zip(st.columns(3),items):

                with col:
                    stat(*item)

            # Original text

            with st.expander(
                '01 | Original combined email'
            ):

                text_panel(
                    'Subject + message',
                    trace['raw']
                )

            # Cleaning

            with st.expander(
                '02 | Text cleaning',
                expanded=True
            ):

                text_panel(
                    'Lowercase, HTML, URL, email and symbol removal',
                    trace['cleaned']
                )

            # Tokenization and stopwords

            with st.expander(
                '03 | Tokenization and stopword removal',
                expanded=True
            ):

                a,b = st.columns(2)

                with a:

                    text_panel(
                        'All tokens',
                        ' | '.join(trace['tokens'])
                    )

                with b:

                    text_panel(
                        'Removed stopwords',
                        ' | '.join(trace['removed'])
                    )

                text_panel(
                    'Retained text',
                    trace['clean']
                )

                st.caption(
                    'Negation words no, not and nor are preserved.'
                )

            # Stemming and lemmatization

            with st.expander(
                '04 | Morphological normalization',
                expanded=True
            ):

                a,b = st.columns(2)

                with a:

                    text_panel(
                        'Porter stemming',
                        trace['stemmed']
                    )

                with b:

                    text_panel(
                        'WordNet lemmatization',
                        trace['lemmatized']
                    )

                st.caption(
                    f'Active classifier representation: {REPS[used]}'
                )

                if trace['tags']:

                    table = pd.DataFrame({

                        'Token':trace['filtered'],

                        'POS':[
                            t[1] for t in trace['tags']
                        ],

                        'Stem':trace['stemmed'].split(),

                        'Lemma':trace['lemmatized'].split()

                    })

                    st.dataframe(
                        table,
                        hide_index=True,
                        use_container_width=True
                    )

        # ==========================================
        # TAB 3: TF-IDF FEATURES
        # ==========================================

        with tabs[2]:

            st.markdown(
                '**Most informative features in this email**'
            )

            a,b = st.columns(2)

            with a:

                stat(
                    'Vector dimensions',
                    f'{result["dimensions"]:,}',
                    'Training vocabulary'
                )

            with b:

                stat(
                    'Non-zero features',
                    f'{result["nnz"]:,}',
                    'Features present in this email'
                )

            st.caption(
                'Weights are from the train-only '
                'classifier vectorizer. '
                'High weight is not proof of spam.'
            )

            if result['nnz']:

                f = result['features'].sort_values(
                    'TF-IDF',
                    ascending=True
                )

                fig = px.bar(
                    f,
                    x='TF-IDF',
                    y='Feature',
                    orientation='h',
                    text='TF-IDF',
                    color_discrete_sequence=[BLUE]
                )

                fig.update_traces(
                    texttemplate='%{x:.3f}',
                    textposition='outside',
                    cliponaxis=False
                )

                fig.update_xaxes(
                    rangemode='tozero',
                    range=[
                        0,
                        max(
                            float(f['TF-IDF'].max())*1.2,
                            .01
                        )
                    ]
                )

                fig.update_yaxes(
                    title=None,
                    automargin=True
                )

                chart(
                    fig,
                    'sd_features',
                    max(250,24*len(f)+60)
                )

                with st.expander(
                    'View exact feature weights'
                ):

                    st.dataframe(
                        result['features'],
                        hide_index=True,
                        use_container_width=True
                    )

            else:

                st.info('No in-vocabulary features.')

        # ==========================================
        # TAB 4: NEAREST NEIGHBORS
        # ==========================================

        with tabs[3]:

            st.markdown('**Closest training examples**')

            if 'neighbors' in result:

                n = result['neighbors']

                for _,row in n.iterrows():

                    label = str(row['Label'])

                    bar(
                        f'Neighbor {int(row["Neighbor"]):02d} | {label}',

                        float(row['Cosine similarity']),

                        RED if label=='Spam' else TEAL,

                        f'Training position: '
                        f'{int(row["Training position"]):,}'
                    )

                with st.expander(
                    'View similarity chart and exact values'
                ):

                    fig = px.bar(
                        n,
                        x='Neighbor',
                        y='Cosine similarity',
                        color='Label',
                        color_discrete_map={
                            'Spam':RED,
                            'Ham':TEAL
                        },
                        range_y=[0,1]
                    )

                    fig.update_xaxes(dtick=1)

                    chart(
                        fig,
                        'sd_neighbors',
                        280
                    )

                    st.dataframe(
                        n,
                        hide_index=True,
                        use_container_width=True
                    )

                st.caption(
                    'Training positions refer to the '
                    'saved KNN matrix. '
                    'Raw training messages are not exposed.'
                )

            else:

                st.info(
                    'No neighbors reported for an '
                    'empty TF-IDF vector.'
                )

        # ==========================================
        # TAB 5: SPAM PATTERN MATCHING
        # ==========================================

        with tabs[4]:

            st.markdown('**Spam pattern matching**')

            if pred == 'Spam':

                res = patterns(trace['lemmatized'])

                if res is None:

                    st.warning(
                        'No informative overlap '
                        'with the spam centroids.'
                    )

                else:

                    df,km_id = res

                    df = df.copy().sort_values(
                        'Cosine similarity',
                        ascending=False
                    )

                    df['Pattern'] = [

                        cluster_name(c,'lemmatized')

                        for c in df.Cluster

                    ]

                    top = df.iloc[0]

                    html(f'''
                    <div class="sd-match">

                        <small>
                            TOP COSINE MATCH |
                            CLUSTER {int(top["Cluster"])}
                        </small>

                        <b>
                            {escape(str(top["Pattern"]))}
                        </b>

                    </div>
                    ''')

                    for i,(_,row) in enumerate(
                        df.iterrows()
                    ):

                        bar(
                            row['Pattern'],

                            float(row['Cosine similarity']),

                            BLUE if i==0 else GRAY,

                            f'Cluster {int(row["Cluster"])}'
                        )

                    with st.expander(
                        'Technical details and exact scores'
                    ):

                        fig = px.bar(
                            df.sort_values('Cosine similarity'),
                            x='Cosine similarity',
                            y='Pattern',
                            orientation='h',
                            range_x=[0,1],
                            color_discrete_sequence=[TEAL],
                            hover_data=['Cluster']
                        )

                        fig.update_yaxes(
                            title=None,
                            automargin=True
                        )

                        chart(
                            fig,
                            'sd_patterns',
                            270
                        )

                        st.dataframe(
                            df,
                            hide_index=True,
                            use_container_width=True
                        )

                        st.write(
                            'Standard K-Means Euclidean '
                            f'assignment: Cluster {km_id}. '
                            'Cosine ranking may differ because '
                            'centroids are not normalized.'
                        )

                    st.caption(
                        'Full-corpus lemmatized TF-IDF + K-Means, '
                        'independent of the classifier. '
                        'The closest pattern is exploratory, '
                        'not a verified subtype or phishing diagnosis.'
                    )

            else:

                st.info(
                    'Pattern matching is shown for '
                    'predicted spam only. Use Pattern Explorer '
                    'for exploratory matching of any text.'
                )


def inbox():

    import base64
    import hashlib
    import requests
    from html import escape
    from html.parser import HTMLParser

    # ==========================================
    # UI DESIGN SYSTEM
    # ==========================================

    def html(content):
        cleaned = " ".join(
            line.strip()
            for line in content.splitlines()
        )

        st.markdown(
            cleaned,
            unsafe_allow_html=True
        )

    html('''
    <style>
    .ib-hero {
        background:radial-gradient(
            ellipse at top right,
            #1c3b65 0%, #101e34 45%, #080f20 100%
        );
        border-radius:22px;
        padding:32px 38px;
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:24px;
        overflow:hidden;
        margin-bottom:22px;
    }

    .ib-eyebrow {
        color:#93c5fd;
        font-size:11px;
        font-weight:800;
        letter-spacing:2.2px;
    }

    .ib-hero h1 {
        color:#60a5fa !important;
        font-size:clamp(28px,4vw,48px);
        font-weight:800;
        letter-spacing:-1.8px;
        line-height:1.15;
        margin:18px 0;
    }

    .ib-hero p {
        color:#cbd5e1;
        font-size:15px;
        max-width:560px;
        line-height:1.7;
    }

    .ib-tag {
        display:inline-block;
        border:1px solid #334b6b;
        background:#172a45;
        color:#dbeafe;
        border-radius:7px;
        padding:7px 11px;
        font-size:11px;
        margin:5px 5px 0 0;
    }

    .ib-visual {
        width:245px;
        flex-shrink:0;
    }

    .ib-scanline {
        animation:ibScan 3s ease-in-out infinite;
    }

    @keyframes ibScan {
        0%,100% {transform:translateY(-30px);opacity:.35}
        50% {transform:translateY(35px);opacity:1}
    }

    @media(prefers-reduced-motion:reduce) {
        .ib-scanline {animation:none}
    }

    .ib-source {
        padding:20px;
        border:1px solid #dce5f0;
        background:white;
        border-radius:16px;
        min-height:140px;
        margin-bottom:10px;
    }

    .ib-source.active {
        border:1.5px solid #2458d3;
        background:linear-gradient(145deg,#fff,#f0f5ff);
    }

    .ib-source-icon {
        width:42px;
        height:42px;
        display:flex;
        align-items:center;
        justify-content:center;
        background:#eaf0ff;
        border-radius:12px;
        color:#2458d3;
        font-size:24px;
        font-weight:700;
        margin-bottom:12px;
    }

    .ib-source-title {
        font-size:18px;
        color:#14243d;
        font-weight:750;
        margin-bottom:5px;
    }

    .ib-source-desc {
        color:#64748b;
        font-size:12px;
        line-height:1.6;
    }

    .ib-stat {
        background:white;
        border:1px solid #dce5f0;
        border-radius:16px;
        padding:19px;
        min-height:135px;
        box-shadow:0 4px 15px rgba(20,36,61,.025);
    }

    .ib-stat-label {
        font-size:12px;
        font-weight:650;
        color:#64748b;
    }

    .ib-stat-value {
        font-size:32px;
        font-weight:800;
        letter-spacing:-1px;
        margin:9px 0;
    }

    .ib-stat-desc {
        font-size:11px;
        color:#64748b;
    }

    .ib-section {
        font-size:20px;
        font-weight:750;
        color:#14243d;
        letter-spacing:-.5px;
        margin:22px 0 10px;
    }

    .ib-account {
        background:#ecfdf5;
        border:1px solid #b7e6d3;
        border-radius:12px;
        padding:15px 18px;
        color:#087d68;
        font-size:13px;
        overflow-wrap:anywhere;
    }

    .ib-report {
        background:linear-gradient(130deg,#101e34,#182d48);
        border-radius:16px;
        padding:24px;
        color:white;
        margin-bottom:15px;
    }

    .ib-report h3 {
        color:white !important;
        font-size:22px;
        overflow-wrap:anywhere;
    }

    .ib-pill {
        display:inline-block;
        padding:7px 12px;
        border-radius:7px;
        font-size:12px;
        font-weight:700;
    }

    .ib-bar {
        height:8px;
        background:#e8edf5;
        border-radius:20px;
        overflow:hidden;
        margin:8px 0 15px;
    }

    @media(max-width:700px) {
        .ib-hero {padding:24px}
        .ib-visual {display:none}
        .ib-stat-value {font-size:25px}
    }
    </style>
    ''')

    # ==========================================
    # HERO
    # ==========================================

    html('''
    <div class="ib-hero">
        <div>
            <div class="ib-eyebrow">
                SPAMLENS / INBOX INTELLIGENCE
            </div>

            <h1>Your inbox.<br>Understood.</h1>

            <p>
                Connect your mailbox, scan multiple emails
                and discover suspicious textual patterns
                through explainable machine learning.
            </p>

            <span class="ib-tag">Live Gmail</span>
            <span class="ib-tag">Read-only access</span>
            <span class="ib-tag">Cosine KNN</span>
        </div>

        <div class="ib-visual">
            <svg viewBox="0 0 250 210"
                 xmlns="http://www.w3.org/2000/svg">

                <circle cx="125" cy="105" r="91"
                        fill="none"
                        stroke="#294a73"
                        stroke-dasharray="5 7"/>

                <circle cx="125" cy="105" r="73"
                        fill="#152843"
                        stroke="#294a73"/>

                <rect x="52" y="57"
                      width="146" height="96"
                      rx="14"
                      fill="#1e3a5f"
                      stroke="#60a5fa"
                      stroke-width="2"/>

                <path d="M55 63 L125 111 L195 63"
                      fill="none"
                      stroke="#93c5fd"
                      stroke-width="2.5"/>

                <path d="M55 149 L105 99
                         M195 149 L145 99"
                      fill="none"
                      stroke="#416a9d"
                      stroke-width="2"/>

                <g class="ib-scanline">
                    <rect x="35" y="103"
                          width="180" height="3"
                          rx="2" fill="#60a5fa"/>
                    <rect x="35" y="96"
                          width="180" height="16"
                          fill="#60a5fa" opacity=".10"/>
                </g>

                <circle cx="195" cy="150" r="27"
                        fill="#087d83"
                        stroke="#6ee7b7"
                        stroke-width="2"/>

                <path d="M183 150 L192 159 L207 141"
                      stroke="white"
                      stroke-width="4"
                      stroke-linecap="round"
                      stroke-linejoin="round"
                      fill="none"/>
            </svg>
        </div>
    </div>
    ''')

    # ==========================================
    # SESSION AND PRIVACY
    # ==========================================

    ss = st.session_state

    ss.pop("inbox_result", None)

    ss.setdefault("sl_ib_mode", "Gmail")
    ss.setdefault("sl_ib_owner", None)

    def clear_gmail():
        for key in (
            "sl_ib_gmail_result",
            "sl_ib_gmail_detail",
            "sl_ib_gmail_search",
            "sl_ib_gmail_filter",
            "sl_ib_owner"
        ):
            ss.pop(key, None)

    try:
        auth_configured = bool(st.secrets.get("auth"))
    except Exception:
        auth_configured = False

    logged_in = False
    token = None
    account = ""

    if auth_configured:
        try:
            logged_in = bool(st.user.is_logged_in)

            if logged_in:
                account = str(
                    st.user.get("email", "Google account")
                )

                token = st.user.tokens.get("access")

        except (AttributeError, KeyError, TypeError):
            token = None

    owner = (
        hashlib.sha256(token.encode()).hexdigest()
        if isinstance(token, str) and token
        else None
    )

    if ss.get("sl_ib_owner") != owner or owner is None:
        clear_gmail()

    ss["sl_ib_owner"] = owner

    # ==========================================
    # SOURCE SELECTION
    # ==========================================

    def choose_source(mode):
        ss["sl_ib_mode"] = mode

    a, b = st.columns(2)

    with a:

        active = (
            "active" if ss["sl_ib_mode"] == "Gmail" else ""
        )

        html(f'''
        <div class="ib-source {active}">
            <div class="ib-source-icon"
                 style="background:#fff0f0">
                <svg viewBox="0 0 24 24" width="26">
                    <path d="M3 5 L12 12 L21 5"
                          fill="none" stroke="#ea4335"
                          stroke-width="3"/>
                    <path d="M3 5 V20"
                          stroke="#4285f4" stroke-width="3"/>
                    <path d="M21 5 V20"
                          stroke="#34a853" stroke-width="3"/>
                </svg>
            </div>
            <div class="ib-source-title">Gmail Inbox</div>
            <div class="ib-source-desc">
                Analyze real emails from your Google account.
            </div>
        </div>
        ''')

        st.button(
            "Gmail Inbox",
            key="sl_ib_choose_gmail",
            type=(
                "primary"
                if ss["sl_ib_mode"] == "Gmail"
                else "secondary"
            ),
            use_container_width=True,
            on_click=choose_source,
            args=("Gmail",)
        )

    with b:

        active = (
            "active" if ss["sl_ib_mode"] == "Demo" else ""
        )

        html(f'''
        <div class="ib-source {active}">
            <div class="ib-source-icon">
                <svg viewBox="0 0 24 24" width="26"
                     fill="none" stroke="#2458d3"
                     stroke-width="1.8">
                    <rect x="3" y="4" width="18"
                          height="16" rx="3"/>
                    <path d="M3 13 H8 L10 16 H14
                             L16 13 H21"/>
                </svg>
            </div>
            <div class="ib-source-title">Demo Inbox</div>
            <div class="ib-source-desc">
                Explore synthetic emails without signing in.
            </div>
        </div>
        ''')

        st.button(
            "Demo Inbox",
            key="sl_ib_choose_demo",
            type=(
                "primary"
                if ss["sl_ib_mode"] == "Demo"
                else "secondary"
            ),
            use_container_width=True,
            on_click=choose_source,
            args=("Demo",)
        )

    mode = ss["sl_ib_mode"]

    # ==========================================
    # GMAIL API BACKEND
    # ==========================================

    class GmailError(Exception):
        pass

    class HTMLText(HTMLParser):

        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.parts = []
            self.hidden = 0

        def handle_starttag(self, tag, attrs):

            if tag in ("script", "style", "head"):
                self.hidden += 1

            elif tag in (
                "br", "p", "div", "li", "tr", "section"
            ):
                self.parts.append(" ")

        def handle_endtag(self, tag):

            if tag in ("script", "style", "head"):
                self.hidden = max(0, self.hidden - 1)

            elif tag in ("p", "div", "li", "tr"):
                self.parts.append(" ")

        def handle_data(self, data):

            if self.hidden == 0:
                self.parts.append(data)

        def result(self):
            return " ".join(
                " ".join(self.parts).split()
            )

    def decode_body(data):

        if not data:
            return ""

        try:
            padded = data + "=" * (-len(data) % 4)

            return base64.urlsafe_b64decode(
                padded
            ).decode("utf-8", errors="replace")

        except Exception:
            return ""

    def extract_body(payload):

        plain = []
        formatted = []

        def walk(part):

            mime = part.get("mimeType", "").lower()

            headers = {
                str(h.get("name", "")).lower():
                str(h.get("value", ""))
                for h in part.get("headers", [])
            }

            disposition = headers.get(
                "content-disposition", ""
            ).lower()

            if (
                part.get("filename")
                or "attachment" in disposition
            ):
                return

            data = part.get("body", {}).get("data")

            if mime == "text/plain" and data:

                plain.append(decode_body(data))

            elif mime == "text/html" and data:

                parser = HTMLText()

                try:
                    parser.feed(decode_body(data))
                    formatted.append(parser.result())
                except Exception:
                    pass

            for child in part.get("parts", []):
                walk(child)

        walk(payload)

        text = "\n".join(
            p for p in plain if p.strip()
        )

        if not text.strip():
            text = "\n".join(formatted)

        return text.strip()

    def gmail_get(endpoint, params=None):

        try:
            response = requests.get(
                "https://gmail.googleapis.com/gmail/v1/"
                "users/me/" + endpoint,
                headers={
                    "Authorization": f"Bearer {token}"
                },
                params=params,
                timeout=(8, 25)
            )

        except requests.RequestException:
            raise GmailError(
                "Gmail connection failed. Please try again."
            ) from None

        if response.status_code == 401:

            raise GmailError(
                "Google access expired. Sign out "
                "and reconnect your account."
            )

        if response.status_code == 403:

            raise GmailError(
                "Gmail permission denied or API quota reached. "
                "Check your account permissions."
            )

        if response.status_code == 429:

            raise GmailError(
                "Gmail request limit reached. Try again later."
            )

        if response.status_code != 200:

            raise GmailError(
                f"Gmail API returned HTTP "
                f"{response.status_code}."
            )

        return response.json()

    def fetch_emails(limit, folder, progress):

        messages = []
        page_token = None

        while len(messages) < limit:

            params = {
                "maxResults": min(
                    100, limit - len(messages)
                ),
                "labelIds": folder,
                "includeSpamTrash": (
                    "true" if folder == "SPAM" else "false"
                )
            }

            if page_token:
                params["pageToken"] = page_token

            response = gmail_get(
                "messages", params
            )

            messages.extend(
                response.get("messages", [])
            )

            page_token = response.get("nextPageToken")

            if not page_token:
                break

        messages = messages[:limit]

        emails = []
        skipped = 0

        for i, item in enumerate(messages):

            try:

                message = gmail_get(
                    "messages/" + item["id"],
                    {"format": "full"}
                )

            except GmailError:
                raise

            payload = message.get("payload", {})

            headers = {
                str(h.get("name", "")).lower():
                str(h.get("value", ""))
                for h in payload.get("headers", [])
            }

            subject = headers.get("subject", "")
            body = extract_body(payload)

            body_source = "Message text"

            if not body:

                body = message.get("snippet", "")
                body_source = "Snippet only"

            if not subject.strip() and not body.strip():

                skipped += 1

            else:

                if len(body) > 20000:
                    body_source += " (truncated)"

                emails.append({
                    "subject": subject[:1000],
                    "body": body[:20000],
                    "sender": headers.get("from", ""),
                    "date": headers.get("date", ""),
                    "body_source": body_source
                })

            progress.progress(
                int(45 * (i + 1) / max(1, len(messages))),
                text=(
                    f"Reading email {i + 1} "
                    f"of {len(messages)}..."
                )
            )

        return emails, skipped

    # ==========================================
    # MODEL INFERENCE
    # ==========================================

    def scan_emails(emails, rep, progress, start=0):

        rows = []
        details = []
        failed = 0

        for i, email in enumerate(emails):

            try:

                trace = preprocess(
                    email["subject"],
                    email["body"]
                )

                result = predict_preprocessed(
                    trace[rep], rep
                )

                prediction = str(result["prediction"])

                votes = (
                    f"{result['spam_votes']}/{result['k']}"
                    if "spam_votes" in result
                    else "N/A"
                )

                max_sim = float(
                    result.get("max_similarity", np.nan)
                )

                pattern = "Not applicable"
                pattern_score = np.nan

                if prediction == "Spam":

                    pattern = "No informative match"

                    try:

                        matched = patterns(
                            trace["lemmatized"]
                        )

                        if matched is not None:

                            pattern_df, _ = matched

                            if not pattern_df.empty:

                                top = pattern_df.sort_values(
                                    "Cosine similarity",
                                    ascending=False
                                ).iloc[0]

                                pattern = cluster_name(
                                    int(top["Cluster"]),
                                    "lemmatized"
                                )

                                pattern_score = float(
                                    top["Cosine similarity"]
                                )

                    except Exception:
                        pattern = "Pattern unavailable"

                row = {
                    "Email": i + 1,
                    "Subject": (
                        email["subject"] or "(No subject)"
                    ),
                    "Prediction": prediction,
                    "Spam votes": votes,
                    "Max similarity": max_sim,
                    "Features": int(result["nnz"]),
                    "Closest pattern": pattern,
                    "Pattern similarity": pattern_score
                }

                rows.append(row)

                details.append({
                    **email,
                    "email_number": i + 1
                })

            except LookupError:
                raise

            except Exception:
                failed += 1

            progress.progress(
                start + int(
                    (100 - start) *
                    (i + 1) / len(emails)
                ),
                text=(
                    f"Analyzing email {i + 1} "
                    f"of {len(emails)}..."
                )
            )

        return pd.DataFrame(rows), details, failed

    # ==========================================
    # GMAIL CONTROLS
    # ==========================================

    if mode == "Gmail":

        html('<div class="ib-section">Mailbox connection</div>')

        if not auth_configured:

            st.info(
                "Gmail is not configured on this deployment. "
                "You can still use Demo Inbox."
            )

            return

        if not logged_in:

            with st.container(border=True):

                st.markdown("**Connect your Google account**")

                st.write(
                    "Authorize read-only Gmail access to "
                    "analyze selected emails."
                )

                st.caption(
                    "SpamLens does not send, delete, modify "
                    "or move messages."
                )

                st.caption(
                    "Email text is processed for this scan. "
                    "Results remain in the current app session "
                    "and are not used for model training."
                )

                if st.button(
                    "Connect with Google",
                    key="sl_ib_login",
                    type="primary",
                    use_container_width=True
                ):
                    st.login()

            return

        left, right = st.columns([3, 1])

        with left:

            html(f'''
            <div class="ib-account">
                <strong>Connected to Gmail</strong><br>
                {escape(account)}
            </div>
            ''')

        with right:

            if st.button(
                "Disconnect",
                key="sl_ib_logout",
                use_container_width=True
            ):
                clear_gmail()
                st.logout()

        if not token:

            st.warning(
                "Google access token is unavailable. "
                "Disconnect and reconnect."
            )

            return

        html('<div class="ib-section">Scan configuration</div>')

        with st.container(border=True):

            c1, c2, c3 = st.columns(3)

            with c1:

                folder = st.selectbox(
                    "Mailbox folder",
                    ["INBOX", "SPAM"],
                    format_func=lambda x: {
                        "INBOX": "Inbox",
                        "SPAM": "Spam folder"
                    }[x],
                    key="sl_ib_folder"
                )

            with c2:

                limit = st.selectbox(
                    "Emails to scan",
                    [5, 10, 20, 30, 50],
                    index=1,
                    key="sl_ib_limit"
                )

            with c3:

                rep = rep_select(
                    "sl_ib_gmail_rep"
                )

            st.caption(
                "Only the selected folder and number of "
                "messages will be analyzed. Attachments "
                "are not scanned."
            )

            run = st.button(
                "Scan Gmail inbox",
                key="sl_ib_scan_gmail",
                type="primary",
                use_container_width=True
            )

        result_key = "sl_ib_gmail_result"

        if run:

            ss.pop(result_key, None)
            ss.pop("sl_ib_gmail_detail", None)

            progress = st.progress(
                0, text="Connecting to Gmail..."
            )

            try:

                emails, skipped = fetch_emails(
                    limit, folder, progress
                )

                if not emails:

                    st.warning(
                        "No readable emails found "
                        "in the selected folder."
                    )

                else:

                    df, details, failed = scan_emails(
                        emails, rep, progress, start=45
                    )

                    if not df.empty:

                        ss[result_key] = {
                            "df": df,
                            "details": details,
                            "rep": rep,
                            "source": f"Gmail / {folder}",
                            "skipped": skipped,
                            "failed": failed
                        }

                    else:

                        st.error(
                            "No emails could be classified."
                        )

            except GmailError as error:

                st.error(str(error))

            except LookupError:

                st.error(
                    "Missing NLTK resources. "
                    "Run python setup_nltk.py."
                )

            except Exception:

                st.error(
                    "The scan could not be completed. "
                    "Please try again."
                )

            finally:

                progress.empty()

    # ==========================================
    # DEMO INBOX
    # ==========================================

    else:

        html('<div class="ib-section">Demo configuration</div>')

        with st.container(border=True):

            c1, c2 = st.columns([2, 1])

            with c1:

                selected = st.multiselect(
                    "Choose demo emails",
                    list(DEMOS),
                    default=list(DEMOS)[:7],
                    key="sl_ib_demo_selection"
                )

            with c2:

                rep = rep_select(
                    "sl_ib_demo_rep"
                )

            st.caption(
                "Synthetic examples for demonstrating "
                "the classifier without Gmail access."
            )

            with st.expander("Preview demo emails"):

                for name in selected:

                    subject, body = DEMOS[name]

                    st.markdown("**" + escape(name) + "**")
                    st.text(subject)
                    st.text(body)
                    st.divider()

            run = st.button(
                "Scan demo inbox",
                key="sl_ib_scan_demo",
                type="primary",
                use_container_width=True
            )

        result_key = "sl_ib_demo_result"

        if run:

            ss.pop(result_key, None)
            ss.pop("sl_ib_demo_detail", None)

            if not selected:

                st.warning(
                    "Select at least one demo email."
                )

            else:

                emails = [
                    {
                        "subject": DEMOS[name][0],
                        "body": DEMOS[name][1],
                        "sender": "Synthetic example",
                        "date": "",
                        "body_source": "Synthetic text"
                    }
                    for name in selected
                ]

                progress = st.progress(
                    0, text="Analyzing demo inbox..."
                )

                try:

                    df, details, failed = scan_emails(
                        emails, rep, progress
                    )

                    if not df.empty:

                        ss[result_key] = {
                            "df": df,
                            "details": details,
                            "rep": rep,
                            "source": "Demo inbox",
                            "skipped": 0,
                            "failed": failed
                        }

                    else:

                        st.error(
                            "No demo emails could be classified."
                        )

                finally:

                    progress.empty()

    # ==========================================
    # ANALYTICS DASHBOARD
    # ==========================================

    if result_key not in ss:
        return

    saved = ss[result_key]

    df = saved["df"]
    details = saved["details"]
    used = saved["rep"]

    total = len(df)

    spam = int(
        (df["Prediction"] == "Spam").sum()
    )

    ham = int(
        (df["Prediction"] == "Ham").sum()
    )

    insufficient = int(
        (df["Prediction"] ==
         "Insufficient evidence").sum()
    )

    spam_rate = 100 * spam / max(total, 1)

    html('<div class="ib-section">Inbox analytics</div>')

    st.caption(
        f"Last scan: {saved['source']} | "
        f"{REPS[used]} | "
        f"{total} classified emails"
    )

    if saved["skipped"] or saved["failed"]:

        st.warning(
            f"Skipped empty emails: {saved['skipped']} | "
            f"Classification failures: {saved['failed']}"
        )

    def stat(label, value, desc, color):

        html(f'''
        <div class="ib-stat">
            <div class="ib-stat-label">{label}</div>
            <div class="ib-stat-value"
                 style="color:{color}">{value}</div>
            <div class="ib-stat-desc">{desc}</div>
        </div>
        ''')

    for col, item in zip(
        st.columns(4),
        [
            ("Scanned", total, "Classified emails", BLUE),
            ("Spam", spam, "Predicted spam", RED),
            ("Ham", ham, "Predicted legitimate", TEAL),
            (
                "Insufficient",
                insufficient,
                "No informative overlap",
                GRAY
            )
        ]
    ):

        with col:
            stat(*item)

    a, b = st.columns([1, 1])

    with a:

        with st.container(border=True):

            st.markdown("**Prediction distribution**")

            fig = go.Figure(
                go.Pie(
                    labels=[
                        "Spam",
                        "Ham",
                        "Insufficient evidence"
                    ],
                    values=[spam, ham, insufficient],
                    hole=.74,
                    sort=False,
                    marker=dict(
                        colors=[RED, TEAL, GRAY],
                        line=dict(color="white", width=3)
                    ),
                    textinfo="none",
                    hovertemplate=(
                        "%{label}: %{value} "
                        "(%{percent})<extra></extra>"
                    )
                )
            )

            fig.add_annotation(
                text=(
                    f"<b>{spam_rate:.1f}%</b>"
                    "<br><span style='font-size:12px'>"
                    "Predicted spam</span>"
                ),
                x=.5,
                y=.5,
                showarrow=False,
                font=dict(size=24, color=NAVY)
            )

            fig.update_layout(
                height=300,
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=15, r=15, t=15, b=15)
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False},
                key="sl_ib_distribution"
            )

    with b:

        with st.container(border=True):

            st.markdown("**Classification breakdown**")

            for label, count, color in [
                ("Spam", spam, RED),
                ("Ham", ham, TEAL),
                ("Insufficient evidence", insufficient, GRAY)
            ]:

                pct = count / max(total, 1) * 100

                html(f'''
                <div style="
                    display:flex;
                    justify-content:space-between;
                    margin-top:18px;
                    color:#14243d;
                    font-size:13px;
                    font-weight:650">
                    <span>{label}</span>
                    <span>{count} / {total}
                    &nbsp; ({pct:.1f}%)</span>
                </div>

                <div class="ib-bar">
                    <div style="
                        height:100%;
                        width:{pct}%;
                        background:{color};
                        border-radius:20px">
                    </div>
                </div>
                ''')

            st.caption(
                "Distribution of model predictions, "
                "not verified Gmail ground-truth labels."
            )

    # ==========================================
    # SPAM PATTERN SUMMARY
    # ==========================================

    spam_df = df[
        df["Prediction"] == "Spam"
    ]

    valid_patterns = spam_df[
        spam_df["Pattern similarity"].notna()
    ]

    if not valid_patterns.empty:

        html(
            '<div class="ib-section">'
            'Discovered spam patterns</div>'
        )

        counts = (
            valid_patterns["Closest pattern"]
            .value_counts()
            .head(5)
        )

        with st.container(border=True):

            for name, count in counts.items():

                pct = 100 * count / len(valid_patterns)

                html(f'''
                <div style="
                    display:flex;
                    justify-content:space-between;
                    gap:15px;
                    font-size:13px;
                    font-weight:600;
                    color:#14243d">
                    <span>{escape(str(name))}</span>
                    <span>{count}</span>
                </div>

                <div class="ib-bar">
                    <div style="
                        width:{pct}%;
                        height:100%;
                        background:linear-gradient(
                            90deg,#2458d3,#60a5fa
                        );
                        border-radius:20px">
                    </div>
                </div>
                ''')

            st.caption(
                "Closest exploratory K-Means patterns "
                "among predicted spam emails with a match. "
                "A match does not establish subtype membership."
            )

    # ==========================================
    # EMAIL INTELLIGENCE CENTER
    # ==========================================

    html(
        '<div class="ib-section">'
        'Email intelligence center</div>'
    )

    prefix = (
        "sl_ib_gmail"
        if mode == "Gmail"
        else "sl_ib_demo"
    )

    c1, c2 = st.columns([2, 1])

    with c1:

        query = st.text_input(
            "Search emails",
            placeholder="Search by subject...",
            key=prefix + "_search"
        )

    with c2:

        selected_filter = st.selectbox(
            "Prediction",
            [
                "All",
                "Spam",
                "Ham",
                "Insufficient evidence"
            ],
            key=prefix + "_filter"
        )

    filtered = df.copy()

    if selected_filter != "All":

        filtered = filtered[
            filtered["Prediction"] == selected_filter
        ]

    if query.strip():

        filtered = filtered[
            filtered["Subject"].str.contains(
                query.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    st.caption(
        f"Showing {len(filtered)} of {total} emails"
    )

    st.dataframe(
        filtered[
            [
                "Email",
                "Subject",
                "Prediction",
                "Spam votes",
                "Max similarity"
            ]
        ],
        hide_index=True,
        use_container_width=True,
        column_config={
            "Email": st.column_config.NumberColumn(
                "#", format="%d", width="small"
            ),
            "Subject": st.column_config.TextColumn(
                "Email subject", width="large"
            ),
            "Max similarity":
                st.column_config.ProgressColumn(
                    "Max similarity",
                    min_value=0,
                    max_value=1,
                    format="%.3f"
                )
        }
    )

    # ==========================================
    # INDIVIDUAL EMAIL REPORT
    # ==========================================

    if not filtered.empty:

        html(
            '<div class="ib-section">'
            'Individual email report</div>'
        )

        labels = {
            int(row["Email"]): str(row["Subject"])
            for _, row in filtered.iterrows()
        }

        chosen = st.selectbox(
            "Select an email to inspect",
            list(labels),
            format_func=lambda i: (
                f"#{i:02d} | {labels[i][:100]}"
            ),
            key=prefix + "_detail"
        )

        row = df.loc[
            df["Email"] == chosen
        ].iloc[0]

        detail = next(
            item for item in details
            if item["email_number"] == chosen
        )

        pred = str(row["Prediction"])

        status_color = {
            "Spam": "#fda4af",
            "Ham": "#6ee7b7",
            "Insufficient evidence": "#cbd5e1"
        }.get(pred, "#cbd5e1")

        status_bg = {
            "Spam": "#492437",
            "Ham": "#123d38",
            "Insufficient evidence": "#334155"
        }.get(pred, "#334155")

        html(f'''
        <div class="ib-report">
            <div style="
                font-size:10px;
                letter-spacing:2px;
                color:#93c5fd;
                font-weight:700">
                EMAIL CLASSIFICATION REPORT
            </div>

            <h3>{escape(str(row["Subject"]))}</h3>

            <span class="ib-pill"
                  style="
                  color:{status_color};
                  background:{status_bg}">
                {escape(pred.upper())}
            </span>
        </div>
        ''')

        similarity = row["Max similarity"]

        sim_text = (
            f"{similarity:.3f}"
            if pd.notna(similarity)
            else "N/A"
        )

        for col, item in zip(
            st.columns(3),
            [
                (
                    "Spam votes",
                    escape(str(row["Spam votes"])),
                    "KNN neighbor voting",
                    RED
                ),
                (
                    "Max similarity",
                    sim_text,
                    "Closest training email",
                    BLUE
                ),
                (
                    "TF-IDF features",
                    int(row["Features"]),
                    "Non-zero features",
                    TEAL
                )
            ]
        ):

            with col:
                stat(*item)

        st.caption(
            "Neighbor vote share is not a calibrated "
            "probability. A Ham prediction does not "
            "guarantee that an email is safe."
        )

        if (
            pd.notna(similarity)
            and float(similarity) < .15
        ):

            st.warning(
                "Low lexical overlap with training emails. "
                "Interpret this prediction cautiously."
            )

        if pred == "Spam":

            with st.container(border=True):

                st.markdown("**Closest spam pattern**")

                st.text(str(row["Closest pattern"]))

                score = row["Pattern similarity"]

                if pd.notna(score):

                    st.progress(
                        max(0.0, min(1.0, float(score))),
                        text=(
                            f"Centroid cosine similarity: "
                            f"{score:.3f}"
                        )
                    )

                st.caption(
                    "Independent lemmatized K-Means "
                    "pattern matching. Exploratory only."
                )

        with st.expander("View original email text"):

            st.caption("Sender")
            st.text(detail["sender"] or "Not available")

            if detail["date"]:

                st.caption("Date")
                st.text(detail["date"])

            st.caption(
                "Content source: " + detail["body_source"]
            )

            st.text(detail["body"])

    # ==========================================
    # EXPORT AND PRIVACY CONTROLS
    # ==========================================

    st.divider()

    export = df.copy()

    def safe_csv(value):

        if isinstance(value, str):

            if value.lstrip().startswith(
                ("=", "+", "-", "@", "\t", "\r", "\n")
            ):
                return "'" + value

        return value

    for column in export.select_dtypes(
        include=["object", "string"]
    ).columns:

        export[column] = export[column].map(safe_csv)

    a, b = st.columns(2)

    with a:

        st.download_button(
            "Download scan report",
            export.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="spamlens_inbox_report.csv",
            mime="text/csv",
            key="sl_ib_export",
            use_container_width=True
        )

    with b:

        if st.button(
            "Clear scan results",
            key="sl_ib_clear",
            use_container_width=True
        ):

            ss.pop(result_key, None)
            st.rerun()

    st.caption(
        "Privacy: this page keeps scan results in session "
        "memory. No email bodies or access tokens are "
        "included in the CSV export. The exported report "
        "does contain email subjects. Disconnecting clears "
        "Gmail results from this session."
    )


def similarity():
    import base64
    from html import escape

    # ==========================================
    # HTML HELPER
    # ==========================================

    def html(markup):
        st.markdown(
            ''.join(line.strip() for line in markup.splitlines()),
            unsafe_allow_html=True
        )

    # ==========================================
    # PAGE STYLING
    # ==========================================

    html('''<style>

    .slab-hero {
        background: radial-gradient(
            ellipse at 90% 15%,
            #193663 0%,
            #0d192e 42%,
            #080f20 80%
        );
        border-radius:22px;
        padding:30px 34px;
        color:white;
        margin-bottom:10px;
    }

    .slab-top {
        display:flex;
        align-items:center;
        gap:24px;
    }

    .slab-copy {
        flex:1;
        min-width:0;
    }

    .slab-eyebrow {
        font-size:11px;
        letter-spacing:2px;
        color:#93c5fd;
        font-weight:700;
    }

    .slab-hero h1 {
        color:white;
        font-size:clamp(28px,3.4vw,48px);
        line-height:1.1;
        letter-spacing:-1.5px;
        margin:14px 0;
    }

    .slab-hero h1 span {
        color:#60a5fa;
    }

    .slab-hero p {
        color:#b7c8e2;
        font-size:15px;
        line-height:1.6;
        margin:0;
    }

    .slab-art {
        width:27%;
        max-width:230px;
        min-width:120px;
    }

    .slab-email {
        display:flex;
        align-items:center;
        gap:10px;
        margin-bottom:8px;
        color:#14243d;
        font-weight:700;
        font-size:17px;
    }

    .slab-email span {
        display:grid;
        place-items:center;
        width:34px;
        height:34px;
        border-radius:9px;
        color:white;
        font-size:14px;
    }

    .slab-result {
        background:#0d192e;
        border-radius:18px;
        padding:22px 26px;
        color:white;
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:18px;
        margin:8px 0;
    }

    .slab-result small {
        color:#a9bddb;
        font-size:11px;
        letter-spacing:1.4px;
        font-weight:700;
    }

    .slab-result h2 {
        font-size:clamp(34px,5vw,56px);
        color:#60a5fa;
        margin:5px 0;
        line-height:1.1;
        font-variant-numeric:tabular-nums;
    }

    .slab-result p {
        color:#cbd5e1;
        font-size:14px;
        margin:6px 0;
    }

    .slab-gauge {
        width:190px;
        max-width:42%;
        flex-shrink:0;
    }

    .slab-chips {
        display:flex;
        gap:8px;
        flex-wrap:wrap;
        margin:6px 0 14px;
    }

    .slab-chip {
        background:#e8effc;
        color:#2458d3;
        border:1px solid #dbe5f8;
        border-radius:8px;
        padding:6px 11px;
        font-size:13px;
        font-weight:600;
        overflow-wrap:anywhere;
    }

    @media(max-width:700px) {
        .slab-hero {padding:22px}
        .slab-art {min-width:90px}
        .slab-result {padding:18px}
    }

    @media(max-width:480px) {
        .slab-art {display:none}
        .slab-gauge {width:110px}
    }

    </style>''')

    # ==========================================
    # ANIMATED VECTOR ILLUSTRATION
    # ==========================================

    svg = '''<svg xmlns="http://www.w3.org/2000/svg"
        viewBox="0 0 260 240">

        <defs>

            <pattern id="grid"
                     width="26"
                     height="26"
                     patternUnits="userSpaceOnUse">

                <path d="M26 0H0V26"
                      fill="none"
                      stroke="#334a69"
                      stroke-opacity=".45"/>

            </pattern>

        </defs>

        <rect x="15" y="10"
              width="235" height="220"
              fill="url(#grid)"/>

        <path d="M40 20V205H245"
              fill="none"
              stroke="#64748b"
              stroke-width="1.5"/>

        <path d="M40 205L190 50L177 55
                 M190 50L185 64"
              fill="none"
              stroke="#60a5fa"
              stroke-width="3.5"
              stroke-linecap="round">

            <animate attributeName="opacity"
                     values="1;.55;1"
                     dur="3s"
                     repeatCount="indefinite"/>

        </path>

        <path d="M40 205L230 125L215 124
                 M230 125L221 136"
              fill="none"
              stroke="#2dd4bf"
              stroke-width="3.5"
              stroke-linecap="round"/>

        <path d="M74 170A49 49 0 0 1 85 186L40 205Z"
              fill="#60a5fa"
              fill-opacity=".2"
              stroke="#93c5fd"/>

        <text x="94" y="172"
              fill="white"
              font-size="18">&#952;</text>

        <circle cx="40" cy="205"
                r="4" fill="white"/>

        <rect x="155" y="12"
              width="70" height="35"
              rx="8" fill="#15243b"
              stroke="#60a5fa"/>

        <path d="M165 21H188V38H165Z
                 M165 21L176.5 30L188 21"
              fill="none"
              stroke="#93c5fd"/>

        <text x="199" y="34"
              fill="#93c5fd"
              font-size="13">A</text>

        <rect x="178" y="86"
              width="70" height="35"
              rx="8" fill="#123c36"
              stroke="#2dd4bf"/>

        <path d="M188 95H211V112H188Z
                 M188 95L199.5 104L211 95"
              fill="none"
              stroke="#5eead4"/>

        <text x="222" y="108"
              fill="#5eead4"
              font-size="13">B</text>

    </svg>'''

    art = base64.b64encode(svg.encode()).decode()

    # ==========================================
    # HERO SECTION
    # ==========================================

    html(f'''
    <div class="slab-hero">

        <div class="slab-top">

            <div class="slab-copy">

                <div class="slab-eyebrow">
                    SPAMLENS / SIMILARITY LAB
                </div>

                <h1>
                    Different emails.<br>
                    <span>Hidden connections.</span>
                </h1>

                <p>
                    Compare email content using TF-IDF and cosine similarity.
                </p>

            </div>

            <img class="slab-art"
                 src="data:image/svg+xml;base64,{art}"
                 alt="Illustrative email vectors">

        </div>

    </div>
    ''')

    # ==========================================
    # BUILT-IN DEMO EXAMPLES
    # ==========================================

    pairs = {
        'Custom emails': (
            ('', ''),
            ('', '')
        )
    }

    for name, entries in SIM_DEMOS.items():

        pairs[name] = tuple(
            ('', text)
            for _, text in entries[:2]
        )

    pairs['Spam vs. normal email'] = (
        DEMOS['Lottery prize'],
        DEMOS['Normal business']
    )

    pairs['Identical emails'] = (
        DEMOS['Lottery prize'],
        DEMOS['Lottery prize']
    )

    def load_pair():

        first, second = pairs[
            st.session_state['slab_demo']
        ]

        for key, value in zip(
            ('slab_sa','slab_ba','slab_sb','slab_bb'),
            (*first, *second)
        ):

            st.session_state[key] = value

        st.session_state.pop(
            'slab_result',
            None
        )

    if 'slab_demo' not in st.session_state:

        st.session_state['slab_demo'] = (
            'Similar spam campaigns'
        )

    if any(
        k not in st.session_state
        for k in (
            'slab_sa',
            'slab_ba',
            'slab_sb',
            'slab_bb'
        )
    ):

        load_pair()

    # ==========================================
    # EMAIL INPUT
    # ==========================================

    st.subheader('Compare two emails')

    a,b = st.columns(2)

    with a:

        st.selectbox(
            'Load a built-in example',
            list(pairs),
            key='slab_demo',
            on_change=load_pair
        )

    with b:

        rep = rep_select(
            'slab_rep',
            index=1
        )

    a,b = st.columns(2)

    # EMAIL A

    with a:

        with st.container(border=True):

            html('''
            <div class="slab-email">
                <span style="background:#2458d3">A</span>
                Email A
            </div>
            ''')

            sa = st.text_input(
                'Subject',
                key='slab_sa',
                max_chars=1000
            )

            ba = st.text_area(
                'Email content',
                key='slab_ba',
                height=155,
                max_chars=20000
            )

    # EMAIL B

    with b:

        with st.container(border=True):

            html('''
            <div class="slab-email">
                <span style="background:#087d83">B</span>
                Email B
            </div>
            ''')

            sb = st.text_input(
                'Subject',
                key='slab_sb',
                max_chars=1000
            )

            bb = st.text_area(
                'Email content',
                key='slab_bb',
                height=155,
                max_chars=20000
            )

    # ==========================================
    # SIMILARITY CALCULATION
    # ==========================================

    signature = (
        sa,
        ba,
        sb,
        bb,
        rep
    )

    if st.button(
        'Compare emails',
        type='primary',
        key='slab_go',
        use_container_width=True
    ):

        st.session_state.pop(
            'slab_result',
            None
        )

        if not (
            (sa.strip() or ba.strip())
            and
            (sb.strip() or bb.strip())
        ):

            st.warning(
                'Enter content in both emails.'
            )

            return

        try:

            ta = preprocess(sa, ba)

            tb = preprocess(sb, bb)

            vec, x, sim, valid = pairwise(
                [ta[rep], tb[rep]],
                rep
            )

        except (FileNotFoundError, LookupError) as exc:

            st.error(str(exc))

            return

        rows = []

        score = None

        if (
            valid[0]
            and valid[1]
            and np.isfinite(sim[0,1])
        ):

            score = float(
                np.clip(sim[0,1], 0, 1)
            )

            shared = contributions(
                vec,
                x,
                0,
                1
            )

            for feature in shared.head(10)['Feature']:

                idx = vec.vocabulary_[feature]

                rows.append({

                    'Feature': str(feature),

                    'Email A': float(x[0,idx]),

                    'Email B': float(x[1,idx])

                })

        st.session_state['slab_result'] = {

            'signature': signature,

            'score': score,

            'rows': rows,

            'shared_count': (
                len(shared)
                if score is not None
                else 0
            )

        }

    result = st.session_state.get(
        'slab_result'
    )

    if result is None:

        return

    if result['signature'] != signature:

        st.caption(
            'Inputs changed. Click Compare emails '
            'to refresh the result.'
        )

        return

    # ==========================================
    # SIMILARITY RESULT
    # ==========================================

    score = result['score']

    st.subheader('Comparison result')

    if score is None:

        html('''
        <div class="slab-result">

            <div>

                <small>
                    COSINE SIMILARITY RESULT
                </small>

                <h2 style="color:#fbbf24">
                    N/A
                </h2>

                <p>
                    At least one email has no known TF-IDF features.
                </p>

            </div>

        </div>
        ''')

        st.caption(
            'Cosine similarity is undefined '
            'for a zero vector.'
        )

        return

    # ==========================================
    # DYNAMIC SIMILARITY GAUGE
    # ==========================================

    gauge = f'''<svg xmlns="http://www.w3.org/2000/svg"
        viewBox="0 0 220 130">

        <path d="M20 105A90 90 0 0 1 200 105"
              fill="none"
              stroke="#263852"
              stroke-width="12"
              stroke-linecap="round"/>

        <path d="M20 105A90 90 0 0 1 200 105"
              pathLength="100"
              fill="none"
              stroke="#60a5fa"
              stroke-width="12"
              stroke-linecap="round"
              stroke-dasharray="{score*100:.4f} 100"
              opacity="{1 if score>0 else 0}"/>

        <text x="20" y="126"
              fill="#a9bddb"
              font-size="12"
              text-anchor="middle">0</text>

        <text x="200" y="126"
              fill="#a9bddb"
              font-size="12"
              text-anchor="middle">1</text>

        <text x="110" y="91"
              fill="#ffffff"
              font-size="24"
              font-weight="bold"
              text-anchor="middle">{score:.3f}</text>

    </svg>'''

    gauge64 = base64.b64encode(
        gauge.encode()
    ).decode()

    html(f'''
    <div class="slab-result">

        <div>

            <small>
                COSINE SIMILARITY RESULT
            </small>

            <h2>
                {score:.4f}
            </h2>

            <p>
                Similarity score &middot; {escape(REPS[rep])}
            </p>

            <p>
                0 = no shared features &middot; 1 = same vector direction
            </p>

        </div>

        <img class="slab-gauge"
             src="data:image/svg+xml;base64,{gauge64}"
             alt="Cosine similarity gauge">

    </div>
    ''')

    st.caption(
        'Uses the saved corpus-fitted TF-IDF vectorizer. '
        'This score measures lexical similarity, '
        'not spam probability.'
    )

    # ==========================================
    # SHARED FEATURES
    # ==========================================

    rows = result['rows']

    with st.container(border=True):

        st.markdown('**Shared features**')

        if not rows:

            st.info(
                'No shared non-zero TF-IDF features.'
            )

            return

        html(
            '<div class="slab-chips">'
            +
            ''.join(
                f'<span class="slab-chip">'
                f'{escape(r["Feature"])}'
                f'</span>'
                for r in rows
            )
            +
            '</div>'
        )

        st.caption(
            f'Showing {len(rows)} of '
            f'{result["shared_count"]} shared features, '
            'ranked by their contribution to cosine similarity.'
        )

        # ==========================================
        # TF-IDF WEIGHT COMPARISON
        # ==========================================

        st.markdown(
            '**TF-IDF weight comparison**'
        )

        df = pd.DataFrame(rows).iloc[::-1]

        fig = go.Figure()

        for label,color in [

            ('Email A','#2458d3'),

            ('Email B','#087d83')

        ]:

            fig.add_trace(

                go.Bar(

                    name=label,

                    x=df[label],

                    y=df['Feature'],

                    orientation='h',

                    marker_color=color,

                    hovertemplate=(
                        '%{y}<br>'
                        'TF-IDF: %{x:.4f}'
                        '<extra>%{fullData.name}</extra>'
                    )

                )

            )

        fig.update_layout(

            template='plotly_white',

            barmode='group',

            height=max(
                220,
                len(df)*42+125
            ),

            margin=dict(
                l=10,
                r=20,
                t=75,
                b=10
            ),

            paper_bgcolor='rgba(0,0,0,0)',

            plot_bgcolor='white',

            font=dict(
                family='Arial',
                color='#14243d',
                size=12
            ),

            legend=dict(
                orientation='h',
                y=1.08,
                yanchor="bottom",
                x=0
            ),

            bargap=.3

        )

        fig.update_xaxes(

            title='TF-IDF weight',

            rangemode='tozero'

        )

        fig.update_yaxes(

            title=None,

            automargin=True,

            categoryorder='array',

            categoryarray=df['Feature'].tolist()

        )

        st.plotly_chart(

            fig,

            use_container_width=True,

            key='slab_weights',

            config={

                'displayModeBar':False,

                'displaylogo':False,

                'responsive':True

            }

        )


def _research_design(page):
    import base64
    from html import escape
    from itertools import count
    import math

    def html(s):
        st.markdown(
            ''.join(x.strip() for x in s.splitlines()),
            unsafe_allow_html=True
        )

    # ==========================================
    # DESIGN SYSTEM
    # ==========================================

    html('''<style>

    .rd-hero {
        background:radial-gradient(
            ellipse at 90% 15%,
            #193663,
            #0d192e 48%,
            #080f20 85%
        );
        border-radius:22px;
        padding:30px 34px;
        display:flex;
        align-items:center;
        gap:24px;
        color:white;
        margin-bottom:12px;
        overflow:hidden;
    }

    .rd-copy {
        flex:1;
        min-width:0;
    }

    .rd-hero img {
        width:27%;
        max-width:230px;
        min-width:100px;
    }

    .rd-kicker {
        font-size:11px;
        letter-spacing:2px;
        color:#93c5fd;
        font-weight:700;
    }

    .rd-hero h1 {
        color:white;
        font-size:clamp(28px,3.4vw,48px);
        line-height:1.1;
        letter-spacing:-1.5px;
        margin:14px 0;
    }

    .rd-hero h1 span {
        color:#60a5fa;
    }

    .rd-hero p {
        color:#b7c8e2;
        font-size:15px;
        line-height:1.6;
    }

    .rd-tags {
        display:flex;
        flex-wrap:wrap;
        gap:7px;
    }

    .rd-tags span {
        background:#15243b;
        border:1px solid #344a69;
        border-radius:7px;
        padding:5px 10px;
        color:#c7d9f3;
        font-size:12px;
    }

    .rd-kpi {
        background:white;
        border:1px solid #e0e7f1;
        border-radius:14px;
        padding:15px 16px;
        min-height:145px;
        box-shadow:0 3px 12px #14243d0b;
        color:#14243d;
        overflow-wrap:anywhere;
    }

    .rd-kpi-head {
        display:flex;
        align-items:center;
        gap:8px;
        font-size:12px;
        color:#475569;
        font-weight:600;
    }

    .rd-icon {
        display:grid;
        place-items:center;
        width:30px;
        height:30px;
        background:#edf3ff;
        border-radius:8px;
        flex-shrink:0;
    }

    .rd-kpi b {
        display:block;
        font-size:clamp(20px,2.3vw,30px);
        line-height:1.25;
        margin:9px 0 5px;
        letter-spacing:-.7px;
        font-variant-numeric:tabular-nums;
    }

    .rd-kpi small {
        display:block;
        color:#64748b;
        font-size:11px;
        line-height:1.4;
    }

    .rd-panel {
        background:#14243d;
        border-left:4px solid #60a5fa;
        border-radius:15px;
        padding:20px 23px;
        margin:8px 0;
        color:white;
    }

    .rd-panel small {
        color:#93c5fd;
        font-size:11px;
        font-weight:700;
        letter-spacing:1px;
    }

    .rd-panel h3 {
        color:white;
        font-size:25px;
        margin:7px 0;
        overflow-wrap:anywhere;
    }

    .rd-panel p {
        color:#b7c8e2;
        font-size:13px;
        margin:0;
    }

    .rd-chips {
        display:flex;
        flex-wrap:wrap;
        gap:7px;
        margin:8px 0 14px;
    }

    .rd-chips span {
        background:#edf3ff;
        color:#2458d3;
        border:1px solid #dbe5f8;
        border-radius:8px;
        padding:6px 10px;
        font-size:12px;
        font-weight:600;
        overflow-wrap:anywhere;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap:6px!important;
        flex-wrap:wrap;
        background:white;
        border:1px solid #e0e7f1;
        border-radius:12px;
        padding:6px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius:8px;
        padding:9px 12px;
        min-height:42px;
        color:#475569;
        font-weight:600;
    }

    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background:#14243d;
        color:white;
    }

    .stTabs [data-baseweb="tab"][aria-selected="true"] p {
        color:white;
    }

    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display:none;
    }

    @media(max-width:700px) {
        .rd-hero{padding:22px}
        .rd-kpi{padding:12px}
        .rd-kpi b{font-size:21px}
    }

    @media(max-width:480px) {
        .rd-hero img{display:none}
    }

    </style>''')

    # ==========================================
    # ANIMATED HERO
    # ==========================================

    def hero(num, title, desc):

        html('''<style>

        .rd-hero .rd-copy h1 .rd-title-first {
            color:#ffffff!important;
        }

        .rd-hero .rd-copy h1 .rd-title-second {
            color:#60a5fa!important;
        }

        .rd-visual {
            position:relative;
            flex:0 0 27%;
            max-width:245px;
            min-width:130px;
            aspect-ratio:1;
            overflow:hidden;
            border-radius:16px;
            background-image:
                linear-gradient(#334a6930 1px,transparent 1px),
                linear-gradient(90deg,#334a6930 1px,transparent 1px);
            background-size:24px 24px;
        }

        .rd-orbit {
            position:absolute;
            border-radius:50%;
            transform:translate(-50%,-50%);
            border:1px dashed;
            animation:rd-breathe 3s ease-in-out infinite;
        }

        .rd-point {
            position:absolute;
            border-radius:50%;
            transform:translate(-50%,-50%);
        }

        .rd-perf-bar {
            position:absolute;
            bottom:19%;
            width:12%;
            border-radius:5px 5px 0 0;
            background:linear-gradient(
                180deg,#93c5fd,#2458d3
            );
            animation:rd-breathe 3s ease-in-out infinite;
        }

        .rd-art-label {
            position:absolute;
            bottom:3%;
            left:0;
            width:100%;
            text-align:center;
            color:#93c5fd;
            font-size:9px;
            letter-spacing:1.5px;
            font-weight:700;
        }

        .rd-icon {
            color:#2458d3!important;
            font-size:19px!important;
            font-weight:700!important;
            line-height:1!important;
        }

        @keyframes rd-breathe {
            0%,100% {opacity:1}
            50% {opacity:.55}
        }

        @media(max-width:480px) {
            .rd-visual {display:none}
        }

        @media(prefers-reduced-motion:reduce) {
            .rd-orbit,.rd-perf-bar {
                animation:none;
            }
        }

        </style>''')

        parts=[]

        if page == "explorer":

            first="Beyond individual emails."
            second="Discover the patterns."
            kicker="PATTERN INTELLIGENCE"

            desc=(
                "Explore recurring spam themes "
                "and their shared textual features."
            )

            tags=[
                "K-Means",
                "Pattern Discovery",
                "Unsupervised Learning"
            ]

            groups=[
                (25,25,18,"#60a5fa"),
                (73,28,16,"#2dd4bf"),
                (42,72,20,"#a78bfa"),
                (82,72,11,"#fbbf24")
            ]

            for j,(x,y,r,c) in enumerate(groups):

                parts.append(f'''
                <div class="rd-orbit" style="
                    left:{x}%;
                    top:{y}%;
                    width:{r*2}%;
                    height:{r*2}%;
                    border-color:{c};
                    background:{c}12;
                    animation-delay:{j*.4}s">
                </div>
                ''')

                for i in range(20):

                    a=i*2.399
                    d=(r-2)*math.sqrt(i/20)

                    px_=x+math.cos(a)*d
                    py_=y+math.sin(a)*d

                    parts.append(f'''
                    <div class="rd-point" style="
                        left:{px_:.2f}%;
                        top:{py_:.2f}%;
                        width:5px;
                        height:5px;
                        background:{c};
                        opacity:.8">
                    </div>
                    ''')

                parts.append(f'''
                <div class="rd-point" style="
                    left:{x}%;
                    top:{y}%;
                    width:12px;
                    height:12px;
                    background:{c};
                    box-shadow:0 0 15px {c}">
                </div>
                ''')

            label="PATTERN DISCOVERY"

        else:

            first="Built on data."
            second="Measured by results."
            kicker="PERFORMANCE INTELLIGENCE"

            desc=(
                "Compare text representations and "
                "explore the recorded evaluation results."
            )

            tags=[
                "Model Evaluation",
                "Classification",
                "Research Insights"
            ]

            for i,h in enumerate([25,38,52,66]):

                parts.append(f'''
                <div class="rd-perf-bar" style="
                    left:{12+i*21}%;
                    height:{h}%;
                    animation-delay:{i*.35}s">
                </div>
                ''')

                parts.append(f'''
                <div class="rd-point" style="
                    left:{18+i*21}%;
                    top:{81-h-5}%;
                    width:9px;
                    height:9px;
                    background:#2dd4bf;
                    box-shadow:0 0 12px #2dd4bf">
                </div>
                ''')

            label="MODEL EVALUATION"

        visual="".join(parts)

        tags_html="".join(
            f"<span>{escape(t)}</span>"
            for t in tags
        )

        html(f'''
        <div class="rd-hero">

            <div class="rd-copy">

                <div class="rd-kicker">
                    SPAMLENS / {kicker}
                </div>

                <h1>
                    <span class="rd-title-first">
                        {first}
                    </span><br>
                    <span class="rd-title-second">
                        {second}
                    </span>
                </h1>

                <p>{escape(desc)}</p>

                <div class="rd-tags">
                    {tags_html}
                </div>

            </div>

            <div class="rd-visual">

                {visual}

                <div class="rd-art-label">
                    {label}
                </div>

            </div>

        </div>
        ''')

    # ==========================================
    # PREMIUM KPI CARDS
    # ==========================================

    def metrics(items):

        def choose_icon(label, i):

            s=str(label).lower()

            if "email" in s:
                return "&#9993;"

            if "cluster" in s:
                return "&#9673;"

            if "accuracy" in s:
                return "&#9678;"

            if "rank" in s or "position" in s:
                return "&#9733;"

            if "time" in s:
                return "&#9201;"

            if "false" in s:
                return "&#33;"

            if "true" in s or "agreement" in s:
                return "&#10003;"

            if "silhouette" in s:
                return "&#9670;"

            return [
                "&#8599;",
                "&#9638;",
                "&#9673;",
                "&#10003;"
            ][i%4]

        for i,(col,(label,value,note)) in enumerate(
            zip(st.columns(len(items)),items)
        ):

            with col:

                icon=choose_icon(label,i)

                html(f'''
                <div class="rd-kpi">

                    <div class="rd-kpi-head">

                        <span class="rd-icon">
                            {icon}
                        </span>

                        {escape(str(label))}

                    </div>

                    <b>{escape(str(value))}</b>

                    <small>{escape(str(note))}</small>

                </div>
                ''')

    # ==========================================
    # HIGHLIGHT PANELS
    # ==========================================

    def panel(label,title,desc=''):

        html(f'''
        <div class="rd-panel">

            <small>{escape(str(label))}</small>

            <h3>{escape(str(title))}</h3>

            <p>{escape(str(desc))}</p>

        </div>
        ''')

    def chips(values):

        html(
            '<div class="rd-chips">'
            +
            ''.join(
                f'<span>{escape(str(v))}</span>'
                for v in values
            )
            +
            '</div>'
        )

    # ==========================================
    # CHART DESIGN
    # ==========================================

    ids=count(1)

    colors={
        'clean':'#2458d3',
        'stemmed':'#087d83',
        'lemmatized':'#8b5cf6'
    }

    colors.update({
        REPS[k]:v
        for k,v in list(colors.items())
    })

    colors.update({
        'spam':'#c94351',
        'ham':'#087d83',
        'Spam':'#c94351',
        'Ham':'#087d83'
    })

    def showfig(fig):

        is_map=any(
            t.type=='scattergl'
            for t in fig.data
        )

        legend=(
            fig.layout.showlegend is not False
            and any(
                t.showlegend is not False
                and bool(t.name)
                for t in fig.data
            )
        )

        height=fig.layout.height or 350

        for t in fig.data:

            if (
                t.type=='bar'
                and t.orientation=='h'
                and t.y is not None
            ):

                height=max(
                    height,
                    100+30*len(t.y)
                )

            if not is_map and t.name in colors:

                if t.type=='bar':

                    t.update(
                        marker_color=colors[t.name]
                    )

                if t.type=='scatter':

                    t.update(
                        line_color=colors[t.name],
                        marker_color=colors[t.name]
                    )

        if any(
            t.type=='heatmap'
            for t in fig.data
        ):

            height=max(height,380)

        fig.update_layout(

            template='plotly_white',

            font=dict(
                family='Arial',
                color='#14243d',
                size=12
            ),

            paper_bgcolor='rgba(0,0,0,0)',

            plot_bgcolor='white',

            height=height+(
                65
                if legend and not is_map
                else 0
            ),

            margin=dict(
                l=24,
                r=110 if is_map else 32,
                t=80 if legend and not is_map else 38,
                b=55
            ),

            legend_title_text='',

            hoverlabel=dict(
                bgcolor='white',
                font_color='#14243d'
            ),

            bargap=.28

        )

        if is_map:

            fig.update_layout(

                legend=dict(
                    orientation='v',
                    x=1.02,
                    xanchor='left',
                    y=1,
                    yanchor='top',
                    font=dict(size=10)
                )

            )

        else:

            fig.update_layout(

                legend=dict(
                    orientation='h',
                    x=0,
                    xanchor='left',
                    y=1.04,
                    yanchor='bottom'
                )

            )

        fig.update_xaxes(
            automargin=True,
            gridcolor='#e9eef5'
        )

        fig.update_yaxes(
            automargin=True,
            gridcolor='#e9eef5'
        )

        st.plotly_chart(

            fig,

            use_container_width=True,

            key=f'rd_{page}_{next(ids)}',

            config={
                'displaylogo':False,
                'responsive':True,
                'displayModeBar':'hover'
            }

        )

    # ==========================================
    # PATTERN MATCHING REPORT
    # ==========================================

    def match_report(trace):

        st.caption(
            'Full-dataset lemmatized TF-IDF and K-Means; '
            'independent of the classifier representation.'
        )

        res=patterns(trace['lemmatized'])

        if res is None:

            st.warning(
                'No informative overlap with the spam centroids.'
            )

            return

        df,km_id=res

        df=df.copy().sort_values(
            'Cosine similarity',
            ascending=False
        )

        df['Pattern']=[
            cluster_name(c,'lemmatized')
            for c in df.Cluster
        ]

        top=df.iloc[0]

        panel(
            f'TOP COSINE MATCH / CLUSTER {int(top.Cluster)}',
            top.Pattern,
            f'Cosine similarity: {top["Cosine similarity"]:.4f}'
        )

        showfig(
            px.bar(
                df.iloc[::-1],
                x='Cosine similarity',
                y='Pattern',
                orientation='h',
                color_discrete_sequence=[TEAL],
                range_x=[0,1],
                hover_data=['Cluster']
            )
        )

        with st.expander(
            'Technical details and exact scores'
        ):

            st.dataframe(
                df,
                hide_index=True,
                use_container_width=True
            )

            st.info(
                f'Standard K-Means Euclidean assignment: '
                f'Cluster {km_id}. Cosine ranking and '
                'Euclidean assignment may differ because '
                'centroids are not normalized.'
            )

        st.caption(
            'An exploratory match, not a verified '
            'subtype or phishing diagnosis.'
        )

    return hero,metrics,showfig,panel,chips,match_report

def explorer():
    hero,metrics,showfig,panel,chips,show_patterns=_research_design("explorer")

    cluster_palette=[
        "#2563EB","#DC2626","#059669",
        "#9333EA","#EA580C","#0891B2",
        "#DB2777","#65A30D","#4F46E5",
        "#CA8A04","#0F766E","#7C3AED",
        "#BE123C","#0284C7","#A16207",
        "#15803D","#C026D3","#C2410C",
        "#475569","#0369A1","#B91C1C",
        "#84CC16","#0D9488","#F59E0B",
        "#6366F1","#EC4899","#16A34A",
        "#A855F7","#14B8A6","#F97316"
    ]

    def cluster_color(value):

        import re

        match=re.search(r"[0-9]+",str(value))

        idx=(
            int(match.group())
            if match
            else sum(ord(c) for c in str(value))
        )

        return cluster_palette[
            idx%len(cluster_palette)
        ]

    hero('05 / Unsupervised discovery','Spam Pattern Explorer','Explore the actual 17,120 known spam emails and the 30 discovered groups across all three representations.')
    rep="lemmatized"; d=read_csv('cluster_details.csv'); d=d[d.representation==rep].copy(); d['Name']=[cluster_name(c,rep) for c in d.cluster]; points=read_csv('cluster_map.csv'); points=points[points.representation==rep].copy(); points['Cluster']=points.cluster.astype(str); points['Pattern']=points.cluster.map({str(c):n for c,n in zip(d.cluster,d.Name)})
    metrics([('Spam emails',f'{int(d["size"].sum()):,}','Known spam corpus'),('Clusters',len(d),'K-Means'),('Largest cluster',f'{d["size"].max()/d["size"].sum():.1%}','Share of known spam')]);
    tab1,tab2=st.tabs(['Explore existing clusters','Match a new email'])
    with tab1:
        chosen=st.selectbox('Select cluster',d.cluster.tolist(),format_func=lambda c:f'{c:02d} · {cluster_name(c,rep)}',key='exp_cluster'); isolate=st.checkbox('Show selected cluster only',key='exp_iso'); p=points[points.Cluster==str(chosen)] if isolate else points
        f=px.scatter(p,x='SVD 1',y='SVD 2',color='Cluster',hover_data={'Pattern':True,'Cluster':True,'SVD 1':':.4f','SVD 2':':.4f'},render_mode='webgl',opacity=.55,color_discrete_sequence=px.colors.qualitative.Alphabet); f.update_layout(height=560)
        for tr in f.data:
            active=str(tr.name)==str(chosen)
            tr.update(
                marker=dict(
                    size=6 if active else 4,
                    color=cluster_color(tr.name)
                ),
                opacity=.95 if active else .75
            )
        showfig(f)
        variance=sum(meta()['representations'][rep]['svd_variance']); st.caption(f'Actual 2D Truncated SVD projection, {variance:.2%} explained variance. Overlap on this plot is not a complete description of 10,000-dimensional clustering.')
        row=d[d.cluster==chosen].iloc[0]; panel(f'SELECTED PATTERN / CLUSTER {chosen:02d}',row.Name,REPS[rep]); metrics([('Emails',int(row['size']),'Cluster membership'),('Cohesion',f'{row.cohesion:.3f}','Average cosine to own centroid'),('Top-five coverage',f'{row.coverage:.1f}%','Contains at least one top-five feature')]); st.caption('Top-word coverage is not subtype precision.')
        terms=read_csv('cluster_terms.csv'); terms=terms[(terms.representation==rep)&(terms.cluster==chosen)]; st.markdown('**Dominant features**'); chips(terms.sort_values('weight',ascending=False).term.head(10)); showfig(px.bar(terms.sort_values('weight'),x='weight',y='term',orientation='h',color_discrete_sequence=[BLUE],labels={'weight':'Centroid feature weight','term':'Top term'}));
        if rep=='lemmatized':
            ss=scores(); v=ss[ss.cluster==chosen].iloc[0]; pass; pass
            if chosen==27: st.warning('Mixed residual cluster: no coherent specific theme. Annotated zero under the defined rubric.')
        else: st.caption('Theme annotations exist only for the lemmatized clustering; cluster IDs are not interchangeable.')
        st.subheader('Cluster distribution')
        dist=d.sort_values('size',ascending=False).copy(); dist['Cluster']=dist.cluster.astype(str)
        f=px.bar(dist,x='Cluster',y='size',hover_data=['Name','cohesion','coverage'],labels={'size':'Emails'})
        f.update_traces(marker_color=[cluster_color(c) for c in dist.cluster])
        f.update_xaxes(type='category',categoryorder='array',categoryarray=dist.Cluster.tolist())
        showfig(f)
        with st.expander('Full cluster statistics'):
            st.dataframe(d[['cluster','Name','size','cohesion','coverage','outside_coverage','top_terms']],hide_index=True,use_container_width=True)
    with tab2:
        s,b=load_demo_form('pattern');
        if st.button('Find closest patterns',type='primary',key='pattern_go'):
            if s.strip() or b.strip(): st.session_state['pattern_trace']=preprocess(s,b)
            else: st.warning('Enter an email or select an example.')
        if 'pattern_trace' in st.session_state: show_patterns(st.session_state['pattern_trace'])

METRICS={'knn_accuracy':('Accuracy','Fraction of correctly classified test records.',True,100),'knn_precision':('Spam precision','Among spam predictions, fraction truly spam.',True,100),'knn_recall':('Spam recall','Among actual spam, fraction detected.',True,100),'knn_f1':('Spam F1','Harmonic mean of precision and recall.',True,100),'silhouette':('Silhouette','Higher is better; near zero indicates overlap. Evaluation uses 4,000 sampled spam points.',True,1),'davies_bouldin':('Davies–Bouldin','Lower is better; computed in 100-component SVD space.',False,1),'calinski_harabasz':('Calinski–Harabasz','Higher is better; ratio of between-cluster and within-cluster dispersion in SVD space.',True,1),'balance':('Normalized entropy balance','Higher means more even cluster sizes, not necessarily better topics.',True,1),'ratio (cohesion / separation)':('Cohesion / centroid similarity','Own-centroid similarity divided by mean cross-centroid cosine similarity.',True,1),'size-weighted precision %':('Weighted top-word coverage','Descriptive share matching at least one top-five term; not ground-truth precision.',True,1),'vocab_size_before_tfidf':('Vocabulary size','Lower means fewer distinct preprocessed words, not inherently better performance.',False,1)}

def perf():
    hero,metrics,showfig,panel,chips,_=_research_design("performance")
    hero('06 / Evidence & evaluation','Model Performance','Every major result from the notebooks, with interactive charts, definitions and interpretation for the discussion.')
    ev=read_csv('evaluation_summary.csv'); m=meta(); best=ev.loc[ev.knn_accuracy.idxmax()]; sc=scores(); sa=sc.correct.sum()/sc.checked.sum(); wa=np.average(sc.correct/sc.checked,weights=sc.cluster_size)
    metrics([('Best observed accuracy',f'{best.knn_accuracy:.2%}','Stemming; duplicate overlap remains'),('Best F1',f'{ev.knn_f1.max():.2%}','Spam class'),('Best silhouette',f'{ev.silhouette.max():.4f}','Weak absolute separation'),('Weighted theme agreement',f'{wa:.2%}','AI-assisted estimate')]);
    tabs=st.tabs(['Model comparison','Data & preprocessing','Similarity','Classification','KNN tuning','Clustering','K-Means tuning','Theme evaluation','Limitations & figures'])
    with tabs[0]:
        k=st.selectbox('Select metric',list(METRICS),format_func=lambda k:METRICS[k][0]); name,description,high,scale=METRICS[k]; p=ev[['representation',k]].copy(); p['Value']=p[k]*scale; p['Representation']=p.representation.map(REPS); f=px.bar(p,x='Representation',y='Value',color='Representation',text_auto='.4g',color_discrete_sequence=COLORS); f.update_yaxes(rangemode='tozero'); showfig(f); st.write(description); idx=p.Value.idxmax() if high else p.Value.idxmin(); panel(f"{'HIGHEST' if high else 'LOWEST'} OBSERVED / {name}",p.loc[idx,'Representation'],f"Recorded value: {p.loc[idx,'Value']:.5g}")
        st.dataframe(ev,hide_index=True,use_container_width=True); high_keys=['silhouette','calinski_harabasz','balance','ratio (cohesion / separation)','size-weighted precision %','knn_f1']; ranks=ev.set_index('representation')[high_keys].rank(ascending=False,method='min'); ranks['davies_bouldin']=ev.set_index('representation').davies_bouldin.rank(ascending=True,method='min'); ranks['Average rank']=ranks.mean(axis=1); st.subheader('Equal-weight research ranking')
        ordered=ranks.sort_values('Average rank')
        metrics([(f'Position {i+1}',REPS.get(r,r),f'Average rank: {v:.2f}') for i,(r,v) in enumerate(ordered['Average rank'].items())])
        with st.expander('Detailed metric ranks'):
            st.dataframe(ordered,use_container_width=True)
        st.caption('Rank depends on selected metrics and equal weighting; it is not proof of statistical superiority.')
    with tabs[1]:
        st.dataframe(read_csv('length_summary.csv'),hide_index=True,use_container_width=True); showfig(px.bar(read_csv('word_histogram.csv'),x='Words',y='Count',color='Class',barmode='overlay',opacity=.6)); v=ev[['representation','vocab_size_before_tfidf']].copy(); v['Reduction %']=100*(1-v.vocab_size_before_tfidf/v.vocab_size_before_tfidf.iloc[0]); showfig(px.bar(v,x='representation',y='vocab_size_before_tfidf',color='representation',text_auto=True,color_discrete_sequence=COLORS)); st.dataframe(v,hide_index=True,use_container_width=True); st.subheader('TF-IDF matrix statistics'); s=pd.DataFrame(m['representations']).T.drop(columns=['svd_variance']); st.dataframe(s,use_container_width=True); st.caption('Full-corpus matrices are used only for exploratory similarity and clustering. Separate train-fitted TF-IDF pipelines are used for classification.')
    with tabs[2]:
        s=read_csv('similarity_statistics.csv'); metric=st.selectbox('Pair statistic',['mean','median','std','95th_percentile','max']); showfig(px.bar(s,x='representation',y=metric,color='pair_type',barmode='group',color_discrete_sequence=COLORS)); st.dataframe(s,hide_index=True,use_container_width=True); n=read_csv('similarity_nearest_neighbour.csv'); showfig(px.bar(n,x='representation',y='mean_nearest_neighbour_sim',color='class',barmode='group')); st.dataframe(n,hide_index=True,use_container_width=True); st.caption('Average within-class similarity exceeds cross-class similarity; ham emails have higher mean pair similarity. High nearest-neighbor overlap among spam may reflect repeated campaigns.'); figure_file('similarity_heatmap.png','Recorded notebook sample heatmap')
    with tabs[3]:
        rep=rep_select('perf_clf'); r=ev[ev.representation==rep].iloc[0]; metrics([(METRICS[x][0],f'{r[x]:.2%}',METRICS[x][1]) for x in ['knn_accuracy','knn_precision','knn_recall','knn_f1']]); cm=np.array(m['confusion_matrices'][rep]); showfig(px.imshow(cm,x=['Ham','Spam'],y=['Ham','Spam'],text_auto=True,color_continuous_scale='Blues',labels={'x':'Predicted label','y':'Actual label','color':'Emails'})); tn,fp,fn,tp=cm.ravel(); metrics([('True negatives',f'{tn:,}','Ham correctly classified'),('False positives',f'{fp:,}','Ham predicted as spam'),('False negatives',f'{fn:,}','Spam predicted as ham'),('True positives',f'{tp:,}','Spam correctly classified')]); st.latex(r'Accuracy=\frac{TP+TN}{TP+TN+FP+FN}'); st.latex(r'Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN}'); st.latex(r'F1=\frac{2PR}{P+R}'); st.caption('False positives may hide legitimate email; false negatives may allow harmful spam. Test results come from saved notebook confusion matrices.'); p=ev.melt(id_vars='representation',value_vars=['knn_accuracy','knn_precision','knn_recall','knn_f1'],var_name='Metric',value_name='Score'); p.Score*=100; showfig(px.bar(p,x='Metric',y='Score',color='representation',barmode='group',range_y=[0,100],color_discrete_sequence=COLORS))
    with tabs[4]:
        v=read_csv('knn_validation_k_selection.csv'); chosen=st.select_slider('Number of neighbors',options=v.k.tolist(),value=5); r=v[v.k==chosen].iloc[0]; metrics([('Validation accuracy',f'{r.accuracy:.2%}','Inner validation only'),('Validation F1',f'{r.f1:.2%}','Selection metric')]); long=v.melt('k',var_name='Metric',value_name='Score'); f=px.line(long,x='k',y='Score',color='Metric',markers=True,color_discrete_sequence=[BLUE,TEAL]); f.add_vline(x=chosen,line_dash='dot',line_color='#64748b'); showfig(f); st.dataframe(v,hide_index=True,use_container_width=True); st.caption('K=5 selected on lemmatized validation F1; reused across representations. No retraining occurs when moving the slider.'); showfig(px.bar(pd.DataFrame({'Split':['Inner training','Validation','Test'],'Emails':[21545,5387,6733]}),x='Split',y='Emails',color='Split',color_discrete_sequence=COLORS))
    with tabs[5]:
        k=st.selectbox('Clustering metric',['silhouette','davies_bouldin','calinski_harabasz','balance','ratio (cohesion / separation)'],format_func=lambda k:METRICS[k][0]); showfig(px.bar(ev,x='representation',y=k,color='representation',color_discrete_sequence=COLORS,text_auto='.4g')); st.write(METRICS[k][1]); st.dataframe(read_csv('clustering_metrics.csv'),hide_index=True,use_container_width=True); st.caption('Clustering notebook silhouette uses 3,000 sampled points; evaluation notebook uses 4,000. Scores can differ slightly.'); st.subheader('Cross-representation agreement'); st.dataframe(read_csv('cluster_agreement.csv'),hide_index=True,use_container_width=True); st.caption('ARI and NMI compare cluster assignments, not accuracy against subtype labels.');
    with tabs[6]:
        k=read_csv('k_selection_results.csv'); selected=st.select_slider('Explore number of clusters',options=sorted(k.k.unique()),value=30); a=k[k.k==selected]; metrics([('Mean silhouette',f'{a.silhouette.mean():.4f}',f'Selected K = {selected}')]); st.dataframe(a,hide_index=True,use_container_width=True); f=px.line(k,x='k',y='silhouette',color='representation',markers=True,color_discrete_sequence=COLORS); f.add_vline(x=selected,line_dash='dot',line_color='#64748b'); showfig(f); f=px.line(k,x='k',y='inertia',color='representation',markers=True,color_discrete_sequence=COLORS); f.add_vline(x=selected,line_dash='dot',line_color='#64748b'); showfig(f); st.info('K=30 had the highest mean silhouette among eligible tested values (K≥5). It lies at the upper search boundary; global optimality is not established.')
    with tabs[7]:
        metrics([('Reviewed emails',int(sc.checked.sum()),'10 per cluster'),('Matching theme',int(sc.correct.sum()),'AI-assisted labels'),('Sample agreement',f'{sa:.2%}','Unweighted across sampled emails'),('Weighted estimate',f'{wa:.2%}','Weighted by actual cluster sizes')]); s=sc.copy(); s['Cluster']=s.cluster.astype(str); showfig(px.bar(s,x='Cluster',y='agreement_%',color='cluster_size',hover_data=['cluster_name','checked','correct'],color_continuous_scale='Blues',range_y=[0,100])); st.dataframe(sc,hide_index=True,use_container_width=True); st.caption('AI-assisted content, format and language annotation, not independent human review. The heterogeneous residual cluster was assigned zero by the rubric. Large clusters have greater influence on the weighted estimate.'); showfig(px.bar(ev,x='representation',y='size-weighted precision %',color='representation',color_discrete_sequence=COLORS,range_y=[0,100])); st.caption('Top-word coverage is separate from thematic review and is not classification precision.')
    with tabs[8]:
        st.markdown('**Important scientific limitations**'); st.write('TF-IDF data leakage was corrected, and K is selected on validation. However, identical texts remain in random train/test partitions. KNN is especially sensitive to this overlap.'); dup=pd.DataFrame(m['duplicate_overlap'].items(),columns=['Representation','Test rows also in training']); dup['Share of test (%)']=100*dup.iloc[:,1]/m['test']; st.dataframe(dup,hide_index=True,use_container_width=True); st.write('Other limitations: historical Enron corpus, weak silhouette, no subtype ground truth, AI-assisted rather than independently human-verified annotation, sparse lexical features, and brute-force inference cost.'); st.markdown('**Future work:** duplicate-aware group splits, human validation, baseline classifiers, newer corpora and semantic representations.'); st.subheader('Original notebook figure library'); files=sorted((ASSETS/'figures').glob('*.png')); selected=st.selectbox('Open original figure',[x.name for x in files]); figure_file(selected,'Source: saved project notebook output'); st.download_button('Download evaluation summary',ev.to_csv(index=False),'evaluation_summary.csv','text/csv')


import base64
import sklearn

PAGES = {
    "Overview": overview,
    "Spam Detection": detection,
    "Inbox Analysis": inbox,
    "Similarity Lab": similarity,
    "Pattern Explorer": explorer,
    "Model Performance": perf,
}

# Custom SpamLens vector logo

logo_svg = """
<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 64 64">

    <defs>
        <linearGradient id="g"
            x1="0%" y1="0%"
            x2="100%" y2="100%">

            <stop offset="0%" stop-color="#14243D"/>
            <stop offset="100%" stop-color="#2458D3"/>

        </linearGradient>
    </defs>

    <rect width="64" height="64"
          rx="17" fill="url(#g)"/>

    <rect x="11" y="17"
          width="35" height="25"
          rx="5" fill="none"
          stroke="white"
          stroke-width="2.6"/>

    <path d="M13 20L28 31L44 20"
          fill="none"
          stroke="white"
          stroke-width="2.6"
          stroke-linejoin="round"
          stroke-linecap="round"/>

    <circle cx="43" cy="41" r="10"
            fill="#2458D3"
            stroke="white"
            stroke-width="3"/>

    <path d="M50 48L55 53"
          stroke="white"
          stroke-width="3.5"
          stroke-linecap="round"/>

</svg>
"""

logo_b64 = base64.b64encode(
    logo_svg.encode()
).decode()


# Sidebar styling

st.markdown("""
<style>

[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebarContent"] {
    background: #FFFFFF;
}

/* Brand identity */

.sl-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 0 24px;
}

.sl-brand img {
    width: 50px;
    height: 50px;
    flex-shrink: 0;
}

.sl-name {
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -1.4px;
    color: #14243D;
    line-height: 1.1;
}

.sl-name span {
    color: #2458D3;
}

.sl-subtitle {
    font-size: 10px;
    font-weight: 600;
    color: #64748B;
    letter-spacing: 1.1px;
    margin-top: 6px;
}

/* Navigation heading */

.sl-nav-label {
    border-top: 1px solid #E2E8F0;
    padding: 20px 12px 5px;
    color: #64748B;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.8px;
}

/* Navigation buttons */

[data-testid="stSidebar"] .stButton button {
    width: 100%;
    min-height: 47px;
    padding: 10px 18px;
    border-radius: 9px;
    justify-content: flex-start;
    text-align: left;
    position: relative;
    box-shadow: none;
    transition: background .18s ease,
                color .18s ease;
}

[data-testid="stSidebar"] .stButton button p {
    font-size: 14px;
    font-weight: 600;
    margin: 0;
    text-align: left;
}

[data-testid="stSidebar"] .stButton button
[data-testid="stMarkdownContainer"] {
    width: 100%;
    text-align: left;
}

/* Inactive pages */

[data-testid="stSidebar"] .stButton button[kind="secondary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
    background: transparent;
    color: #475569;
    border: 1px solid transparent;
}

/* Hover effect */

[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover,
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
    background: #F1F5F9;
    color: #2458D3;
}

/* Active page */

[data-testid="stSidebar"] .stButton button[kind="primary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: #EAF0FF !important;
    color: #2458D3 !important;
    border: 1px solid transparent !important;
}

/* Active page blue indicator */

[data-testid="stSidebar"] .stButton button[kind="primary"]::before,
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]::before {
    content: "";
    position: absolute;
    left: 0;
    top: 10px;
    bottom: 10px;
    width: 4px;
    border-radius: 4px;
    background: #2458D3;
}

/* Active page arrow */

[data-testid="stSidebar"] .stButton button[kind="primary"]::after,
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]::after {
    content: "";
    position: absolute;
    right: 17px;
    width: 7px;
    height: 7px;
    border-top: 2px solid #2458D3;
    border-right: 2px solid #2458D3;
    transform: rotate(45deg);
}

</style>
""", unsafe_allow_html=True)


# Navigation state

if st.session_state.get("spamlens_active_page") not in PAGES:
    st.session_state.spamlens_active_page = "Overview"


def navigate_to(name):
    st.session_state.spamlens_active_page = name


# Sidebar layout


with st.sidebar:

    brand_html = (
        '<div class="sl-brand">'
        f'<img src="data:image/svg+xml;base64,{logo_b64}" '
        'alt="SpamLens logo">'
        '<div>'
        '<div class="sl-name">Spam<span>Lens</span></div>'
        '<div class="sl-subtitle">EMAIL INTELLIGENCE</div>'
        '</div>'
        '</div>'
        '<div class="sl-brand-divider"></div>'
    )

    st.markdown(
        brand_html,
        unsafe_allow_html=True
    )

    st.markdown("""
<style>
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E2E8F0 !important;
}

[data-testid="stSidebarContent"] {
    background: #FFFFFF !important;
}

[data-testid="stSidebarUserContent"] {
    padding-top: 1rem !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.35rem !important;
}

.sl-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 0 20px 0;
}

.sl-brand img {
    width: 48px;
    height: 48px;
    flex-shrink: 0;
    object-fit: contain;
}

.sl-name {
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #14243D;
    line-height: 1.1;
}

.sl-name span {
    color: #2458D3;
}

.sl-subtitle {
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 1px;
    color: #64748B;
    margin-top: 5px;
}

.sl-brand-divider {
    height: 1px;
    background: #E2E8F0;
    margin-bottom: 15px;
}

[data-testid="stSidebar"] .stButton {
    margin: 0 !important;
    padding: 0 !important;
}

[data-testid="stSidebar"] .stButton button {
    width: 100% !important;
    min-height: 45px !important;
    height: 45px !important;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    padding: 10px 18px !important;
    border-radius: 8px !important;
    position: relative !important;
    box-shadow: none !important;
}

[data-testid="stSidebar"] .stButton button > div {
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    width: 100% !important;
    text-align: left !important;
}

[data-testid="stSidebar"] .stButton button
[data-testid="stMarkdownContainer"] {
    width: 100% !important;
    text-align: left !important;
    display: block !important;
}

[data-testid="stSidebar"] .stButton button p {
    width: 100% !important;
    text-align: left !important;
    font-size: 14px !important;
    font-weight: 550 !important;
    margin: 0 !important;
}

[data-testid="stSidebar"] button[kind="secondary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #475569 !important;
}

[data-testid="stSidebar"] button[kind="secondary"]:hover,
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
    background: #F1F5F9 !important;
    color: #2458D3 !important;
}

[data-testid="stSidebar"] button[kind="primary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: #EAF0FF !important;
    color: #2458D3 !important;
    border: 1px solid transparent !important;
}

[data-testid="stSidebar"] button[kind="primary"] p,
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
    color: #2458D3 !important;
    font-weight: 700 !important;
}

[data-testid="stSidebar"] button[kind="primary"]::before,
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]::before {
    content: "";
    position: absolute;
    left: 0;
    top: 9px;
    bottom: 9px;
    width: 4px;
    border-radius: 4px;
    background: #2458D3;
}

[data-testid="stSidebar"] button[kind="primary"]::after,
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]::after {
    content: "";
    position: absolute;
    right: 16px;
    width: 6px;
    height: 6px;
    border-top: 2px solid #2458D3;
    border-right: 2px solid #2458D3;
    transform: rotate(45deg);
}
</style>
""", unsafe_allow_html=True)

    for name in PAGES:

        st.button(
            name,
            key=f"spamlens_nav_{name}",
            type=(
                "primary"
                if st.session_state.spamlens_active_page == name
                else "secondary"
            ),
            use_container_width=True,
            on_click=navigate_to,
            args=(name,),
        )


page = st.session_state.spamlens_active_page


# Diagnostics only when necessary

required = [
    FEATURES / f"{kind}_{r}.joblib"
    for kind in (
        "spam_classifier",
        "vectorizer",
        "kmeans"
    )
    for r in REPS
]

if not all(p.exists() for p in required):
    st.warning(
        "Some model files are missing. "
        "Check data/features/."
    )

if sklearn.__version__ != "1.9.1":
    st.warning(
        f"Model version: 1.9.1; "
        f"current sklearn: {sklearn.__version__}."
    )

try:
    PAGES[page]()
except LookupError:
    st.error('Missing NLTK language resources. Stop Streamlit, run `python setup_nltk.py` in the same environment, then restart the app.')
except FileNotFoundError as e:
    st.error(str(e))
except Exception as e:
    st.error(f'{type(e).__name__}: {e}')
    with st.expander('Technical details for debugging'): st.exception(e)
st.markdown('---'); st.caption('SpamLens • Academic demonstration • Model outputs are estimates, not security guarantees. Recorded metrics and live inference are kept separate.')
