# -*- coding: utf-8 -*-
"""
Streamlit – Matching de patients (base hospitalière vs base manuelle)
Version nettoyée : parsing, matching, export des résultats et export brut pour fusion hors-app.
"""

import io
from typing import List, Tuple, Dict, Any

import streamlit as st
import pandas as pd
import numpy as np
try:
    from unidecode import unidecode
except Exception:
    import unicodedata
    def unidecode(s):
        if s is None:
            return ""
        s = str(s)
        nfkd = unicodedata.normalize('NFKD', s)
        return ''.join(ch for ch in nfkd if not unicodedata.combining(ch))

try:
    from rapidfuzz import fuzz
except Exception:
    import difflib
    class _FallbackFuzz:
        @staticmethod
        def _ratio(a: str, b: str) -> int:
            if not a or not b:
                return 0
            return int(difflib.SequenceMatcher(None, a, b).ratio() * 100)
        @staticmethod
        def token_set_ratio(a: str, b: str) -> int:
            if a is None: a = ""
            if b is None: b = ""
            a = str(a); b = str(b)
            a_tokens = set(a.split()); b_tokens = set(b.split())
            common = " ".join(sorted(a_tokens & b_tokens))
            if common:
                return max(_FallbackFuzz._ratio(common, a), _FallbackFuzz._ratio(common, b), _FallbackFuzz._ratio(a,b))
            return _FallbackFuzz._ratio(a,b)
    fuzz = _FallbackFuzz()

# -----------------
# Utilities
# -----------------

def norm_str(s: Any) -> str:
    if pd.isna(s):
        return ""
    s = str(s).strip().upper()
    s = unidecode(s)
    s = ''.join(ch for ch in s if ch.isalnum() or ch.isspace())
    return ' '.join(s.split())

def split_nom_prenom(fullname: Any) -> Tuple[str,str]:
    if pd.isna(fullname) or str(fullname).strip() == "":
        return "",""
    s = str(fullname).strip()
    if "," in s:
        parts = [p.strip() for p in s.split(',',1)]
        return parts[0], (parts[1] if len(parts)>1 else "")
    parts = s.split()
    if len(parts)==1:
        return parts[0], ""
    return parts[0], ' '.join(parts[1:])

def parse_date(obj: Any, dayfirst: bool = True, try_swap: bool = True) -> pd.Timestamp:
    if pd.isna(obj) or (isinstance(obj,str) and obj.strip() == ""):
        return pd.NaT
    try:
        d = pd.to_datetime(obj, errors='coerce', dayfirst=dayfirst)
    except Exception:
        return pd.NaT
    if not pd.isna(d) or not try_swap:
        return d
    try:
        return pd.to_datetime(obj, errors='coerce', dayfirst=not dayfirst)
    except Exception:
        return pd.NaT

# Scoring
def dob_score(d1: pd.Timestamp, d2: pd.Timestamp) -> float:
    if pd.isna(d1) or pd.isna(d2):
        return 0.0
    if d1 == d2:
        return 1.0
    if d1.day == d2.day and d1.month == d2.month:
        return 0.8
    if abs(d1.year - d2.year) == 1 and d1.day == d2.day and d1.month == d2.month:
        return 0.7
    return 0.0

def composite_score(nom_sim: float, prenom_sim: float, dob_s: float, proc_s: float, swapped: bool) -> float:
    score = 0.50 * nom_sim + 0.35 * prenom_sim + 0.15 * dob_s
    if swapped:
        score += 0.02
    return float(min(score,1.0))

# Blocking
def build_block_index(df: pd.DataFrame) -> Dict[Tuple[int,str], List[int]]:
    index: Dict[Tuple[int,str], List[int]] = {}
    for i, row in df.iterrows():
        yob = int(row['yob']) if pd.notna(row['yob']) else -1
        initial = (row['nom_norm'][:1] if isinstance(row['nom_norm'],str) else '')
        for y in (yob-1, yob, yob+1):
            index.setdefault((y,initial), []).append(i)
        index.setdefault((None, initial), []).append(i)
    return index

def candidate_indices_for_source(src_row: pd.Series, tgt_df: pd.DataFrame, block_index: Dict[Tuple[int,str], List[int]], max_candidates: int = 400) -> List[int]:
    yob = int(src_row['yob']) if pd.notna(src_row['yob']) else -1
    initial = (src_row['nom_norm'][:1] if isinstance(src_row['nom_norm'], str) else '')
    cand = set()
    if yob != -1:
        for y in (yob-1, yob, yob+1):
            cand.update(block_index.get((y, initial), []))
    else:
        cand.update(block_index.get((None, initial), []))
    if pd.notna(src_row['date_naissance_dt']):
        exact = tgt_df.index[tgt_df['date_naissance_dt'] == src_row['date_naissance_dt']].tolist()
        cand.update(exact)
    if len(cand) > max_candidates:
        return list(list(cand)[:max_candidates])
    return list(cand)

# Matching
def run_matching(df_h: pd.DataFrame, df_m: pd.DataFrame, tol_proc_days:int, top_n:int, thr_auto:float, thr_prob:float, thr_possible:float):
    block_index = build_block_index(df_h)
    rows = []
    for src_idx, src in df_m.iterrows():
        cand_idxs = candidate_indices_for_source(src, df_h, block_index)
        if not cand_idxs:
            continue
        for tidx in cand_idxs:
            tgt = df_h.loc[tidx]
            nom_sim = fuzz.token_set_ratio(src['nom_norm'], tgt['nom_norm']) / 100.0
            prenom_sim = fuzz.token_set_ratio(src['prenom_norm'], tgt['prenom_norm']) / 100.0
            nom_sim_sw = fuzz.token_set_ratio(src['nom_norm'], tgt['prenom_norm']) / 100.0
            prenom_sim_sw = fuzz.token_set_ratio(src['prenom_norm'], tgt['nom_norm']) / 100.0
            swapped = False
            if (nom_sim_sw + prenom_sim_sw) > (nom_sim + prenom_sim):
                nom_sim, prenom_sim = nom_sim_sw, prenom_sim_sw
                swapped = True
            dob_s = dob_score(src['date_naissance_dt'], tgt['date_naissance_dt'])
            proc_s = 0.0
            score = composite_score(nom_sim, prenom_sim, dob_s, proc_s, swapped)
            try:
                pren_src = src.get('prenom_norm','')
            except Exception:
                pren_src = ''
            if (not pren_src) or (isinstance(pren_src,str) and pren_src.strip()==''):
                if nom_sim > 0.95 and dob_s >= 0.8:
                    score = float(min(score + 0.10, 1.0))
            try:
                dob_src = src.get('date_naissance_dt', pd.NaT)
            except Exception:
                dob_src = pd.NaT
            if pd.isna(dob_src):
                if (nom_sim > 0.95) and (prenom_sim > 0.90):
                    score = float(min(score + 0.15, 1.0))
            rows.append({'src_idx': src_idx, 'tgt_idx': tidx, 'src_id': src.get('id', src_idx), 'tgt_id': tgt.get('id', tidx), 'score': score, 'nom_sim': nom_sim, 'prenom_sim': prenom_sim, 'dob_score': dob_s, 'proc_score': proc_s, 'swapped': swapped})
    if not rows:
        return (pd.DataFrame(), pd.DataFrame(), df_m.copy(), pd.DataFrame())
    scores = pd.DataFrame(rows)
    topn = scores.sort_values(['src_idx','score'], ascending=[True, False]).groupby('src_idx').head(top_n)
    def decide(s: float) -> str:
        if s >= thr_auto:
            return 'auto_match'
        if s >= thr_prob:
            return 'probable_review'
        if s >= thr_possible:
            return 'possible_review'
        return 'no_match'
    topn['decision'] = topn['score'].apply(decide)
    best = topn.sort_values('score', ascending=False).groupby('src_idx').head(1)
    auto = best[best['decision'] == 'auto_match'].copy()
    non_auto_src = set(best.loc[best['decision'] != 'auto_match', 'src_idx'].tolist())
    to_review = topn[(topn['src_idx'].isin(non_auto_src)) & (topn['decision'].isin(['probable_review','possible_review']))].copy()
    all_src = set(df_m.index.tolist())
    src_with_cand = set(scores['src_idx'].unique().tolist())
    no_cand_src = list(all_src - src_with_cand)
    low_score_src = best.loc[best['score'] < thr_possible, 'src_idx'].tolist()
    unmatched_src = df_m.loc[sorted(set(no_cand_src) | set(low_score_src))].copy()
    return auto, to_review, unmatched_src, topn

# =====================
# Streamlit UI
# =====================
st.set_page_config(page_title="Matching de patients", layout="wide")
st.title("🔗 Matching de patients – Base hospitalière vs manuelle")

col_up1, col_up2 = st.columns(2)
with col_up1:
    f1 = st.file_uploader("Base 1 – Hospitalière (CSV ou Excel)", type=["csv","xlsx"], key="file1")
with col_up2:
    f2 = st.file_uploader("Base 2 – Manuelle (CSV ou Excel)", type=["csv","xlsx"], key="file2")

@st.cache_data(show_spinner=False)
def load_table(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith('.csv'):
        try:
            return pd.read_csv(file, sep=None, engine='python', decimal=',')
        except Exception:
            file.seek(0)
            try:
                return pd.read_csv(file, sep=';', decimal=',')
            except Exception:
                file.seek(0)
                return pd.read_csv(file)
    else:
        return pd.read_excel(file)

if f1 is not None and f2 is not None:
    df1 = load_table(f1)
    df2 = load_table(f2)
    st.subheader("Sélection des colonnes")
    c1, c2 = st.columns(2)
    with c1:
        id1 = st.selectbox("Identifiant (optionnel)", ["<aucun>"] + list(df1.columns), index=0, key="id1")
        nom1 = st.selectbox("Nom", list(df1.columns))
        pren1 = st.selectbox("Prénom", list(df1.columns))
        dob1 = st.selectbox("Date de naissance", list(df1.columns))
    with c2:
        id2 = st.selectbox("Identifiant (optionnel)", ["<aucun>"] + list(df2.columns), index=0, key="id2")
        nom2 = st.selectbox("Nom", list(df2.columns))
        pren2 = st.selectbox("Prénom", list(df2.columns))
        dob2 = st.selectbox("Date de naissance", list(df2.columns))

    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        dayfirst = st.checkbox("Dates au format jour/mois/année (français)", value=True)
        try_swap = st.checkbox("Essayer inversion jour/mois si échec", value=True)
        tol_proc_days = 0
    with pcol2:
        thr_auto = st.slider("Seuil Auto‑match", 0.50, 0.99, 0.92, step=0.01)
        thr_prob = st.slider("Seuil Probable (revue)", 0.50, 0.99, 0.82, step=0.01)
        thr_possible = st.slider("Seuil Possible (revue)", 0.50, 0.99, 0.65, step=0.01)
        top_n = st.slider("Nombre de candidats par source (Top N)", 1, 10, 3)
    with pcol3:
        max_candidates = st.slider("Limite de candidats par blocking", 50, 1000, 400, step=50)
        show_preview = st.checkbox("Aperçu des tableaux", value=True)

    def prep(df: pd.DataFrame, id_col: str, nom_col: str, pren_col: str, dob_col: str) -> pd.DataFrame:
        out = pd.DataFrame()
        out['id'] = df[id_col] if id_col != "<aucun>" else pd.Series(range(len(df)))
        if nom_col == pren_col:
            splitted = df[nom_col].apply(split_nom_prenom)
            out['nom_norm'] = splitted.apply(lambda x: norm_str(x[0]))
            out['prenom_norm'] = splitted.apply(lambda x: norm_str(x[1]))
            out['nom_raw'] = splitted.apply(lambda x: x[0])
            out['prenom_raw'] = splitted.apply(lambda x: x[1])
        else:
            out['nom_norm'] = df[nom_col].apply(norm_str)
            out['prenom_norm'] = df[pren_col].apply(norm_str)
            out['nom_raw'] = df[nom_col]
            out['prenom_raw'] = df[pren_col]
        out['date_naissance_dt'] = df[dob_col].apply(lambda x: parse_date(x, dayfirst=dayfirst, try_swap=try_swap))
        out['yob'] = out['date_naissance_dt'].dt.year
        out['dob_raw'] = df[dob_col]
        return out

    if st.button("🔍 Afficher parsing des deux bases"):
        H_parse = prep(df1, id1, nom1, pren1, dob1)
        M_parse = prep(df2, id2, nom2, pren2, dob2)
        st.subheader("Parsing — Base hospitalière")
        st.dataframe(H_parse[['id','nom_norm','prenom_norm','date_naissance_dt','yob','dob_raw']].head(500))
        st.subheader("Parsing — Base manuelle")
        st.dataframe(M_parse[['id','nom_norm','prenom_norm','date_naissance_dt','yob','dob_raw']].head(500))

    if st.button("🚀 Lancer le matching", type="primary"):
        H = prep(df1, id1, nom1, pren1, dob1)
        M = prep(df2, id2, nom2, pren2, dob2)
        st.session_state['H'] = H
        st.session_state['M'] = M
        # sauvegarder bruts
        H_raw = df1.copy()
        if id1 != "<aucun>":
            H_raw['id'] = df1[id1]
        else:
            H_raw['id'] = pd.Series(range(len(df1)))
        M_raw = df2.copy()
        if id2 != "<aucun>":
            M_raw['id'] = df2[id2]
        else:
            M_raw['id'] = pd.Series(range(len(df2)))
        st.session_state['H_raw'] = H_raw
        st.session_state['M_raw'] = M_raw

        auto, to_review, unmatched_src, topn = run_matching(H, M, tol_proc_days=tol_proc_days, top_n=top_n, thr_auto=thr_auto, thr_prob=thr_prob, thr_possible=thr_possible)
        st.session_state['auto'] = auto
        st.session_state['to_review'] = to_review
        st.session_state['unmatched_src'] = unmatched_src
        st.session_state['topn'] = topn

        cA, cB, cC = st.columns(3)
        cA.metric("Auto‑matches", len(auto))
        cB.metric("À revoir (candidats)", len(to_review))
        cC.metric("Non appariés (sources)", len(unmatched_src))

        if show_preview:
            st.markdown("### Auto‑matches (aperçu)")
            st.dataframe(auto.head(50))
            st.markdown("### Candidats pour revue (aperçu)")
            st.dataframe(to_review.head(50))
            st.markdown("### Sources non appariées (aperçu)")
            st.dataframe(unmatched_src.head(50))

        # Exports : matching results + raw exports
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            auto.to_excel(writer, sheet_name='auto_matched', index=False)
            to_review.to_excel(writer, sheet_name='to_review_candidates', index=False)
            unmatched_src.to_excel(writer, sheet_name='unmatched_sources', index=False)
            topn.to_excel(writer, sheet_name='all_topN_pairs', index=False)
        buffer.seek(0)
        st.download_button(label="📥 Télécharger Excel (4 onglets)", data=buffer, file_name="matching_results.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        # raw exports workbook
        buf_raw = io.BytesIO()
        with pd.ExcelWriter(buf_raw, engine='openpyxl') as w:
            st.session_state['H_raw'].to_excel(w, sheet_name='H_raw', index=False)
            st.session_state['M_raw'].to_excel(w, sheet_name='M_raw', index=False)
            if auto is not None and not auto.empty:
                auto[['src_id','tgt_id']].to_excel(w, sheet_name='mapping', index=False)
        buf_raw.seek(0)
        st.download_button("Télécharger raw_exports (Excel)", data=buf_raw, file_name="raw_exports.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        # merged_full: hospital raw rows for tgt_ids + add selected manual cols if needed
        try:
            H_raw_idx = st.session_state['H_raw'].set_index('id')
            if 'tgt_id' in topn.columns:
                tgt_ids = topn['tgt_id'].dropna().unique().tolist()
                merged_full = H_raw_idx.loc[H_raw_idx.index.isin(tgt_ids)].reset_index()
            else:
                merged_full = st.session_state['H_raw'].copy()
            buf_mf = io.BytesIO()
            with pd.ExcelWriter(buf_mf, engine='openpyxl') as w:
                merged_full.to_excel(w, index=False, sheet_name='merged_full')
            buf_mf.seek(0)
            st.download_button("Télécharger merged_full (Excel)", data=buf_mf, file_name="merged_full.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception:
            pass

        # manual with match_id CSV
        try:
            if st.session_state.get('M_raw') is not None and auto is not None and not auto.empty:
                M_with_match = st.session_state['M_raw'].copy()
                M_with_match['match_id'] = np.nan
                for _, r in auto[['src_id','tgt_id']].iterrows():
                    s = r['src_id']; t = r['tgt_id']
                    M_with_match.loc[M_with_match['id'] == s, 'match_id'] = t
                st.download_button("Télécharger manual_with_match (CSV)", data=M_with_match.to_csv(index=False).encode('utf-8'), file_name="manual_with_match.csv", mime='text/csv')
        except Exception:
            pass

    # end of matching button

    # --- Affichage & exports persistants si résultats en session_state ---
    if 'auto' in st.session_state:
        auto_s = st.session_state.get('auto', pd.DataFrame())
        to_review_s = st.session_state.get('to_review', pd.DataFrame())
        unmatched_s = st.session_state.get('unmatched_src', pd.DataFrame())
        topn_s = st.session_state.get('topn', pd.DataFrame())

        cA, cB, cC = st.columns(3)
        cA.metric("Auto‑matches", len(auto_s))
        cB.metric("À revoir (candidats)", len(to_review_s))
        cC.metric("Non appariés (sources)", len(unmatched_s))

        if show_preview:
            st.markdown("### Auto‑matches (aperçu)")
            st.dataframe(auto_s.head(50))
            st.markdown("### Candidats pour revue (aperçu)")
            st.dataframe(to_review_s.head(50))
            st.markdown("### Sources non appariées (aperçu)")
            st.dataframe(unmatched_s.head(50))

        # Exports : matching results + raw exports
        try:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine='openpyxl') as writer:
                auto_s.to_excel(writer, sheet_name='auto_matched', index=False)
                to_review_s.to_excel(writer, sheet_name='to_review_candidates', index=False)
                unmatched_s.to_excel(writer, sheet_name='unmatched_sources', index=False)
                topn_s.to_excel(writer, sheet_name='all_topN_pairs', index=False)
            buf.seek(0)
            st.download_button(label="📥 Télécharger Excel (4 onglets)", data=buf, file_name="matching_results.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception:
            pass

        # raw exports workbook
        try:
            buf_raw = io.BytesIO()
            with pd.ExcelWriter(buf_raw, engine='openpyxl') as w:
                H_raw_s = st.session_state.get('H_raw')
                M_raw_s = st.session_state.get('M_raw')
                if H_raw_s is not None:
                    H_raw_s.to_excel(w, sheet_name='H_raw', index=False)
                if M_raw_s is not None:
                    M_raw_s.to_excel(w, sheet_name='M_raw', index=False)
                if not auto_s.empty:
                    auto_s[['src_id','tgt_id']].to_excel(w, sheet_name='mapping', index=False)
            buf_raw.seek(0)
            st.download_button("Télécharger raw_exports (Excel)", data=buf_raw, file_name="raw_exports.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception:
            pass

        # merged_full
        try:
            H_raw_s = st.session_state.get('H_raw')
            if H_raw_s is not None:
                H_raw_idx = H_raw_s.set_index('id')
                if 'tgt_id' in topn_s.columns:
                    tgt_ids = topn_s['tgt_id'].dropna().unique().tolist()
                    merged_full_s = H_raw_idx.loc[H_raw_idx.index.isin(tgt_ids)].reset_index()
                else:
                    merged_full_s = H_raw_s.copy()
                buf_mf = io.BytesIO()
                with pd.ExcelWriter(buf_mf, engine='openpyxl') as w:
                    merged_full_s.to_excel(w, index=False, sheet_name='merged_full')
                buf_mf.seek(0)
                st.download_button("Télécharger merged_full (Excel)", data=buf_mf, file_name="merged_full.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception:
            pass

        # manual_with_match CSV
        try:
            M_raw_s = st.session_state.get('M_raw')
            if M_raw_s is not None and not auto_s.empty:
                M_with_match_s = M_raw_s.copy()
                M_with_match_s['match_id'] = np.nan
                for _, r in auto_s[['src_id','tgt_id']].iterrows():
                    s = r['src_id']; t = r['tgt_id']
                    M_with_match_s.loc[M_with_match_s['id'] == s, 'match_id'] = t
                st.download_button("Télécharger manual_with_match (CSV)", data=M_with_match_s.to_csv(index=False).encode('utf-8'), file_name="manual_with_match.csv", mime='text/csv')
        except Exception:
            pass

    # Fin bloc affichage persisté

    st.info("La fonctionnalité de fusion intégrée a été retirée. Utilisez 'raw_exports.xlsx' et 'manual_with_match.csv' pour réaliser la fusion hors de l'application.")

else:
    st.warning("Chargez vos deux fichiers pour commencer.")

st.caption("Respect RGPD : ce script génère des identifiants et scores à partir de données personnelles. Utilisez-le en environnement sécurisé, minimisez l'export des données brutes, et conservez une traçabilité des validations.")

# EOF
