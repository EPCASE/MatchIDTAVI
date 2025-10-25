# MatchIDTAVI

Application Streamlit pour appariement entre une table hospitalière et une table manuelle.

Installation rapide

python -m venv venv
venv\Scripts\activate   # Windows
source venv/bin/activate  # macOS / Linux
pip install -r requirements.txt

Exécution

streamlit run app.py

Produits

- matching_results.xlsx (auto / to_review / unmatched / topN)
- raw_exports.xlsx (H_raw / M_raw / mapping)
- merged_full.xlsx (lignes hospitalières appariées)
- manual_with_match.csv (table manuelle avec colonne match_id)

RGPD

Ne pas committer des données réelles dans le repo.
