import math
import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Deteksi otomatis lokasi folder templates & CSV (mendukung lokal maupun Vercel api/index.py)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = (
    os.path.dirname(CURRENT_DIR)
    if os.path.basename(CURRENT_DIR) == 'api'
    else CURRENT_DIR
)

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates')
)


# =====================================================
# 1. LOAD DATASET
# =====================================================

csv_path = os.path.join(BASE_DIR, 'dataset_dengan_text_gabung.csv')
df = pd.read_csv(csv_path, encoding='utf-8-sig')
df.columns = df.columns.str.strip()

text_cols = [
    'Item Title',
    'Publication Title',
    'Book Series Title',
    'Journal Volume',
    'Journal Issue',
    'Item DOI',
    'Authors',
    'URL',
    'Content Type'
]


def fix_mojibake(text):
    try:
        return text.encode('cp1252').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


for col in text_cols:
    df[col] = (
        df[col]
        .fillna('')
        .astype(str)
        .apply(fix_mojibake)
    )

df['Publication Year'] = (
    pd.to_numeric(df['Publication Year'], errors='coerce')
    .fillna(0)
    .astype(int)
)


# =====================================================
# 2. PREPROCESSING PIPELINE
# =====================================================

try:
    from nltk.stem import PorterStemmer
    _stemmer = PorterStemmer()
    STEMMING_AKTIF = True
except ImportError:
    _stemmer = None
    STEMMING_AKTIF = False

STOPWORDS = ENGLISH_STOP_WORDS


@lru_cache(maxsize=None)
def stem_word(word):
    return _stemmer.stem(word) if _stemmer else word


def preprocess_steps(text):
    text = '' if pd.isna(text) else str(text)

    # A. Case Folding
    folded = text.lower()

    # B. Cleansing
    cleaned = re.sub(r'https?://\S+|www\.\S+', ' ', folded)
    cleaned = re.sub(r'<.*?>+', ' ', cleaned)
    cleaned = re.sub(r'[^a-z\s]', ' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    # C. Tokenizing
    tokens = cleaned.split()

    # D. Stopword Removal
    no_stop = [t for t in tokens if t not in STOPWORDS and len(t) > 1]

    # E. Stemming
    stemmed = [stem_word(t) for t in no_stop]

    return {
        'original': text,
        'case_folding': folded,
        'cleansing': cleaned,
        'tokens': tokens,
        'stopword_removal': no_stop,
        'stemming': stemmed,
    }


def text_preprocessing(text):
    return ' '.join(preprocess_steps(text)['stemming'])


# =====================================================
# 3. MEMBENTUK TEKS PENCARIAN & KAMUS PREDIKSI (N-GRAM)
# =====================================================

raw_combined_text = (
    df['Item Title']
    + ' '
    + df['Publication Title']
    + ' '
    + df['Book Series Title']
)

df['text_for_search'] = raw_combined_text.apply(text_preprocessing)

# Pre-compute kamus frasa (1-3 kata) saat startup agar autocomplete super cepat
print('Menyiapkan kamus prediksi kata kunci...')
phrase_counter = Counter()
for text in raw_combined_text:
    words = re.findall(r'[a-zA-Z]+', text.lower())
    for i in range(len(words)):
        if len(words[i]) > 2 and words[i] not in STOPWORDS:
            phrase_counter[words[i]] += 1
        if i + 1 < len(words):
            phrase_counter[f"{words[i]} {words[i + 1]}"] += 1
        if i + 2 < len(words):
            phrase_counter[f"{words[i]} {words[i + 1]} {words[i + 2]}"] += 1

SUGGESTION_VOCAB = list(phrase_counter.items())


# =====================================================
# 4. TF-IDF DAN VSM
# =====================================================

print('Sedang menyiapkan matriks TF-IDF & VSM...')
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['text_for_search'])
print('Matriks TF-IDF berhasil dibuat!')


# =====================================================
# 5. FUNGSI INFORMASI JURNAL
# =====================================================

def build_url(row):
    if row['URL'].strip():
        return row['URL'].strip()
    if row['Item DOI'].strip():
        return 'https://doi.org/' + row['Item DOI'].strip()
    return ''


def build_info(row):
    parts = []
    if row['Content Type']:
        parts.append(row['Content Type'])
    if row['Journal Volume']:
        parts.append('Volume ' + row['Journal Volume'])
    if row['Journal Issue']:
        parts.append('Issue ' + row['Journal Issue'])
    if row['Item DOI']:
        parts.append('DOI: ' + row['Item DOI'])
    return ' | '.join(parts)


# =====================================================
# 6. MESIN PENCARI UTAMA (SEMUA ARTIKEL RELEVAN)
# =====================================================

def search_engine(query):
    cleaned_query = text_preprocessing(query)
    if not cleaned_query:
        return []

    query_vector = vectorizer.transform([cleaned_query])
    similarity_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()

    # Ambil SEMUA indeks artikel dengan skor > 0, diurutkan dari skor tertinggi
    relevant_indices = np.where(similarity_scores > 0)[0]
    sorted_indices = relevant_indices[
        np.argsort(similarity_scores[relevant_indices])[::-1]
    ]

    feature_names = vectorizer.get_feature_names_out()
    q_vector = query_vector.toarray()[0]
    active_q_indices = np.where(q_vector > 0)[0]

    results = []
    for rank_idx, idx in enumerate(sorted_indices, start=1):
        score = similarity_scores[idx]
        doc_vector = tfidf_matrix[idx].toarray()[0]

        details = []
        for word_idx in active_q_indices:
            if doc_vector[word_idx] > 0:
                details.append({
                    'word': feature_names[word_idx],
                    'tfidf_doc': round(float(doc_vector[word_idx]), 4),
                    'tfidf_query': round(float(q_vector[word_idx]), 4),
                })

        row = df.iloc[idx]
        results.append({
            'rank': rank_idx,
            'title': row['Item Title'],
            'authors': row['Authors'] or '-',
            'year': row['Publication Year'] if row['Publication Year'] else '-',
            'source': row['Publication Title'] or '-',
            'abstract': build_info(row),
            'url': build_url(row),
            'score': round(float(score), 4),
            'calculation_details': details,
        })

    return results


# =====================================================
# 7. FITUR PREDIKSI KATA PENCARIAN (AUTOCOMPLETE)
# =====================================================

def get_search_suggestions(query, limit=7):
    query = query.strip().lower()
    if len(query) < 2:
        return []

    matches = [
        (phrase, freq)
        for phrase, freq in SUGGESTION_VOCAB
        if query in phrase and phrase != query
    ]

    # Urutkan: 1) Diawali ketikan pengguna, 2) Frekuensi kemunculan tertinggi, 3) Panjang frasa
    matches.sort(
        key=lambda item: (
            not item[0].startswith(query),
            -item[1],
            len(item[0]),
            item[0]
        )
    )

    return [phrase for phrase, _ in matches[:limit]]


# =====================================================
# 8. FLASK ROUTES
# =====================================================

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/suggestions')
def suggestions():
    query = request.args.get('q', '').strip()
    results = get_search_suggestions(query, limit=7)
    return jsonify({'suggestions': results})


@app.route('/search')
def search():
    query = request.args.get('q', '').strip()
    page = request.args.get('page', 1, type=int)
    per_page = 10  # Tampilkan 10 artikel per halaman

    if not query:
        return render_template(
            'search_results.html',
            query='',
            results=[],
            processed_query='',
            total_results=0,
            max_score=1,
            page=1,
            total_pages=1
        )

    all_results = search_engine(query)
    total_results = len(all_results)
    total_pages = math.ceil(total_results / per_page) if total_results > 0 else 1
    page = max(1, min(page, total_pages))

    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    paginated_results = all_results[start_idx:end_idx]
    max_score = all_results[0]['score'] if total_results > 0 else 1

    return render_template(
        'search_results.html',
        query=query,
        results=paginated_results,
        processed_query=text_preprocessing(query),
        total_results=total_results,
        max_score=max_score,
        page=page,
        total_pages=total_pages
    )


@app.route('/preprocessing')
def preprocessing():
    SAMPLE_TEXT = (
        'Deep Learning for Image Classification: '
        'A Survey of 2020 Methods!'
    )
    text = request.args.get('text', '').strip() or SAMPLE_TEXT

    return render_template(
        'preprocessing.html',
        text=text,
        steps=preprocess_steps(text),
        stemming_active=STEMMING_AKTIF
    )


# =====================================================
# 9. MENJALANKAN APLIKASI
# =====================================================

if __name__ == '__main__':
    app.run(debug=True)