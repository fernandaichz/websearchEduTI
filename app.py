import re
from functools import lru_cache
from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# 1. Load Dataset
# encoding 'utf-8-sig' aman untuk CSV hasil export Excel/website jurnal
df = pd.read_csv('dataset_dengan_text_gabung.csv', encoding='utf-8-sig')
df.columns = df.columns.str.strip()

# Tangani data kosong (NaN) agar tidak error / tampil "nan"
text_cols = ['Item Title', 'Publication Title', 'Book Series Title', 'Journal Volume',
             'Journal Issue', 'Item DOI', 'Authors', 'URL', 'Content Type']


def fix_mojibake(text):
  # Perbaiki teks rusak seperti "Chinaâ€™s" menjadi "China's"
  try:
    return text.encode('cp1252').decode('utf-8')
  except (UnicodeEncodeError, UnicodeDecodeError):
    return text


for col in text_cols:
  df[col] = df[col].fillna('').astype(str).apply(fix_mojibake)
df['Publication Year'] = (
    pd.to_numeric(df['Publication Year'], errors='coerce').fillna(0).astype(int)
)


# 2. FITUR 2: SISTEM PRA-PROSES TEKS (PREPROCESSING PIPELINE)
# Tahapan: Case Folding -> Cleansing -> Tokenizing -> Stopword Removal -> Stemming
try:
  from nltk.stem import PorterStemmer
  _stemmer = PorterStemmer()
  STEMMING_AKTIF = True
except ImportError:  # nltk belum di-install: pipeline tetap jalan tanpa stemming
  _stemmer = None
  STEMMING_AKTIF = False

STOPWORDS = ENGLISH_STOP_WORDS


@lru_cache(maxsize=None)
def stem_word(word):
  return _stemmer.stem(word) if _stemmer else word


def preprocess_steps(text):
  """Jalankan seluruh pipeline dan kembalikan hasil tiap tahap (untuk ditampilkan)."""
  text = '' if pd.isna(text) else str(text)

  # A. Case Folding (ubah jadi huruf kecil semua)
  folded = text.lower()

  # B. Cleansing (hapus URL, tag HTML, angka, dan simbol; simbol diganti spasi
  #    agar "text-based" menjadi "text based", bukan "textbased")
  cleaned = re.sub(r'https?://\S+|www\.\S+', ' ', folded)
  cleaned = re.sub(r'<.*?>+', ' ', cleaned)
  cleaned = re.sub(r'[^a-z\s]', ' ', cleaned)
  cleaned = re.sub(r'\s+', ' ', cleaned).strip()

  # C. Tokenizing (pecah teks menjadi kata)
  tokens = cleaned.split()

  # D. Stopword Removal (buang kata umum dan kata satu huruf)
  no_stop = [t for t in tokens if t not in STOPWORDS and len(t) > 1]

  # E. Stemming (kembalikan kata ke bentuk dasar, mis. "learning" -> "learn")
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
  # Hasil akhir pipeline sebagai satu string (dipakai untuk dokumen & kueri)
  return ' '.join(preprocess_steps(text)['stemming'])


# Dataset ini tidak punya kolom abstrak, jadi teks pencarian dibentuk dari
# judul artikel + judul publikasi (jurnal) + judul seri buku.
df['text_for_search'] = (
    df['Item Title'] + ' ' + df['Publication Title'] + ' ' + df['Book Series Title']
).apply(text_preprocessing)


# 3. Pembobotan Kata dengan TF-IDF & VSM (Dijalankan sekali di awal saat server nyala)
print('Sedang menyiapkan matriks TF-IDF & VSM...')
vectorizer = TfidfVectorizer()  # stop words sudah dibuang di tahap pra-proses
tfidf_matrix = vectorizer.fit_transform(df['text_for_search'])
print('Matriks TF-IDF berhasil dibuat!')


def build_url(row):
  # Pakai kolom URL; kalau kosong, buat link dari DOI
  if row['URL'].strip():
    return row['URL'].strip()
  if row['Item DOI'].strip():
    return 'https://doi.org/' + row['Item DOI'].strip()
  return ''


def build_info(row):
  # Pengganti abstrak: ringkasan info terbitan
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


# 4. Fungsi Inti Mesin Pencari (Search Engine Core + Rincian Perhitungan VSM)
def search_engine(query, top_k=10):
  # A. Preprocessing kueri dari pengguna
  cleaned_query = text_preprocessing(query)

  # B. Ubah kueri menjadi vektor menggunakan vectorizer yang sama
  query_vector = vectorizer.transform([cleaned_query])

  # C. Hitung Cosine Similarity antara kueri dan seluruh dokumen
  similarity_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()

  # D. Ambil indeks dokumen dengan skor tertinggi
  top_indices = similarity_scores.argsort()[::-1][:top_k]

  # Ambil daftar semua kata (fitur) dari vectorizer
  feature_names = vectorizer.get_feature_names_out()
  q_vector = query_vector.toarray()[0]

  # E. Kumpulkan hasil pencarian dan rincian perhitungannya
  results = []
  for idx in top_indices:
    score = similarity_scores[idx]
    if score > 0:  # Hanya ambil dokumen yang memiliki kecocokan (skor > 0)
      doc_vector = tfidf_matrix[idx].toarray()[0]

      details = []
      for word_idx in range(len(feature_names)):
        if q_vector[word_idx] > 0 and doc_vector[word_idx] > 0:
          details.append({
              'word': feature_names[word_idx],
              'tfidf_doc': round(float(doc_vector[word_idx]), 4),
              'tfidf_query': round(float(q_vector[word_idx]), 4),
          })

      row = df.iloc[idx]
      results.append({
          'rank': len(results) + 1,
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


# --- 5. RUTE APLIKASI WEB (FLASK ROUTES) ---


@app.route('/')
def home():
  return render_template('index.html')


@app.route('/search')
def search():
  query = request.args.get('q', '').strip()
  if not query:
    return render_template('search_results.html', query='', results=[])

  results = search_engine(query, top_k=10)
  return render_template(
      'search_results.html', query=query, results=results,
      processed_query=text_preprocessing(query),
  )


# Fitur 2: Halaman demo pipeline pra-proses (menampilkan hasil tiap tahap)
SAMPLE_TEXT = 'Deep Learning for Image Classification: A Survey of 2020 Methods!'


@app.route('/preprocessing')
def preprocessing():
  text = request.args.get('text', '').strip() or SAMPLE_TEXT
  return render_template(
      'preprocessing.html', text=text, steps=preprocess_steps(text),
      stemming_active=STEMMING_AKTIF,
  )


if __name__ == '__main__':
  app.run(debug=True)