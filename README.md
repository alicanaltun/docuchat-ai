# DocuChat AI 🤖📄

DocuChat AI, kullanıcıların belgeleri yükleyip doğal dil sorguları ile etkileşime geçmelerine olanak sağlayan kapsamlı bir Retrieval-Augmented Generation (RAG) sistemidir. Sistem; gelişmiş Document Processing, akıllı Retrieval ve kapsamlı Evaluation yetenekleri sunar.

## 🌟 Özellikler

### Temel Fonksiyonalite

- **Multi-format Document Support**: PDF, DOCX ve TXT
- **Advanced Text Splitting**: Birden çok chunking stratejisi (RecursiveCharacter, Token-based, Sentence-based)
- **Vector Store**: Etkin Retrieval için ChromaDB entegrasyonu
- **Multi-LLM Support**: OpenAI, Ollama ve Groq
- **Query Processing**: Sub-queries ve query translation

### Gelişmiş Yetenekler

- **Reranking**: Daha iyi Retrieval doğruluğu için cross-encoder modelleri
- **MMR (Maximal Marginal Relevance)**: Çeşitlilik odaklı Retrieval
- **RAG Evaluation**: RAGAS metrics ile kapsamlı değerlendirme
- **Grid Search**: Otomatik hyperparameter optimization
- **QA Pair Generation**: Değerlendirme için otomatik QA üretimi

### Kullanıcı Arayüzü

- **Streamlit Web UI**: Sezgisel ve kullanıcı dostu
- **Multi-page App**: Görevlere ayrılmış sayfalar
- **Real-time Processing**: Canlı geri bildirim ve ilerleme
- **Results Visualization**: Etkileşimli grafikler ve detaylı analizler

## 🚀 Hızlı Başlangıç

### Gereksinimler

- Python 3.8+
- GROQ API key (LLM erişimi için)

### Kurulum

1. **Depoyu klonlayın**

```bash
git clone https://github.com/alicanaltun/docuchat-ai.git
cd docuchat-ai
```

2. **Bağımlılıkları yükleyin**

```bash
pip install -r requirements.txt
```

3. **Ortam değişkenlerini ayarlayın**
   Kök dizinde `.env` dosyası oluşturun:

```bash
GROQ_API_KEY=your_groq_api_key_here
DEBUG=0
```

4. **Uygulamayı çalıştırın**

```bash
streamlit run app.py
```

## 📖 Kullanım Kılavuzu

### 1) 📄 Belge Yükle

- PDF, DOCX veya TXT dosyalarını yükleyin
- Chunking parametrelerini yapılandırın:
  - **Chunk Size**: 200–4000
  - **Chunk Overlap**: 0–1000
  - **Splitter**: RecursiveCharacter, Token, Sentence
- Embedding modeli ve Vector Store seçeneklerini belirleyin

### 2) 💬 Soru Sor (RAG)

- Belgeleriniz hakkında sorular sorun
- Retrieval ayarları:
  - **top_k**, **search_type** (similarity, mmr)
  - **reranker** (cross-encoder), **sub_queries**
- LLM backend ve model parametrelerini seçin

### 3) 🔍 Retriever Sorgu

- Yalnızca Retrieval testi (cevap üretimi yok)
- Getirilen chunks ve relevancy inceleme

### 4) 📚 QA Pair Generator

- Belge chunk’larından otomatik QA üretimi
- Sonuçları CSV olarak dışa aktarın

### 5) 📊 RAG Eval

- RAGAS metrics ile değerlendirme:
  - Context Precision, Answer Relevancy, Faithfulness
- CSV yükleyin, metrikleri ve detayları görüntüleyin

### 6) 🧪 Grid Search Test

- Hyperparameter combinations otomatik test
- En iyi ayarları bulun, sonuçları CSV indirin

### 7) 📂 Değerlendirme Sonuçları

- Kayıtlı evaluation sonuçlarını görün ve karşılaştırın

## 🛠️ Teknik Mimari

### Core Components

- **Document Processing** (`src/document_loader.py`)
- **Text Splitting** (`src/text_splitter.py`)
- **Embeddings** (`src/embedding.py`)
- **Vector Store** (`src/vector_store.py`)
- **Query Handler** (`src/query_handler.py`)
- **Evaluation** (`src/evaluation.py`)
- **Grid Search** (`src/grid_search.py`)

### Capabilities

#### Multi-LLM Support

```python
# Backends
- OpenAI
- Ollama
- Groq
```

#### Retrieval

```python
# Strategies
- similarity search
- mmr
- cross-encoder reranking
- sub-queries
```

#### Evaluation Metrics (RAGAS)

```python
- context_precision
- answer_relevancy
- faithfulness
```

## 📊 Performans ve Optimizasyon

### Grid Search Parametreleri

- Retrieval: `top_k`, `search_type`, `score_threshold`
- Reranking: `use_reranker`, `reranker_top_n`, `reranker_model`
- Query Processing: `use_sub_queries`, `sub_queries_value`
- Generation: `model_name`, `temperature`

### Rate Limiting

- Token-based limit, model-specific kotalar
- Otomatik bekleme ve yeniden deneme

## 🔧 Yapılandırma

### Ortam Değişkenleri

```bash
GROQ_API_KEY=your_api_key
DEBUG=0
```

### Model Yapılandırması

**Embedding Models**

- HuggingFace: `all-MiniLM-L6-v2`
- OpenAI: `text-embedding-3-small`
- Cohere: `embed-multilingual-v3`

**LLM Models**

- OpenAI: `gpt-4o-mini`, `gpt-3.5-turbo`
- Groq: `llama3-70b-8192`, `Meta-Llama-3.3-70B-Instruct`
- Ollama: `llama3.1:8b`

## 📁 Proje Yapısı

```
docuchat-ai/
├── app.py                 # Streamlit app
├── requirements.txt       # Dependencies
├── .env                   # Environment variables
├── src/
│   ├── config.py         # Config
│   ├── document_loader.py # Document Processing
│   ├── text_splitter.py  # Text Splitting
│   ├── embedding.py      # Embeddings
│   ├── vector_store.py   # Vector Store (Chroma)
│   ├── query_handler.py  # RAG pipeline
│   ├── evaluation.py     # RAG Evaluation
│   ├── grid_search.py    # Hyperparameter Search
│   ├── qa_generator.py   # QA generation
│   ├── reranker.py       # Reranking
│   └── utils.py          # Utils
├── qa_exports/           # QA outputs
└── eval_exports/         # Eval records
```

## 🤝 Katkıda Bulunma

1. Fork oluşturun
2. Feature branch açın (`git checkout -b feature/awesome`)
3. Commit yapın (`git commit -m "feat: awesome"`)
4. Push edin (`git push origin feature/awesome`)
5. Pull Request açın

## 📝 Lisans

Bu proje MIT Lisansı altında lisanslanmıştır — detaylar için [LICENSE](LICENSE) dosyasına bakın.

## 🧰 Kullanılan Teknolojiler

- Streamlit (UI)
- LangChain (orchestration)
- ChromaDB (vector store)
- RAGAS (evaluation)
- SentenceTransformers (embeddings)
- HuggingFace (models & datasets)
- tiktoken (tokenization)
- Groq, Ollama, OpenAI (LLM backends)

---

**DocuChat AI** — Gelişmiş RAG ile belge etkileşimini hızlandırın 🚀
