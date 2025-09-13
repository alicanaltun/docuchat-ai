import os
from dotenv import load_dotenv
from src.config import DEBUG_MODE

# .env dosyasını yükle
load_dotenv()

# .env içindeki anahtarı oku ve ortam değişkenine ata
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")


import streamlit as st
from src.document_loader import load_document
from src.text_splitter import split_text
from src.embedding import embed_texts
from src.vector_store import save_to_chroma, load_chroma, reset_chroma, get_user_files
import time
from src.session_manager import get_or_create_user_id
import pandas as pd
import altair as alt, hashlib



# Session state'i güvenli şekilde başlat
user_id = get_or_create_user_id()

# Session state ile dosya durumunu takip et
if "files_processed" not in st.session_state:
    st.session_state.files_processed = False

# Sidebar menü
page = st.sidebar.selectbox("Sayfa Seç", ["📄 Belge Yükle", "💬 Soru Sor", "🔍 Retriever Sorgu", "📚 QA Pair Generator", "📊 RAG Eval", "📂 Değerlendirme Sonuçları", "🧪 Grid Search Test"])

if page == "📄 Belge Yükle":
    st.header("Belge Yükleme ve İşleme")
    st.write("Kullanıcı ID:", user_id)
    if st.button("🗑️ Veritabanını Sıfırla"):
        with st.spinner("Veritabanı sıfırlanıyor..."):
            try:
                reset_chroma()
                # Session state'i tamamen sıfırla
                st.session_state.files_processed = False
                # Embedding model'i de sıfırla
                if "embedding_model" in st.session_state:
                    del st.session_state.embedding_model
                if "vectordb" in st.session_state:
                    del st.session_state.vectordb
                st.success("Veritabanı başarıyla sıfırlandı ✅")
                st.info("Artık yeni belgeler yükleyebilirsiniz.")
                time.sleep(1)
                st.rerun()  # Sayfayı yenile
            except Exception as e:
                st.error(f"Veritabanı sıfırlanırken hata oluştu: {e}")
                st.warning("Bazı dosyalar silinmemiş olabilir. Uygulamayı yeniden başlatmayı deneyin.")

    uploaded_file = st.file_uploader(
        "Belgenizi yükleyin (PDF, TXT, DOCX)", type=["pdf", "txt", "docx"], accept_multiple_files=False
    )


    with st.expander("Gelişmiş Seçenekler"):
        col1, col2 = st.columns(2)
        with col1:
            chunk_size = st.number_input("Chunk boyutu", min_value=200, max_value=4000, value=250, step=50)
            split_method = st.selectbox(
                "Parçalama yöntemi",
                [
                    "RecursiveCharacter",
                    "Token (tiktoken)",
                    "Cümle (NLTK/spacy)",
                ],
            )
        with col2:
            chunk_overlap = st.number_input("Chunk overlap", min_value=0, max_value=1000, value=10, step=10)
            normalize_whitespace = st.checkbox("Boşlukları normalize et", value=True)

        col3, col4 = st.columns(2)
        with col3:
            embedding_backend = st.selectbox(
                "Embedding modeli (örn.)",
                [
                    "HuggingFace - all-MiniLM-L6-v2",
                    "OpenAI - text-embedding-3-small",
                    "Cohere - embed-multilingual-v3",
                ],
                index=0,
            )
        with col4:
            vector_store = st.selectbox(
                "Vektör veritabanı",
                ["Chroma (lokal)", "FAISS (lokal)", "Pinecone (bulut)"],
                index=0,
            )

    if uploaded_file is not None:
        st.success(f"{uploaded_file.name} yüklendi ✅")

        if st.button("Belgeyi işle"):
            with st.spinner("Hazırlanıyor..."):
                if DEBUG_MODE:
                    st.write(
                        "Seçilen ayarlar:",
                        {
                            "chunk_size": int(chunk_size),
                            "chunk_overlap": int(chunk_overlap),
                            "split_method": split_method,
                            "normalize_whitespace": normalize_whitespace,
                            "embedding_backend": embedding_backend,
                            "vector_store": vector_store,
                        },
                    )
                st.session_state.files_processed = True
                try:
                    text = load_document(uploaded_file)
                    #debug - metni görüntüleme
                    #st.write(text[:2000])
                    chunks = split_text(text, chunk_size, chunk_overlap)
                    #debug - chunks'i görüntüleme
                    #st.write(chunks)
                    # Metadata listesi ekle
                    import time, uuid, os
                    file_ext = os.path.splitext(uploaded_file.name)[1].lower()
                    user_id = st.session_state.get("user_id", str(uuid.uuid4()))
                    metadata_list = [
                        {
                            "user_id": user_id,
                            "filename": uploaded_file.name,
                            "file_ext": file_ext,
                            "upload_time": time.time()
                        }
                        for _ in chunks
                    ]
                    
                    embeddings = embed_texts(chunks)
                    #debug - embeddings'i görüntüleme
                    #st.write(embeddings[:2])
                    # embeddings_model parametresi olarak HuggingFaceEmbeddings instance'ı ver
                    from src.embedding import get_embedder
                    embeddings_model = get_embedder()
                    save_to_chroma(chunks, metadata_list, embeddings_model)
                    st.success("ChromaDB'ye başarıyla kaydedildi.")
                    #debug - vektör veritabanını görüntüleme
                    #st.write(load_chroma(embeddings_model))
                except Exception as e:
                    st.error(f"Hata: {e}")
                
            

elif page == "💬 Soru Sor":
    st.header("Sorunuzu Yazın")
    query = st.text_area("Sorunuzu buraya yazın")

    with st.expander("Retriever Ayarları"):
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Kaç chunk içersin?(k)", 1, 10, 3)
            use_mmr = st.checkbox("MMR (çeşitlilik)", value=False, disabled=True)
            
            # Reranker opsiyonu
            use_reranker = st.checkbox("Reranker kullan", value=False)
            if use_reranker:
                reranker_model_name = st.text_input("Reranker modeli", value="cross-encoder/ms-marco-MiniLM-L-6-v2")
                reranker_top_n = st.slider("Reranker top_n", 1, 10, 5)
            else:
                reranker_model_name = None
                reranker_top_n = None
                
            use_sub_queries = st.checkbox("Alt sorgular kullan", value=False)
            if use_sub_queries:
                sub_queries_value = st.slider("Kaç alt sorgu oluşturulsun?", 1, 10, 5)
            else:
                sub_queries_value = None
        with col2:
            search_type = st.selectbox("Arama türü", ["similarity", "mmr"], index=0 ) #if use_mmr else 0
            score_threshold = st.slider("Skor eşiği (opsiyonel)", 0.0, 1.0, 0.0, 0.01)
            from src.embedding import get_embedder
            embeddings_model = get_embedder()
            vectordb = load_chroma(embeddings_model)
            user_files = get_user_files(vectordb, st.session_state.user_id)
            selected_files = st.multiselect("Dosya seçin", user_files, default=user_files[0] if user_files else []) #default dosya seçimi

    with st.expander("LLM Ayarları"):
        llm_backend = st.selectbox(
        "LLM sağlayıcısı", ["OpenAI", "Ollama", "Groq"], index=1
    )
        model_name = st.text_input(
            "Model adı",
            value=("gpt-4o-mini" if llm_backend == "OpenAI" else ("llama3-70b-8192" if llm_backend == "Groq" else "llama3.1:8b")),
            disabled=False
        )
        temperature = st.slider("Yaratıcılık (temperature)", 0.0, 1.0, 0.0, 0.1)

    if st.button("Gönder"):
        if not query.strip():
            st.warning("Lütfen bir soru yazın!")
        elif not st.session_state.files_processed:
            st.warning("⚠️ Önce belge yükleyip işlemeniz gerekiyor! '📄 Belge Yükle' sayfasına gidin.")
        else:
            with st.spinner("Yanıt hazırlanıyor..."):
                try:
                    from src.query_handler import rag_answer

                    result = rag_answer(
                        query=query,
                        use_sub_queries=use_sub_queries,
                        sub_queries_value=sub_queries_value,
                        top_k=top_k,
                        use_mmr=use_mmr,
                        search_type=search_type,
                        score_threshold=score_threshold,
                        collection_name="documents",
                        user_id=user_id,
                        selected_files=selected_files,
                        llm_backend=llm_backend,
                        model_name=model_name,
                        temperature=temperature,
                        use_reranker=use_reranker,
                        reranker_model_name=reranker_model_name,
                        reranker_top_n=reranker_top_n
                    )

                    st.markdown("**Cevap:**")
                    st.write_stream(result["streaming_response"])

                    with st.expander("Kaynak parçalar"):
                        for i, doc in enumerate(result["sources"], start=1):
                            st.markdown(f"- Parça {i} • Kaynak: `{doc.metadata.get('filename', 'Bilinmiyor')}`")
                            st.write(doc.page_content[:400] + ("..." if len(doc.page_content) > 400 else ""))

                except Exception as e:
                    st.error(f"Hata: {e}")

# 3) Sadece Retriever sorgusu
elif page == "🔍 Retriever Sorgu":
    st.header("Retriever Sorgu")
    st.write("Kullanıcı ID:", user_id)
    query = st.text_area("Sorgunuzu buraya yazın")
    
    with st.expander("Retriever Ayarları"):
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Kaç chunk içersin?(k)", 1, 10, 3)
            use_mmr = st.checkbox("MMR (çeşitlilik)", value=False, disabled=True)
            
            # Reranker opsiyonu
            use_reranker = st.checkbox("Reranker kullan", value=False)
            if use_reranker:
                reranker_model_name = st.text_input("Reranker modeli", value="cross-encoder/ms-marco-MiniLM-L-6-v2")
                reranker_top_n = st.slider("Reranker top_n", 1, 10, 5)
            else:
                reranker_model_name = None
                reranker_top_n = None
                
            use_sub_queries = st.checkbox("Alt sorgular kullan", value=False)
            if use_sub_queries:
                sub_queries_value = st.slider("Kaç alt sorgu oluşturulsun?", 1, 10, 5)
            else:
                sub_queries_value = None
        with col2:
            search_type = st.selectbox("Arama türü", ["similarity", "mmr"], index=0)     #if use_mmr else 0
            score_threshold = st.slider("Skor eşiği (opsiyonel)", 0.0, 1.0, 0.0, 0.01)
            from src.embedding import get_embedder
            embeddings_model = get_embedder()
            vectordb = load_chroma(embeddings_model)
            user_files = get_user_files(vectordb, st.session_state.user_id)
            selected_files = st.multiselect("Dosya seçin", user_files, default=user_files[0] if user_files else []) #default dosya seçimi
        
    if st.button("Retriever ile getir"):
        if not query.strip():
            st.warning("⚠️ Lütfen bir sorgu girin!")
        elif not st.session_state.files_processed:
            st.warning("⚠️ Önce belge yükleyip işlemeniz gerekiyor!")
        else:
            try:
                from src.query_handler import rag_answer
                result = rag_answer(
                    query=query,
                    use_sub_queries=use_sub_queries,
                    sub_queries_value=sub_queries_value,
                    top_k=top_k,
                    use_mmr=use_mmr,
                    search_type=search_type,
                    score_threshold=score_threshold,
                    collection_name="documents",
                    user_id=user_id,
                    selected_files=selected_files,
                    generate_answer=False,
                    use_reranker=use_reranker,
                    reranker_model_name=reranker_model_name,
                    reranker_top_n=reranker_top_n,
                )
                
                st.subheader("Bulunan Chunklar")
                for i, doc in enumerate(result["sources"], start=1):
                    st.markdown(f"**Chunk {i}** — Kaynak: `{doc.metadata.get('filename', 'Bilinmiyor')}`")
                    st.write(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
            except Exception as e:
                st.error(f"Retriever hatası: {e}")

elif page == "📚 QA Pair Generator":
    st.header("QA Çiftleri Oluştur")
    st.write("Kullanıcı ID:", user_id)

    # Embeddings modeli ve ChromaDB'yi yükle
    from src.embedding import get_embedder
    from src.vector_store import load_chroma, get_user_files
    embeddings_model = get_embedder()
    vectordb = load_chroma(embeddings_model)
    
    # Kullanıcının daha önce yüklediği dosyaları al
    user_files = get_user_files(vectordb, user_id)
    if not user_files:
        st.warning("⚠️ Henüz yüklenmiş belge yok. Önce '📄 Belge Yükle' sayfasından bir belge ekleyin.")
    else:
        selected_file = st.selectbox("Belge seçin", user_files)
        max_qas = st.number_input("Üretilecek QA sayısı (max)", min_value=1, max_value=20, value=2)

        if st.button("QA Çiftlerini Oluştur"):
            with st.spinner("QA çiftleri oluşturuluyor..."):
                try:
                    # Chroma'dan sadece user_id’ye göre tüm belgeleri al
                    file_data = vectordb._collection.get(
                        include=["documents", "metadatas"],
                        where={"user_id": user_id}
                    )
                    
                    # Seçilen filename ile filtrele
                    chunks = [
                        doc for doc, md in zip(file_data.get("documents", []), file_data.get("metadatas", []))
                        if md.get("filename") == selected_file
                    ]
                    st.write(f"{len(chunks)} chunk bulundu")

                    # QA üretimi
                    from src.qa_generator import generate_qa_pairs, save_qa_to_csv
                    qa_data = generate_qa_pairs(chunks, selected_file, max_qas=max_qas)

                    if qa_data:
                        import random
                        import os
                       

                        # app.py'nin bulunduğu klasörü al (rag_project)
                        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

                        # qa_exports klasörünü oluştur
                        output_dir = os.path.join(BASE_DIR, "qa_exports")
                        os.makedirs(output_dir, exist_ok=True)

                        # Dosya ismini ayarla
                        rand_suffix = random.randint(1000, 9999)
                        output_path = os.path.join(output_dir, f"eval_questions_{rand_suffix}.csv")

                       

                        save_to = save_qa_to_csv(qa_data, output_path)
                        st.success(f"{len(qa_data)} QA çifti oluşturuldu ve kaydedildi: {save_to}")
                        st.dataframe(qa_data)
                    else:
                        st.warning("QA çifti oluşturulamadı. Chunk'leri kontrol edin.")
                except Exception as e:
                    st.error(f"Hata: {e}")


          
elif page == "📊 RAG Eval":
    st.header("RAG Değerlendirme")
    st.write("Kullanıcı ID:", user_id)

    uploaded_csv = st.file_uploader("Eval CSV yükle", type=["csv"])
    if uploaded_csv is not None:
        import pandas as pd
        df = pd.read_csv(uploaded_csv)
        st.success(f"{uploaded_csv.name} yüklendi ✅")
        st.dataframe(df.head())

        # Retriever ayarları
        with st.expander("Retriever Ayarları"):
            col1, col2 = st.columns(2)
            with col1:
                top_k = st.slider("Kaç chunk getirilsin? (k)", 1, 10, 3)
                use_mmr = st.checkbox("MMR (çeşitlilik)", value=False, disabled=True)
                # Reranker opsiyonu
                use_reranker = st.checkbox("Reranker kullan", value=False)
                if use_reranker:
                    reranker_model_name = st.text_input("Reranker modeli", value="cross-encoder/ms-marco-MiniLM-L-6-v2")
                    reranker_top_n = st.slider("Reranker top_n", 1, 10, 5)
                else:
                    reranker_model_name = None
                    reranker_top_n = None
                    
                use_sub_queries = st.checkbox("Alt sorgular kullan", value=False)
                if use_sub_queries:
                    sub_queries_value = st.slider("Kaç alt sorgu oluşturulsun?", 1, 10, 5)
                else:
                    sub_queries_value = None
            with col2:
                search_type = st.selectbox("Arama türü", ["similarity", "mmr"], index=0)
                score_threshold = st.slider("Skor eşiği (opsiyonel)", 0.0, 1.0, 0.0, 0.01)
                from src.embedding import get_embedder
                embeddings_model = get_embedder()
                vectordb = load_chroma(embeddings_model)
                user_files = get_user_files(vectordb, st.session_state.user_id)
                selected_files = st.multiselect("Dosya seçin", user_files, default=user_files[0] if user_files else [])

        # RAG LLM ayarları (cevap üretimi için)
        with st.expander("RAG LLM Ayarları"):
            rag_llm_backend = st.selectbox("LLM sağlayıcısı", ["OpenAI", "Ollama", "Groq"], index=2)
            rag_model_name = st.text_input(
                "Model adı",
                value=("gpt-4o-mini" if rag_llm_backend == "OpenAI" else ("llama3-70b-8192" if rag_llm_backend == "Groq" else "llama3.1:8b"))
            )
            rag_temperature = st.slider("Yaratıcılık (temperature)", 0.0, 1.0, 0.0, 0.1)


        if st.button("Değerlendirmeyi Başlat"):
            with st.spinner("Değerlendirme yapılıyor..."):
                from src.evaluation import run_evaluation
                eval_df, scores = run_evaluation(
                    df,
                    user_id,
                    top_k=top_k,
                    use_mmr=use_mmr,
                    search_type=search_type,
                    score_threshold=score_threshold,
                    use_sub_queries=use_sub_queries,
                    sub_queries_value=sub_queries_value,
                    use_reranker=use_reranker,
                    reranker_model_name=reranker_model_name,
                    reranker_top_n=reranker_top_n,
                    selected_files=selected_files,
                    rag_eval_model=rag_model_name,
                )

                st.subheader("Metrik Sonuçları")
                st.write(scores)

                st.subheader("Detaylı Cevaplar")
                st.dataframe(eval_df)

elif page == "📂 Değerlendirme Sonuçları":
    st.header("📂 Kaydedilmiş Değerlendirmeler")

    import glob
    import json
    import altair as alt

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(BASE_DIR, "eval_exports")

    files = glob.glob(output_dir + "/*.json")
    if not files:
        st.info("Kayıt bulunamadı. Önce bir değerlendirme çalıştırın.")
    else:
        # Dosyaları oluşturma tarihine göre sırala (en yeni en üstte)
        files_with_time = []
        for file_path in files:
            file_name = os.path.basename(file_path)
            file_stat = os.stat(file_path)
            files_with_time.append((file_path, file_name, file_stat.st_mtime))
        
        # Tarihe göre azalan sıralama (en yeni en üstte)
        files_with_time.sort(key=lambda x: x[2], reverse=True)
        
        # Sadece dosya yollarını al
        sorted_files = [file_info[0] for file_info in files_with_time]
        
        selected_file = st.selectbox("Bir sonuç dosyası seç:", sorted_files)

        if selected_file:
            with open(selected_file, "r", encoding="utf-8") as f:
                try:
                    records = json.load(f)
                except json.JSONDecodeError:
                    records = []

            if not isinstance(records, list) or not records:
                st.error("Dosya yeni formatta değil ya da boş.")
            else:
                # Kayıtları normalize et
                import math, pandas as pd

                df_all = pd.json_normalize(records, sep="_")
                if "timestamp" in df_all.columns:
                    df_all["timestamp"] = pd.to_datetime(df_all["timestamp"])
                    df_all["ts_short"] = df_all["timestamp"].dt.strftime("%H:%M:%S")
                else:
                    df_all["ts_short"] = ""

                # Bool alanlar: null -> False
                for c in ["params_use_mmr","params_use_reranker","params_use_sub_queries"]:
                    if c in df_all.columns:
                        df_all[c] = df_all[c].fillna(False).astype(bool)

                def is_missing(v):
                    return v is None or (isinstance(v, float) and math.isnan(v)) or v == ""

                def getv(r, k, default="-"):
                    v = r.get(k, default)
                    if k.startswith("params_use_"):
                        return False if is_missing(v) else bool(v)
                    return default if is_missing(v) else v

                def make_series_label(r):
                    parts = [
                        getv(r,"params_eval_type"),
                        f"k={getv(r,'params_top_k')}",
                        f"thr={getv(r,'params_score_threshold')}",
                        f"mmr={getv(r,'params_use_mmr')}",
                        f"rer={getv(r,'params_use_reranker')}",
                    ]
                    if getv(r,"params_use_reranker") is True and not is_missing(r.get("params_reranker_top_n")):
                        parts.append(f"n={int(r['params_reranker_top_n'])}")
                    if not is_missing(r.get("params_sub_queries_value")):
                        parts.append(f"sq={int(r['params_sub_queries_value'])}")
                    parts += [
                        getv(r,"params_search_type"),
                        getv(r,"params_rag_qa_model"),
                        f"t={getv(r,'params_rag_temperature')}",
                        r.get("ts_short",""),
                    ]
                    return " | ".join([str(p) for p in parts if p not in ("", "-")])

                df_all["series"] = df_all.apply(make_series_label, axis=1)

                # Çizim için mevcut kolonları güvenli seç
                wanted = [
                    "params_use_mmr","params_use_reranker","params_reranker_top_n",
                    "params_sub_queries_value","params_top_k","params_search_type",
                    "params_rag_qa_model","params_rag_temperature"
                ]
                avail = [c for c in wanted if c in df_all.columns]

                # metric döngüsü içinde:
                metric_cols = [c for c in df_all.columns if c.startswith("scores_")]
                param_cols = [c for c in df_all.columns if c.startswith("params_")]

                if not metric_cols:
                    st.warning("Bu dosyada gösterilecek metrik yok.")
                else:
                    # Seri etiketi: parametre özetleri + kısa zaman → her run ayrı bar
                    def safe_get(r, k, d="-"):
                        return r[k] if k in r and pd.notna(r[k]) else d

                    def make_series_label(r):
                        return " | ".join([
                            safe_get(r, "params_eval_type"),
                            f"k={safe_get(r,'params_top_k')}",
                            f"thr={safe_get(r,'params_score_threshold')}",
                            f"rer={safe_get(r,'params_use_reranker')}",
                            safe_get(r, "params_search_type"),
                            safe_get(r, "params_rag_qa_model"),
                            f"t={safe_get(r,'params_rag_temperature')}",
                            safe_get(r, "ts_short"),
                        ])

                    df_all["series"] = df_all.apply(make_series_label, axis=1)

                    # Renkleri seri adına göre deterministik "rastgele" üret
                    def color_from_str(s):
                        h = hashlib.md5(s.encode()).hexdigest()[:6]
                        return f"#{h}"
                    series_domain = df_all["series"].unique().tolist()
                    series_colors = {s: color_from_str(s) for s in series_domain}

                    # İlk 3 metriği alt alta çiz
                    metric_names = sorted([m.replace("scores_", "") for m in metric_cols])[:3]

                    for metric in metric_names:
                        colname = f"scores_{metric}"
                        if colname not in df_all.columns:
                            continue

                        param_cols = [c for c in df_all.columns if c.startswith("params_")]
                        avail = param_cols  # hepsi

                        chart_df = df_all[["series", colname] + avail].dropna(subset=[colname]).rename(columns={colname:"metric"})
                        
                        # Kayıtları metrik değerine göre büyükten küçüğe sırala
                        chart_df = chart_df.sort_values("metric", ascending=False)

                        st.subheader(f"{metric}")
                        bar = (
                            alt.Chart(chart_df)
                            .mark_bar(size=12)
                            .encode(
                                x=alt.X("series:N", title="Seri", sort=None,
                                        axis=alt.Axis(labelAngle=0, labelLimit=220, labelFontSize=10)),
                                y=alt.Y("metric:Q", title=metric),
                                color=alt.Color("series:N", legend=None,
                                                scale=alt.Scale(domain=series_domain,
                                                                range=[series_colors[s] for s in series_domain])),
                                tooltip=[
                                    alt.Tooltip("series:N", title="Seri"),
                                    alt.Tooltip("metric:Q", title=metric, format=".4f"),
                                ] + [alt.Tooltip(f"{c}:N", title=c.replace("params_", "")) for c in avail],
                            )
                            .properties(height=260)
                        )
                        text = bar.mark_text(align="center", baseline="bottom", dy=-2, color="black") \
                                  .encode(text=alt.Text("metric:Q", format=".3f"))

                        st.altair_chart(bar + text, use_container_width=True)

                        # Her bar için aynı renkli parametre özeti
                        # ... bar + text çizdikten hemen sonra
                        if DEBUG_MODE:
                            st.markdown("Parametre özetleri:")
                            param_cols_avail = [c for c in chart_df.columns if c.startswith("params_")]

                            for s in series_domain:
                                row = chart_df[chart_df["series"] == s].head(1)
                                if row.empty:
                                    continue
                                color_hex = series_colors[s]
                                # Tüm params_* sütunlarını etiket=değer olarak yaz
                                kv = []
                                for c in sorted(param_cols_avail):
                                    val = row.iloc[0].get(c, "-")
                                    # listeleri kısalt
                                    if isinstance(val, list):
                                        val = f"{val[:1]} (+{len(val)-1})" if len(val) > 1 else str(val)
                                    kv.append(f"{c.replace('params_', '')}: {val}")
                                st.markdown(
                                    f"<div style='display:flex;align-items:flex-start;margin-bottom:6px;'>"
                                    f"<div style='width:12px;height:12px;background:{color_hex};margin-right:8px;margin-top:4px;border-radius:2px;'></div>"
                                    f"<div><b>{s}</b><br/>{' • '.join(kv)}</div></div>",
                                    unsafe_allow_html=True
                                )
                # (Opsiyonel) ham kayıtlar
                with st.expander("Ham kayıtlar (inceleme)"):
                    show_cols = ["timestamp"] + param_cols + metric_cols if metric_cols else []
                    show_cols = [c for c in show_cols if c in df_all.columns]
                    if show_cols:
                        st.dataframe(df_all[show_cols].sort_values("timestamp") if "timestamp" in df_all.columns else df_all[show_cols])
                        
                        
# ... existing code ...

elif page == "🧪 Grid Search Test":
    st.header("🧪 Grid Search Test")
    st.write("Kullanıcı ID:", user_id)
    
    # CSV yükleme kısmı - RAG Eval'daki gibi
    uploaded_csv = st.file_uploader("Test CSV yükle", type=["csv"])
    if uploaded_csv is not None:
        import pandas as pd
        df = pd.read_csv(uploaded_csv)
        st.success(f"{uploaded_csv.name} yüklendi ✅")
        st.dataframe(df.head())
        
        # Grid Search çalıştırma butonu
        if st.button(" Grid Search Başlat"):
            # Sonuçları gösterme alanı
            with st.spinner("Grid Search çalıştırılıyor..."):
                try:
                    from src.grid_search import run_grid_search
                    results = run_grid_search(df, user_id)
                    
                    # Sonuçları göster
                    st.subheader("📊 Grid Search Sonuçları")
                    
                    # Özet metrikler
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Toplam Test", results['total_tests'])
                    with col2:
                        st.metric("Başarılı", results['successful_count'])
                    with col3:
                        st.metric("Başarısız", results['failed_count'])
                    
                    # Hataları göster
                    if results['failed_tests']:
                        with st.expander(f"❌ Hatalı Testler ({results['failed_count']})"):
                            for i, result in enumerate(results['failed_tests']):
                                st.error(f"Test {i+1}: {result['error']}")
                                st.json(result['params'])
                    
                    # Başarılı sonuçları tablo halinde göster
                    if not results['results_df'].empty:
                        st.subheader("📈 Metrik Sonuçları")
                        st.dataframe(results['results_df'])
                        
                        # En iyi sonuçları göster - güncel metriklerle
                        from src.grid_search import get_best_results
                        
                        # Context Precision
                        if 'score_context_precision' in results['results_df'].columns:
                            best_precision = get_best_results(results['results_df'], 'context_precision')
                            st.success(f"🎯 En iyi Context Precision: {best_precision['score_context_precision']:.4f}")
                            st.json(best_precision.to_dict())
                        
                        # Faithfulness
                        if 'score_faithfulness' in results['results_df'].columns:
                            best_faithfulness = get_best_results(results['results_df'], 'faithfulness')
                            st.success(f"🎯 En iyi Faithfulness: {best_faithfulness['score_faithfulness']:.4f}")
                            st.json(best_faithfulness.to_dict())
                        
                        # Answer Relevancy
                        if 'score_answer_relevancy' in results['results_df'].columns:
                            best_relevancy = get_best_results(results['results_df'], 'answer_relevancy')
                            st.success(f"🎯 En iyi Answer Relevancy: {best_relevancy['score_answer_relevancy']:.4f}")
                            st.json(best_relevancy.to_dict())
                        
                        # CSV olarak indir
                        csv = results['results_df'].to_csv(index=False)
                        st.download_button(
                            label="📥 Sonuçları CSV olarak indir",
                            data=csv,
                            file_name=f"grid_search_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                    else:
                        st.warning("Hiç başarılı test sonucu bulunamadı.")
                        
                except Exception as e:
                    st.error(f"Grid Search hatası: {e}")