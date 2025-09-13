import os
import shutil
from typing import List
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import streamlit as st


# Chroma veritabanı kayıt yolu
CHROMA_DB_PATH = os.path.join(os.getcwd(), "chroma_db")

def save_to_chroma(chunks, metadata_list, embeddings_model, collection_name="documents"):
    vectordb = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings_model,
        persist_directory=CHROMA_DB_PATH,
        collection_name=collection_name,
        metadatas=metadata_list
    )
    vectordb.persist()
    return vectordb


def load_chroma(embeddings_model: HuggingFaceEmbeddings, collection_name: str = "documents"):
    vectordb = Chroma(
        persist_directory = CHROMA_DB_PATH,
        embedding_function = embeddings_model,
        collection_name = collection_name
    )
    return vectordb

def get_user_files(vectordb, user_id: str) -> list[str]:
    all_docs = vectordb._collection.get(include=["metadatas"], where={"user_id": user_id})
    
    filenames = set()
    metadatas = all_docs.get("metadatas") or []  # None ise boş listeye dön
    # documents genellikle gerekmez sadece metadatas yeterli
    for md in metadatas:
        if md and isinstance(md, dict):
            filename = md.get("filename")
            if filename:
                filenames.add(filename)
    return list(filenames)


def reset_chroma():
    """Chroma veritabanını sıfırlar."""
    try:
        # Önce tüm ChromaDB bağlantılarını kapatmaya çalış
        import gc
        gc.collect()
        
        # ChromaDB client'ı varsa kapat ve reset et
        try:
            import chromadb
            client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
            # Tüm collection'ları listele ve sil
            collections = client.list_collections()
            for collection in collections:
                try:
                    client.delete_collection(collection.name)
                    print(f"Collection silindi: {collection.name}")
                except Exception as e:
                    print(f"Collection silinemedi {collection.name}: {e}")
            client.reset()
            client.close()
            print("ChromaDB client kapatıldı ve reset edildi.")
        except Exception as e:
            print(f"ChromaDB client kapatılamadı: {e}")
        
        if os.path.exists(CHROMA_DB_PATH):
            # Windows'ta dosya kilidini kaldırmaya çalış
            import time
            time.sleep(2)  # Biraz daha uzun bekleme
            
            # Dosyaları tek tek silmeye çalış
            for root, dirs, files in os.walk(CHROMA_DB_PATH, topdown=False):
                for file in files:
                    try:
                        file_path = os.path.join(root, file)
                        # Windows'ta dosya izinlerini değiştir
                        try:
                            os.chmod(file_path, 0o777)
                        except:
                            pass  # Windows'ta chmod çalışmayabilir
                        os.remove(file_path)
                        print(f"Dosya silindi: {file_path}")
                    except Exception as e:
                        print(f"Dosya silinemedi: {file_path}, Hata: {e}")
                
                for dir in dirs:
                    try:
                        dir_path = os.path.join(root, dir)
                        os.rmdir(dir_path)
                        print(f"Klasör silindi: {dir_path}")
                    except Exception as e:
                        print(f"Klasör silinemedi: {dir_path}, Hata: {e}")
            
            # Ana klasörü sil
            try:
                os.rmdir(CHROMA_DB_PATH)
                print("Ana klasör silindi.")
            except Exception as e:
                print(f"Ana klasör silinemedi: {e}")
            
            # Yeni klasör oluştur
            os.makedirs(CHROMA_DB_PATH, exist_ok=True)
            print(f"Chroma veritabanı sıfırlandı: {CHROMA_DB_PATH}")
            
        else:
            print("Chroma veritabanı bulunamadı, yeni oluşturuluyor...")
            os.makedirs(CHROMA_DB_PATH, exist_ok=True)
            
    except Exception as e:
        print(f"Veritabanı sıfırlama hatası: {e}")
        # Hata durumunda yeni klasör oluşturmayı dene
        try:
            os.makedirs(CHROMA_DB_PATH, exist_ok=True)
            print("Yeni klasör oluşturuldu.")
        except Exception as create_error:
            print(f"Yeni klasör oluşturulamadı: {create_error}")