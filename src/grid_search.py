import pandas as pd
import itertools
from typing import Dict, Any
from src.evaluation import run_evaluation
import streamlit as st
from time import sleep, time
import tiktoken

# === Token hesaplama ===
def count_tokens(text: str, model_name: str = "gpt-3.5-turbo") -> int:
    try:
        enc = tiktoken.encoding_for_model(model_name)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text or ""))

def df_total_tokens(df: pd.DataFrame, model_name: str, input_columns=['query','context']) -> int:
    """
    DataFrame'deki belirtilen sütunların toplam token sayısını hesaplar.
    """
    total_tokens = 0
    for col in input_columns:
        if col in df.columns:
            total_tokens += df[col].fillna("").apply(lambda x: count_tokens(str(x), model_name)).sum()
    return total_tokens

# === Rate Limiter ===
class ModelRateLimiter:
    def __init__(self, limits: Dict[str, int]):
        """
        limits: { model_name: tokens_per_minute }
        """
        self.limits = limits
        self.usage = {model: [] for model in limits}  # (timestamp, tokens)

    def check_and_wait(self, model: str, tokens: int):
        """
        Son 60 saniyedeki token kullanımını kontrol eder. Limit aşılırsa bekler.
        """
        if model not in self.limits:
            return

        limit = self.limits[model]
        window = 60

        while True:
            now = time()
            # 60 saniyeden eski kayıtları temizle
            self.usage[model] = [(tstamp, tkn) for tstamp, tkn in self.usage[model] if now - tstamp < window]
            used_tokens = sum(tkn for _, tkn in self.usage[model])

            if used_tokens + tokens <= limit:
                self.usage[model].append((now, tokens))
                break
            else:
                sleep_time = max(1, window - (now - self.usage[model][0][0]))
                print(f"[Limiter:{model}] Token limiti aşıldı. {sleep_time:.1f}s bekleniyor...")
                sleep(sleep_time)

# === Rate Limiter ayarları ===
rate_limiter = ModelRateLimiter({
    "llama3-70b-8192": 6000,
    "Meta-Llama-3.3-70B-Instruct": 6000,
})

# === Grid Search ===
def run_grid_search(df: pd.DataFrame, user_id: str) -> Dict[str, Any]:
    param_grid = {
        'top_k': [5, 10, 15],
        'search_type': ['similarity'],
        'score_threshold': [0.0],
        'use_mmr': [False],
        'use_reranker': [False, True],
        'reranker_top_n': [None, 1, 3, 5],
        'rag_qa_model': ['llama3.1:8b'],
        'rag_temperature': [0.0, 0.5, 1.0],
        'rag_eval_model': ['llama3-70b-8192'],
        'use_sub_queries': [False, True],
        'sub_queries_value': [None, 1, 2, 3],
        'reranker_model_name': ['cross-encoder/ms-marco-MiniLM-L-6-v2']
    }

    param_grid = {k: v for k, v in param_grid.items() if v}
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combinations = list(itertools.product(*param_values))
    
    # Filtrele: use_reranker=False iken reranker_top_n!=None olmasın
    valid_combinations = []
    for combo in combinations:
        params = dict(zip(param_names, combo))
        
        # Eğer use_reranker=False ise sadece None olmalı
        if not params['use_reranker'] and params['reranker_top_n'] is not None:
            continue
        # Eğer use_reranker=True ise None olmamalı
        if params['use_reranker'] and params['reranker_top_n'] is None:
            continue
        
        # Eğer use_sub_queries=False ise sadece None olmalı
        if not params['use_sub_queries'] and params['sub_queries_value'] is not None:
            continue
        # Eğer use_sub_queries=True ise None olmamalı
        if params['use_sub_queries'] and params['sub_queries_value'] is None:
            continue

        valid_combinations.append(combo)

    st.info(f"Toplam {len(valid_combinations)} kombinasyon test edilecek")
    all_results = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, combo in enumerate(valid_combinations):
        params = dict(zip(param_names, combo))

        # Model alternatifi
        if i % 2 == 0:
            params['rag_eval_model'] = 'llama3-70b-8192'
        else:
            params['rag_eval_model'] = 'Meta-Llama-3.3-70B-Instruct'


        # Status update
        status_text.text(f"Test {i+1}/{len(valid_combinations)}: {params}")
        progress_bar.progress((i + 1) / len(valid_combinations))

        try:
            eval_df, scores = run_evaluation(
                df=df,
                user_id=user_id,
                top_k=params['top_k'],
                use_mmr=params['use_mmr'],
                search_type=params['search_type'],
                score_threshold=params['score_threshold'],
                use_reranker=params['use_reranker'],
                reranker_top_n=params['reranker_top_n'],
                selected_files=None,
                rag_qa_model=params['rag_qa_model'],
                rag_temperature=params['rag_temperature'],
                rag_eval_model=params['rag_eval_model'],
                use_sub_queries=params['use_sub_queries'],
                sub_queries_value=params['sub_queries_value'],
                reranker_model_name=params['reranker_model_name']
            )

            result = {
                'params': params,
                'scores': scores,
                'eval_df': eval_df,
                'status': 'success'
            }

        except Exception as e:
            result = {
                'params': params,
                'scores': {},
                'eval_df': None,
                'status': 'error',
                'error': str(e)
            }

        all_results.append(result)

    progress_bar.progress(1.0)
    status_text.text("✅ Grid Search tamamlandı!")

    # Başarılı ve başarısız testleri ayır
    successful_tests = [r for r in all_results if r['status'] == 'success']
    failed_tests = [r for r in all_results if r['status'] == 'error']

    results_data = []
    for result in successful_tests:
        row = {}
        for key, value in result['params'].items():
            row[f'param_{key}'] = value
        for key, value in result['scores'].items():
            row[f'score_{key}'] = value
        results_data.append(row)

    results_df = pd.DataFrame(results_data) if results_data else pd.DataFrame()

    return {
        'all_results': all_results,
        'successful_tests': successful_tests,
        'failed_tests': failed_tests,
        'results_df': results_df,
        'total_tests': len(all_results),
        'successful_count': len(successful_tests),
        'failed_count': len(failed_tests)
    }
    

def get_best_results(results_df: pd.DataFrame, metric: str = 'context_precision') -> pd.Series:
    """
    Belirli bir metrik için en iyi sonucu döndürür
    
    Args:
        results_df: Grid search sonuçları DataFrame'i
        metric: Optimize edilecek metrik adı
    
    Returns:
        pd.Series: En iyi sonuç satırı
    """
    score_col = f'score_{metric}'
    if score_col in results_df.columns:
        return results_df.loc[results_df[score_col].idxmax()]
    return pd.Series()

def export_results_to_csv(results_df: pd.DataFrame, filename: str = None) -> str:
    """
    Sonuçları CSV olarak export eder
    
    Args:
        results_df: Sonuçlar DataFrame'i
        filename: Dosya adı (opsiyonel)
    
    Returns:
        str: Kaydedilen dosya yolu
    """
    if filename is None:
        from datetime import datetime
        filename = f"grid_search_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    results_df.to_csv(filename, index=False)
    return filename
