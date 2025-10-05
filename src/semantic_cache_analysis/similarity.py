import pandas as pd
import itertools
from sklearn.metrics.pairwise import cosine_similarity
from .embedding_models import EmbeddingModel
from typing import List

def calculate_similarity_matrix(df: pd.DataFrame, embedding_model: EmbeddingModel, query_col: str = 'query', output_col: str = 'output') -> pd.DataFrame:
    """
    Calculates the similarity matrix for all pairs of queries in a DataFrame.

    Args:
        df: A pandas DataFrame with at least 'query' and 'output' columns.
        embedding_model: An instance of a class that inherits from EmbeddingModel.
        query_col: The name of the column containing the queries.
        output_col: The name of the column containing the outputs.

    Returns:
        A new DataFrame with columns:
        - index
        - cached_query
        - new_query
        - score
        - cached_output
        - expected_output
    """
    if query_col not in df.columns or output_col not in df.columns:
        raise ValueError(f"Input DataFrame must contain '{query_col}' and '{output_col}' columns.")

    # Ensure unique queries and map them to their outputs
    unique_queries_df = df.drop_duplicates(subset=[query_col])
    query_to_output = pd.Series(unique_queries_df[output_col].values, index=unique_queries_df[query_col]).to_dict()

    queries: List[str] = list(query_to_output.keys())

    # Embed all unique queries at once
    embeddings = embedding_model.embed(queries)

    # Calculate the full similarity matrix
    similarity_matrix = cosine_similarity(embeddings)

    # Create all possible pairs of queries
    query_pairs = list(itertools.product(queries, repeat=2))

    results = []
    for i, (q1, q2) in enumerate(query_pairs):
        idx1 = queries.index(q1)
        idx2 = queries.index(q2)
        score = similarity_matrix[idx1, idx2]

        # Avoid perfect self-similarity unless it's a true duplicate in the original data sense
        if q1 == q2 and round(score, 8) == 1.0:
            continue

        results.append({
            "cached_query": q1,
            "new_query": q2,
            "score": score,
            "cached_output": query_to_output[q1],
            "expected_output": query_to_output[q2]
        })

    result_df = pd.DataFrame(results)
    result_df = result_df.reset_index(drop=True).rename(columns={'index': 'original_index'})
    result_df.index.name = 'index'

    return result_df