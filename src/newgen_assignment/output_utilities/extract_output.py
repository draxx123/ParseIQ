
def output_extract(embedding_model, 
                   query, 
                   collection):
    """
        Function to retrieve query output from
        vector DB.
    """

    query_embedding = embedding_model.encode([query],
                                            normalize_embeddings=True)

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=5,
        where={"block_type": "text"}
    )

    return results