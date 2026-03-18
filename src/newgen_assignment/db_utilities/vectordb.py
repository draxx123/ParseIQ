import chromadb

def chroma_insertion(chunks, embeddings):
    """
        Function to store Chunks in
        Vector Database which in this case is
        chromadb.
    """
    client = chromadb.HttpClient(host='localhost', port=8000)
    collection_name = "document_chunks_final"

    try:
        client.delete_collection(name=collection_name)
        print(f"Old '{collection_name}' collection deleted. Starting fresh!")
    except Exception:
        print(f"No existing collection found. Creating '{collection_name}'.")

    collection = client.create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={"hnsw:space": "ip"}
    )

    print("Starting data insertion...")

    batch_size = 50 
    
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]

        batch_embeddings = [
            [float(num) for num in e] 
            for e in embeddings[i : i + len(batch_chunks)]
        ]

        batch_metadatas = []
        for c in batch_chunks:
            safe_meta = {}
            for key, value in c.get("metadata", {}).items():
                if isinstance(value, (str, int, float, bool)):
                    safe_meta[key] = value
                else:
                    safe_meta[key] = str(value)
            batch_metadatas.append(safe_meta)

        collection.add(
            ids=[f"chunk_{j}" for j in range(i, i + len(batch_chunks))],
            embeddings=batch_embeddings,
            documents=[c["text"] for c in batch_chunks],
            metadatas=batch_metadatas
        )

        print(f"Inserted batch {i} to {i + len(batch_chunks) - 1}")

    print("All document chunks successfully saved to the database!")
    
    return collection
