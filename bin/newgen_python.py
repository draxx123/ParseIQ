import os
import glob
import warnings
import logging
from PIL import Image
from sentence_transformers import SentenceTransformer
from newgen_assignment.image_text_utilities.block_identify import (
    model_download,
    detect_layout
)

from newgen_assignment.image_text_utilities.text_extract import \
    extract_text_from_block

from newgen_assignment.db_utilities.vectordb import chroma_insertion

from newgen_assignment.output_utilities.extract_output import \
    output_extract

logging.basicConfig(level=logging.INFO,
                    format='%(levelname)s:%(message)s'
                   )

def newgen_python():

    logging.info("Process Started.")

    warnings.filterwarnings('ignore')

    DATA_PATH = os.path.join(os.getcwd(),"data\examples")

    print(DATA_PATH)

    # DATA_PATH = r"C:\Users\Varishth\Downloads\newgen_assignment\examples"

    image_files = glob.glob(os.path.join(DATA_PATH, "*.jpg"))

    documents = []

    for img_path in image_files:
        image = Image.open(img_path)

        documents.append({
            "doc_id": os.path.basename(img_path).split("_")[0],
            "page_id": img_path,
            "image": image
        })
    
    logging.info(f"Loaded {len(documents)} document pages")

    logging.info("Chunking Process Started.")

    chunks = []

    chunk_id = 0

    model = model_download()

    logging.info("Model Loaded Successfully")

    for image_path in image_files:

        layout, image = detect_layout(image_path,model)

        doc_id = os.path.basename(image_path)

        for block in layout:

            text = extract_text_from_block(image, block)

            if len(text) < 50:
                continue

            chunk = {
                "text": text,
                "metadata": {
                    "document_id": doc_id,
                    "chunk_id": chunk_id,
                    "block_type": block.type
                }
            }

            chunks.append(chunk)

            chunk_id += 1


    logging.info("Chunking Process completed.")

    logging.info("Embedding Process started.")

    texts = [chunk["text"] for chunk in chunks]

    embedding_model = SentenceTransformer("multi-qa-mpnet-base-dot-v1")

    embeddings = embedding_model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    logging.info("Embedding getting stored in Vector DB.")

    collection = chroma_insertion(chunks,embeddings)

    logging.info("Vector DB stored completedly.")

    query = input("What is question that you want to ask?")

    results = output_extract(embedding_model, query, collection)

    logging.info(f"Result is: {results}")
    
    metadatas = results["metadatas"]
    documents = results["documents"]

    for meta, text in zip(metadatas[0], documents[0]):
        print("Metadata is:")
        print(meta)
        print("Output text is:")
        print(text)
        print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    newgen_python()
    