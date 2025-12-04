import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def generate_embeddings(text_list: list[str]) -> np.ndarray:
    """
    Generates numerical embeddings (vectors) for a list of strings using
    the TF-IDF (Term Frequency-Inverse Document Frequency) method.

    TF-IDF is a statistical measure used to evaluate how important a word
    is to a document in a collection or corpus. It is a common, lightweight
    method for converting text into vectors.

    Args:
        text_list: A list of strings (documents) for which to generate embeddings.

    Returns:
        A NumPy array where each row represents the embedding vector for the
        corresponding input string.
    """
    if not text_list:
        print("Input list is empty. Returning empty array.")
        return np.array([])

    # 1. Initialize the Vectorizer
    # TfidfVectorizer learns the vocabulary and calculates the TF-IDF weights.
    vectorizer = TfidfVectorizer(stop_words='english')

    try:
        # 2. Fit and Transform the text data
        # fit() learns the vocabulary from the text_list.
        # transform() converts the text into a sparse TF-IDF matrix.
        tfidf_matrix = vectorizer.fit_transform(text_list)

        # 3. Convert the sparse matrix to a dense NumPy array
        # This dense array is the final embedding output.
        embedding_array = tfidf_matrix.toarray()

        print(f"Successfully generated embeddings for {len(text_list)} texts.")
        print(f"Embedding Shape: {embedding_array.shape}")
        
        return embedding_array

    except Exception as e:
        print(f"An error occurred during embedding generation: {e}")
        return np.array([])


# --- Example Usage ---
if __name__ == "__main__":
    # Input data: a list of sentences (documents)
    documents = [
        "The quick brown fox jumps over the lazy dog.",
        "A lazy dog is sleeping near the river.",
        "The fox is quick, and the dog is lazy."
    ]

    # Generate the embeddings
    embeddings = generate_embeddings(documents)

    # Display the results
    if embeddings.size > 0:
        print("\n--- Generated Embeddings (NumPy Array) ---")
        print(embeddings)

        # Interpretation:
        # Each row is the vector for one sentence.
        # Each column corresponds to a unique word in the vocabulary (excluding stop words).
        feature_names = TfidfVectorizer(stop_words='english').fit(documents).get_feature_names_out()
        print("\n--- Feature/Word Index Map (Partial) ---")
        # Show first 5 features for context
        print(feature_names[:5], "...")
        print(f"\nExample: The vector for the first document has {embeddings.shape[1]} dimensions.")
