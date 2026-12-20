import json
from pathlib import Path

from wanda_agent.rag.retriver import retrieve_documents


# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

DATASET_PATH = (
    Path(__file__).resolve().parent
    / "wanda_agent"
    / "data"
    / "evaluation_dataset.json"
)

TOP_K_VALUES = [3, 5, 10]
SIMILARITY_THRESHOLD = 0.50


# ---------------------------------------
# LOAD DATASET
# ---------------------------------------

def load_dataset():

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ---------------------------------------
# PRECISION@K
# ---------------------------------------

def precision_at_k(retrieved_ids, relevant_ids, k):

    retrieved_at_k = retrieved_ids[:k]

    relevant_count = sum(
        1
        for chunk_id in retrieved_at_k
        if chunk_id in relevant_ids
    )

    return relevant_count / k


# ---------------------------------------
# RECALL@K
# ---------------------------------------

def recall_at_k(retrieved_ids, relevant_ids, k):

    if not relevant_ids:
        return None

    retrieved_at_k = retrieved_ids[:k]

    relevant_count = sum(
        1
        for chunk_id in retrieved_at_k
        if chunk_id in relevant_ids
    )

    return relevant_count / len(relevant_ids)


# ---------------------------------------
# MEAN RECIPROCAL RANK
# ---------------------------------------

def reciprocal_rank(retrieved_ids, relevant_ids):

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


# ---------------------------------------
# AVERAGE
# ---------------------------------------

def average(scores):

    valid_scores = [
        score
        for score in scores
        if score is not None
    ]

    if not valid_scores:
        return 0.0

    return sum(valid_scores) / len(valid_scores)


# ---------------------------------------
# MAIN EVALUATION
# ---------------------------------------

def evaluate():

    dataset = load_dataset()

    answerable_queries = [
        item
        for item in dataset
        if item["answerable"]
    ]

    unanswerable_queries = [
        item
        for item in dataset
        if not item["answerable"]
    ]

    print("\n========== RAG RETRIEVAL EVALUATION ==========\n")

    # -----------------------------------
    # ANSWERABLE QUERY EVALUATION
    # -----------------------------------

    for k in TOP_K_VALUES:

        precision_scores = []
        recall_scores = []
        mrr_scores = []

        print(f"\n\n========== K = {k} ==========")

        for item in answerable_queries:

            results = retrieve_documents(
                query=item["query"],
                top_k=k,
                min_similarity=-1.0
            )

            retrieved_ids = [
                result["chunk_id"]
                for result in results
            ]

            relevant_ids = set(
                item["relevant_chunk_ids"]
            )

            precision = precision_at_k(
                retrieved_ids,
                relevant_ids,
                k
            )

            recall = recall_at_k(
                retrieved_ids,
                relevant_ids,
                k
            )

            mrr = reciprocal_rank(
                retrieved_ids,
                relevant_ids
            )

            precision_scores.append(precision)
            recall_scores.append(recall)
            mrr_scores.append(mrr)

            # Debugging information
            print("\nQuery:", item["query"])

            print("Retrieved IDs:")
            for chunk_id in retrieved_ids:
                print(" ", chunk_id)

            print("Ground Truth IDs:")
            for chunk_id in relevant_ids:
                print(" ", chunk_id)

            print(
                "Matching IDs:",
                set(retrieved_ids) & relevant_ids
            )

            print(
                f"Precision@{k}: {precision:.4f}"
            )

            print(
                f"Recall@{k}: "
                f"{recall:.4f}"
                if recall is not None
                else f"Recall@{k}: N/A"
            )

            print(f"RR: {mrr:.4f}")

        # -----------------------------------
        # AGGREGATE METRICS
        # -----------------------------------

        print("\n---------- AGGREGATE RESULTS ----------")

        print(
            f"Precision@{k}: "
            f"{average(precision_scores):.4f}"
        )

        print(
            f"Recall@{k}: "
            f"{average(recall_scores):.4f}"
        )

        print(
            f"MRR: "
            f"{average(mrr_scores):.4f}"
        )

    # -----------------------------------
    # UNANSWERABLE QUERY EVALUATION
    # -----------------------------------

    print("\n\n========== UNANSWERABLE QUERY TEST ==========")

    rejected = 0

    for item in unanswerable_queries:

        results = retrieve_documents(
            query=item["query"],
            top_k=5,
            min_similarity=SIMILARITY_THRESHOLD
        )

        is_rejected = len(results) == 0

        if is_rejected:
            rejected += 1

        print("\nQuery:", item["query"])

        print(
            "Result:",
            "Correctly rejected"
            if is_rejected
            else "Relevant candidates returned"
        )

        if results:
            print("Top similarity:", results[0]["similarity"])

    rejection_rate = (
        rejected / len(unanswerable_queries)
        if unanswerable_queries
        else 0.0
    )

    print("\n---------- REJECTION RESULTS ----------")

    print("Correctly rejected:", rejected)

    print("Total unanswerable:", len(unanswerable_queries))

    print(
        f"Correct rejection rate: {rejection_rate:.2%}"
    )

    print("\n========== EVALUATION COMPLETED ==========\n")


if __name__ == "__main__":
    evaluate()
