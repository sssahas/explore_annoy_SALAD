import os
import json
import re
from annoy import AnnoyIndex
from sentence_transformers import SentenceTransformer

# --- setup ---
MD_FILE = "kb/test_data.md"
INDEX_FILE = "sal_drugs_table.ann"
MAPPING_FILE = "id_to_name_table.json"
MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_DIMENSION = 384
N_TREES = 10
SEARCH_K = 2


def setup_index():
    print("Starting one-time setup to build the index from the table...")
    drug_names = []
    with open(MD_FILE, "r") as f:
        lines = f.readlines()
    data_lines = lines[2:]
    for line in data_lines:
        line = line.strip()
        parts = [part.strip() for part in line.split("|")]
        if len(parts) >= 4:
            main_drug = parts[1]
            confused_with = parts[3]

            if main_drug and main_drug != "Not specified":
                # Remove "Tall Man Letters" for a cleaner, more phonetic embedding
                clean_main_drug = re.sub(
                    r"([a-z])([A-Z])([a-z]+)", r"\1\2\3", main_drug
                )
                drug_names.append(clean_main_drug.replace(" ", ""))

            if confused_with and confused_with != "Not specified":
                # Handle multiple confused-with drugs
                confused_list = [c.strip() for c in confused_with.split(",")]
                for c_drug in confused_list:
                    clean_confused_drug = re.sub(
                        r"([a-z])([A-Z])([a-z]+)", r"\1\2\3", c_drug
                    )
                    drug_names.append(clean_confused_drug.replace(" ", ""))

    unique_drug_names = list(set(drug_names))

    if not unique_drug_names:
        print("No drug names found in the markdown file after parsing.")
        return

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(unique_drug_names)
    annoy_index = AnnoyIndex(VECTOR_DIMENSION, "angular")
    id_to_name_mapping = {}
    for i, (name, vec) in enumerate(zip(unique_drug_names, embeddings)):
        annoy_index.add_item(i, vec)
        id_to_name_mapping[i] = name

    annoy_index.build(N_TREES)
    annoy_index.save(INDEX_FILE)

    with open(MAPPING_FILE, "w") as f:
        json.dump(id_to_name_mapping, f)

    print(f"Setup complete. Index saved to {INDEX_FILE} and mapping to {MAPPING_FILE}")


def find_sal_drug(query_name):
    try:
        loaded_index = AnnoyIndex(VECTOR_DIMENSION, "angular")
        loaded_index.load(INDEX_FILE)
        with open(MAPPING_FILE, "r") as f:
            id_to_name_mapping = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        return "Error: Please run setup_index() first."

    model = SentenceTransformer(MODEL_NAME)
    query_vector = model.encode(query_name)
    query_vector_norm = query_vector / (sum(query_vector**2) ** 0.5)
    nearest_item_ids, distances = loaded_index.get_nns_by_vector(
        query_vector_norm, SEARCH_K, include_distances=True
    )
    sal_drugs = []
    for i, item_id in enumerate(nearest_item_ids):
        if distances[i] > 0.1:
            sal_drug_name = id_to_name_mapping[str(item_id)]
            sal_drugs.append(sal_drug_name)

    if sal_drugs:
        return ", ".join(sal_drugs)
    else:
        return "No look-alike/sound-alike drug found."


if __name__ == "__main__":
    setup_index()
    print("Searching for look-alike/sound-alike drugs...")
    query_drugs = ["prednisone", "hydralazine", "Oxycodone","levet*racetam"]

    for drug in query_drugs:
        result = find_sal_drug(drug)
        print(f"User input: '{drug}'")
        print(f"Results: '{result}'")
