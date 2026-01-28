import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.twitter_finance import load_twitter_finance_data

print("=== LOADING DATASET ===")
print("This may take a minute (downloading)...")

dataset = load_twitter_finance_data()

print(f"\n=== DATASET LOADED ===")
print(f"Train sample: {len(dataset.train)}")
print(f"Validation sample: {len(dataset.validation)}")
print(f"Test sample: {len(dataset.test)}")
print(f"Number of topics: {dataset.num_topics}")

print(f"\n=== TOPIC LABELS ===")
for id, name in dataset.topic_labels.items():
    print(f"{id}: {name}")

print(f"\n=== SAMPLE DATA ===")
for i in range(5):
    row = dataset.train.iloc[i]
    print(f"[{row['topic_name']}] {row['text'][:70]}...")

print("\n✅ Dataset loaded successfully!")