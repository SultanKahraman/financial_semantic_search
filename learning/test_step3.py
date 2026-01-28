import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.twitter_finance import load_twitter_finance_data
from data.triplet_generator import TripletGenerator

print("=== LOADING DATASET ===")
dataset = load_twitter_finance_data()

print("\n=== CREATING TRIPLET GENERATOR ===")
generator = TripletGenerator(
    texts=dataset.train["text"].tolist()[:500],
    labels=dataset.train["label"].tolist()[:500],
    seed=42
)

print("\n=== GENERATING 5 TRIPLETS ===")
triplets = generator.generate_triplets(n_triplets=5)

for i, t in enumerate(triplets):
    print(f"\n{'='*60}")
    print(f"TRIPLET {i+1}")
    print(f"{'='*60}")
    print(f"ANCHOR   [Topic {t.anchor_label}]: {t.anchor[:70]}...")
    print(f"POSITIVE [Topic {t.positive_label}]: {t.positive[:70]}...")
    print(f"NEGATIVE [Topic {t.negative_label}]: {t.negative[:70]}...")

    if t.anchor_label == t.positive_label:
        print("✅ Anchor and Positive have SAME topic")
    else:
        print("❌ ERROR")
    
    if t.anchor_label != t.negative_label:
        print("✅ Anchor and Negative have DIFFERENT topics")
    else:
        print("❌ ERROR")

print("\n✅ Triplet generation working!")