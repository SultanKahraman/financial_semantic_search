
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path

def plot_training_results():
    """
    Generate training plots from the recorded training history.
    (Reconstructed from training logs since TensorBoard was not enabled)
    """
    # Data from successful training runs
    epochs = [1, 2, 3]
    
    # Sentence-BERT Results (Fine-Tuned)
    sbert_train_loss = [0.2675, 0.1301, 0.0818]
    sbert_val_loss = [0.2068, 0.1599, 0.1436]
    
    # FinBERT Results (Fine-Tuned)
    finbert_train_loss = [0.2511, 0.0789, 0.0408]
    finbert_val_loss = [0.1709, 0.1471, 0.1419]
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams.update({'font.size': 12})
    
    # 1. Training Loss Comparison
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, sbert_train_loss, 'b-o', label='SBERT (Train)', linewidth=2)
    plt.plot(epochs, finbert_train_loss, 'r-s', label='FinBERT (Train)', linewidth=2)
    plt.title('Training Loss Comparison', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Triplet Loss', fontsize=12)
    plt.legend()
    plt.xticks(epochs)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Save
    output_dir = Path("plots")
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / "training_loss_comparison.png", dpi=300, bbox_inches='tight')
    print(f"Saved {output_dir / 'training_loss_comparison.png'}")
    
    # 2. Validation Loss Comparison
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, sbert_val_loss, 'b-o', label='SBERT (Val)', linewidth=2)
    plt.plot(epochs, finbert_val_loss, 'r-s', label='FinBERT (Val)', linewidth=2)
    plt.title('Validation Loss Comparison', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Triplet Loss', fontsize=12)
    plt.legend()
    plt.xticks(epochs)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Save
    plt.savefig(output_dir / "validation_loss_comparison.png", dpi=300, bbox_inches='tight')
    print(f"Saved {output_dir / 'validation_loss_comparison.png'}")
    
    # 3. Model Performance Summary (Bar Chart) - 5-seed averages
    metrics = {
        'Model': ['Base SBERT', 'Base FinBERT', 'SBERT FT', 'FinBERT FT'],
        'MRR': [0.6181, 0.6167, 0.7390, 0.7443],
        'P@5': [0.4060, 0.4188, 0.6152, 0.6354]
    }
    df = pd.DataFrame(metrics)
    
    plt.figure(figsize=(10, 6))
    # Melt for grouped bar chart
    df_melted = df.melt(id_vars='Model', var_name='Metric', value_name='Score')
    
    sns.barplot(data=df_melted, x='Model', y='Score', hue='Metric', palette="viridis")
    plt.title('Final Model Performance Comparison', fontsize=14)
    plt.ylim(0, 1.0)
    plt.grid(True, axis='y', linestyle='--', alpha=0.3)
    
    # Save
    plt.savefig(output_dir / "model_performance.png", dpi=300, bbox_inches='tight')
    print(f"Saved {output_dir / 'model_performance.png'}")

if __name__ == "__main__":
    plot_training_results()
