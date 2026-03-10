import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os

def autolabel_bars(rects, ax, is_percent=False):
    """
    Attach a text label above each bar in *rects*, displaying its height.
    """
    for rect in rects:
        height = rect.get_height()
        label = f'{height:.2%}' if is_percent else f'{height:.1f}s'
        ax.annotate(label,
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=9)

def plot_performance_breakdown(results_csv='benchmark_results.csv'):
    """
    Graphe 1 : Final detailed Map vs Reduce analysis.
    Mimics the exact detail from the original 'generate_plots_custom.py'.
    """
    if not os.path.exists(results_csv):
        print("Warning: benchmark_results.csv missing. Using historical benchmark data.")
        labels = ['1 Map', '2 Maps', '4 Maps']
        time_map = [18.33, 6.30, 6.29]
        time_reduce = [1.83, 8.43, 16.84]
        time_total = [20.16, 14.73, 23.13]
    else:
        df = pd.read_csv(results_csv)
        k_val = df['k'].unique()[0]
        df_k = df[df['k'] == k_val].sort_values('Partitions')
        labels = [f"Map x{p}" for p in df_k['Partitions']]
        time_map = df_k['MapTime'].tolist()
        time_reduce = df_k['ReduceTime'].tolist()
        time_total = (df_k['MapTime'] + df_k['ReduceTime']).tolist()

    plt.figure(figsize=(11, 7))
    ind = np.arange(len(labels))
    width = 0.55
    
    p1 = plt.bar(ind, time_map, width, color='#4CAF50', label='Phase MAP (Calcul Distances)')
    p2 = plt.bar(ind, time_reduce, width, bottom=time_map, color='#FF9800', label='Phase REDUCE (Tri & Shuffle)')
    
    plt.ylabel('Temps (secondes)', fontsize=12)
    plt.title('Performance MapReduce (Local) : Gain Map vs Coût Reduce', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(ind, labels, fontsize=11)
    plt.legend(frameon=True, shadow=True)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Annotations intra-bar and total
    for i in range(len(time_map)):
        plt.text(i, time_map[i]/2, f"{time_map[i]:.1f}s", ha='center', color='white', fontweight='bold', fontsize=10)
        plt.text(i, time_map[i] + time_reduce[i] + 0.5, f"Total: {time_total[i]:.1f}s", ha='center', fontweight='bold', color='#333')

    plt.tight_layout()
    plt.savefig('plot_1_performance_detail.png')
    print(">>> Plot saved: plot_1_performance_detail.png")

def plot_accuracy_comparison():
    """
    Graphe 2 : Detailed accuracy comparison with specific percentage labels.
    """
    k_values = ['k=1', 'k=3', 'k=5', 'k=7']
    acc_standard = [0.49, 0.50, 0.52, 0.53]
    acc_optimized = [0.60, 0.61, 0.62, 0.64]
    
    plt.figure(figsize=(11, 7))
    x = np.arange(len(k_values))
    width = 0.35
    
    ax = plt.gca()
    rects1 = ax.bar(x - width/2, acc_standard, width, label='Standard (Papier)', color='#9E9E9E')
    rects2 = ax.bar(x + width/2, acc_optimized, width, label='Optimisé (Notre Solution)', color='#2196F3')
    
    plt.ylabel('Précision (Accuracy)', fontsize=12)
    plt.title('Impact du Preprocessing (Tri des Rangs) sur la Classification', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(x, k_values, fontsize=11)
    plt.ylim(0, 0.8)
    plt.legend(loc='upper left', frameon=True, shadow=True)
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    
    autolabel_bars(rects1, ax, is_percent=True)
    autolabel_bars(rects2, ax, is_percent=True)
    
    plt.tight_layout()
    plt.savefig('plot_2_accuracy_detail.png')
    print(">>> Plot saved: plot_2_accuracy_detail.png")

def plot_k_tuning_advanced():
    """
    Graphe 3 : Advanced k-tuning with shaded regions and annotations.
    """
    k_values = [1, 3, 5, 7]
    acc_optimized = [0.60, 0.61, 0.62, 0.64]
    
    plt.figure(figsize=(11, 7))
    plt.plot(k_values, acc_optimized, marker='o', markersize=8, linewidth=2.5, color='#9C27B0', label='Optimized Accuracy')
    plt.fill_between(k_values, acc_optimized, 0.5, alpha=0.1, color='#9C27B0')
    
    plt.annotate(f'Meilleur: k=7 ({max(acc_optimized):.0%})', 
                 xy=(7, 0.64), xytext=(5.5, 0.68),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=2),
                 fontsize=11, fontweight='bold')
    
    plt.xlabel('Valeur de k (Nombre de voisins)', fontsize=12)
    plt.ylabel('Précision (Accuracy)', fontsize=12)
    plt.title('Hyperparamétrage : Sensibilité de la Précision à k', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(k_values)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.ylim(0.5, 0.75)
    
    plt.tight_layout()
    plt.savefig('plot_3_k_tuning_detail.png')
    print(">>> Plot saved: plot_3_k_tuning_detail.png")

def plot_heatmap_matrix(results_csv='benchmark_results.csv'):
    """
    Graphe 4 : Heatmap matrix for multi-dimensional performance view.
    """
    if not os.path.exists(results_csv):
        data = {
            'Partitions': [1, 2, 4, 1, 2, 4, 1, 2, 4, 1, 2, 4],
            'k': [1, 1, 1, 3, 3, 3, 5, 5, 5, 7, 7, 7],
            'TotalTime': [18.0, 16.4, 23.1, 12.1, 13.7, 20.8, 19.6, 17.1, 21.2, 13.6, 15.5, 21.4]
        }
        df = pd.DataFrame(data)
    else:
        df = pd.read_csv(results_csv)
        df['TotalTime'] = df['MapTime'] + df['ReduceTime']

    # Use pivot_table instead of pivot to handle duplicates (averages RDD and DataFrame for the heatmap)
    pivot_df = pd.pivot_table(df, index='k', columns='Partitions', values='TotalTime', aggfunc='mean')
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(pivot_df, annot=True, fmt=".1f", cmap="RdYlGn_r", linewidths=.5, cbar_kws={'label': 'Temps Total (s)'})
    plt.title('Matrice de Performance : Temps d\'Exécution vs (k, #Maps)', fontsize=14, fontweight='bold', pad=20)
    plt.ylabel('Paramètre k', fontsize=12)
    plt.xlabel('Configuration Système (#Maps)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('plot_4_heatmap_detail.png')
    print(">>> Plot saved: plot_4_heatmap_detail.png")

if __name__ == "__main__":
    try:
        sns.set_theme(style="whitegrid", palette="muted")
    except:
        plt.style.use('ggplot')

    plot_performance_breakdown()
    plot_accuracy_comparison()
    plot_k_tuning_advanced()
    plot_heatmap_matrix()
    
    print("\n>>> All high-detail visualizations generated successfully.")
