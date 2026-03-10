import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


# Précision (Accuracy) pour la version Optimisée (Tri des cartes)
k_values = [1, 3, 5, 7]
accuracies = [0.60, 0.62, 0.62, 0.67]  # Lecture de tes résultats

# Matrice des TEMPS TOTAL (k en lignes, Maps en colonnes)
# Lignes : k=1, k=3, k=5, k=7
# Colonnes : 1 Map, 2 Maps, 4 Maps
# Données relevées sur ton image 'image_feff45.png' (Dernière capture)
time_matrix = [
    [18.01, 16.38, 23.12], # k=1
    [12.11, 13.73, 20.77], # k=3
    [19.63, 17.15, 21.16], # k=5
    [13.62, 15.52, 21.42]  # k=7
]

maps_labels = ['1 Map', '2 Maps', '4 Maps']

# ==========================================
# 2. GÉNÉRATION DES GRAPHIQUES AVANCÉS
# ==========================================

def plot_k_tuning():
    """
    Graphe 3 : Analyse de sensibilité de k
    Montre le gain marginal de précision.
    """
    plt.figure(figsize=(8, 5))
    
    # Courbe avec marqueurs
    plt.plot(k_values, accuracies, marker='o', linestyle='-', color='#9C27B0', linewidth=2, markersize=8)
    
    # Zone de "gain"
    plt.fill_between(k_values, accuracies, 0.50, color='#E1BEE7', alpha=0.3)
    
    plt.title("Hyperparamétrage : Impact de k sur la Précision", fontsize=14, fontweight='bold')
    plt.xlabel("Valeur de k (Nombre de voisins)", fontsize=12)
    plt.ylabel("Précision (Accuracy)", fontsize=12)
    plt.ylim(0.50, 0.70) # Zoom sur la zone intéressante
    plt.xticks(k_values)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Annotation du meilleur point
    best_acc = max(accuracies)
    best_k = k_values[accuracies.index(best_acc)]
    plt.annotate(f'Meilleur: k={best_k} ({best_acc:.0%})', 
                 xy=(best_k, best_acc), 
                 xytext=(best_k-1, best_acc+0.02),
                 arrowprops=dict(facecolor='black', shrink=0.05))

    plt.tight_layout()
    plt.savefig('plot_3_k_tuning.png')
    print(">>> Graphe 3 généré : plot_3_k_tuning.png")
    plt.show()

def plot_performance_heatmap():
    """
    Graphe 4 : Heatmap de performance
    Identifie la zone la plus rapide (Sweet Spot).
    """
    plt.figure(figsize=(8, 6))
    
    # Conversion en DataFrame pour Seaborn
    df_heatmap = pd.DataFrame(time_matrix, index=[f"k={k}" for k in k_values], columns=maps_labels)
    
    # Création de la Heatmap
    # cmap="YlGnBu" (Jaune vers Bleu) -> Plus c'est bleu, plus c'est lent
    # annot=True -> Affiche les valeurs dans les cases
    sns.heatmap(df_heatmap, annot=True, fmt=".1f", cmap="RdYlGn_r", linewidths=.5, cbar_kws={'label': 'Temps (secondes)'})
    
    plt.title("Matrice de Performance (Temps d'exécution)", fontsize=14, fontweight='bold')
    plt.ylabel("Paramètre k", fontsize=12)
    plt.xlabel("Configuration Système (#Maps)", fontsize=12)
    
    plt.tight_layout()
    plt.savefig('plot_4_heatmap.png')
    print(">>> Graphe 4 généré : plot_4_heatmap.png")
    plt.show()

# ==========================================
# 3. LANCEMENT
# ==========================================
if __name__ == "__main__":
    # Configuration du style
    try:
        sns.set_theme(style="whitegrid")
    except:
        plt.style.use('ggplot')

    plot_k_tuning()
    plot_performance_heatmap()