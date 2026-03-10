from collections import Counter
import math

def squared_euclidean_distance(point1, point2):
    """
    Calcule la distance au carré entre deux points.
    IMPORTANT : On ignore le dernier élément (la classe).
    """
    features1 = [float(x) for x in point1[:-1]] 
    features2 = [float(x) for x in point2[:-1]]
    
    dist = sum((x - y) ** 2 for x, y in zip(features1, features2))
    return dist

def get_majority_vote(neighbors):
    """
    neighbors : liste de tuples (distance, label)
    Retourne le label le plus fréquent.
    """
    if not neighbors:
        return None
    # On extrait juste les labels (le 2ème élément du tuple)
    votes = [label for (dist, label) in neighbors]
    
    winner = Counter(votes).most_common(1)[0][0]
    return winner

def preprocess_poker_hand(row_list):
    """
    Optimized: sorts cards by rank to assist k-NN.
    Input: [S1, R1, S2, R2, ..., Label]
    Output: [Sorted Ranks..., Suits..., Label]
    """
    label = row_list[-1]
    features = row_list[:-1]
    cards = []
    for i in range(0, 10, 2):
        suit = features[i]
        rank = features[i+1]
        cards.append((rank, suit))
    cards.sort(key=lambda x: x[0])
    sorted_ranks = [c[0] for c in cards]
    moved_suits = [c[1] for c in cards]
    return sorted_ranks + moved_suits + [label]