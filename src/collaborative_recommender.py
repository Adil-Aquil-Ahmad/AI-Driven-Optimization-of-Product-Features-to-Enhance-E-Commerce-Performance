import numpy as np
import csv
import json
import os
from collections import defaultdict
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

class CollaborativeRecommender:
    def __init__(self,
                 products_csv='data/products.csv',
                 interactions_csv='data/interactions.csv',
                 model_path='models/collaborative_model.json',
                 n_clusters=5):

        self.products_csv = products_csv
        self.interactions_csv = interactions_csv
        self.model_path = model_path
        self.n_clusters = n_clusters

        self.products = []
        self.product_dict = {}
        self.product_to_idx = {}
        self.idx_to_product = {}

        self.user_ids = []
        self.user_to_idx = {}
        self.interaction_matrix = None

        self.user_clusters = {}
        self.cluster_model = None

        self.load_products()
        self.load_model()

    def load_products(self):
        with open(self.products_csv, 'r') as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                self.products.append(row)
                product_code = row['product_code']
                self.product_dict[product_code] = row
                self.product_to_idx[product_code] = idx
                self.idx_to_product[idx] = product_code

    def build_interaction_matrix(self):
        print("Building user-product interaction matrix...")

        user_set = set()
        with open(self.interactions_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                user_set.add(row['user_id'])

        self.user_ids = sorted(list(user_set))
        self.user_to_idx = {user_id: idx for idx, user_id in enumerate(self.user_ids)}

        n_users = len(self.user_ids)
        n_products = len(self.products)
        self.interaction_matrix = np.zeros((n_users, n_products))

        interaction_weights = {
            'view': 1,
            'cart': 3,
            'purchase': 5,
            'remove_cart': -2,
            'not_interested': -3
        }

        with open(self.interactions_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                user_id = row['user_id']
                product_code = row['product_code']
                event_type = row['event_type']

                if product_code in self.product_to_idx:
                    user_idx = self.user_to_idx[user_id]
                    product_idx = self.product_to_idx[product_code]
                    weight = interaction_weights.get(event_type, 0)

                    self.interaction_matrix[user_idx, product_idx] += weight

        print(f"Built matrix: {n_users} users x {n_products} products")
        return self.interaction_matrix

    def cluster_users(self):
        if self.interaction_matrix is None:
            self.build_interaction_matrix()

        n_users = len(self.user_ids)

        n_clusters = min(self.n_clusters, max(2, n_users // 3))

        print(f"Clustering {n_users} users into {n_clusters} clusters...")

        self.cluster_model = KMeans(n_clusters=n_clusters, random_state=7, n_init=10)
        cluster_labels = self.cluster_model.fit_predict(self.interaction_matrix)

        for idx, user_id in enumerate(self.user_ids):
            self.user_clusters[user_id] = int(cluster_labels[idx])

        cluster_counts = defaultdict(int)
        for cluster_id in self.user_clusters.values():
            cluster_counts[cluster_id] += 1

        print("Cluster distribution:")
        for cluster_id in sorted(cluster_counts.keys()):
            print(f"  Cluster {cluster_id}: {cluster_counts[cluster_id]} users")

        return self.user_clusters

    def get_cluster_popular_products(self, cluster_id, exclude_products=None, n=20):
        if exclude_products is None:
            exclude_products = set()
        else:
            exclude_products = set(exclude_products)

        cluster_users = [user_id for user_id, cid in self.user_clusters.items() if cid == cluster_id]

        if not cluster_users:
            return []

        cluster_product_scores = defaultdict(float)

        for user_id in cluster_users:
            user_idx = self.user_to_idx[user_id]
            for product_idx, score in enumerate(self.interaction_matrix[user_idx]):
                if score > 0:
                    product_code = self.idx_to_product[product_idx]
                    if product_code not in exclude_products:
                        cluster_product_scores[product_code] += score

        sorted_products = sorted(cluster_product_scores.items(), key=lambda x: x[1], reverse=True)

        recommendations = []
        for product_code, score in sorted_products[:n]:
            product = self.product_dict[product_code]
            recommendations.append({
                'product_code': product_code,
                'product_name': product['product_name'],
                'category': product['category'],
                'brand': product['brand'],
                'price': product['price'],
                'cluster_score': score
            })

        return recommendations

    def get_similar_users(self, user_id, n=5):
        if user_id not in self.user_to_idx:
            return []

        user_idx = self.user_to_idx[user_id]
        user_vector = self.interaction_matrix[user_idx].reshape(1, -1)

        similarities = cosine_similarity(user_vector, self.interaction_matrix)[0]

        similar_indices = np.argsort(similarities)[::-1][1:n+1]

        similar_users = []
        for idx in similar_indices:
            similar_users.append({
                'user_id': self.user_ids[idx],
                'similarity': similarities[idx]
            })

        return similar_users

    def recommend(self, user_id, n=10, exclude_products=None):
        if exclude_products is None:
            exclude_products = set()

        cluster_id = self.user_clusters.get(user_id, 0)

        cluster_recommendations = self.get_cluster_popular_products(
            cluster_id,
            exclude_products=exclude_products,
            n=n*2
        )

        if user_id in self.user_to_idx:
            similar_users = self.get_similar_users(user_id, n=3)

            similar_user_products = defaultdict(float)
            for similar_user in similar_users:
                similar_user_id = similar_user['user_id']
                similarity = similar_user['similarity']
                user_idx = self.user_to_idx[similar_user_id]

                for product_idx, score in enumerate(self.interaction_matrix[user_idx]):
                    if score > 0:
                        product_code = self.idx_to_product[product_idx]
                        if product_code not in exclude_products:
                            similar_user_products[product_code] += score * similarity

            for product_code, score in similar_user_products.items():
                found = False
                for rec in cluster_recommendations:
                    if rec['product_code'] == product_code:
                        rec['cluster_score'] += score * 0.5
                        found = True
                        break

                if not found and product_code in self.product_dict:
                    product = self.product_dict[product_code]
                    cluster_recommendations.append({
                        'product_code': product_code,
                        'product_name': product['product_name'],
                        'category': product['category'],
                        'brand': product['brand'],
                        'price': product['price'],
                        'cluster_score': score * 0.5
                    })

        cluster_recommendations.sort(key=lambda x: x['cluster_score'], reverse=True)

        return cluster_recommendations[:n]

    def save_model(self):
        data = {
            'user_clusters': self.user_clusters,
            'user_ids': self.user_ids,
            'n_clusters': self.n_clusters
        }

        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Saved collaborative model to {self.model_path}")

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'r') as f:
                    data = json.load(f)
                    self.user_clusters = data.get('user_clusters', {})
                    self.user_ids = data.get('user_ids', [])
                    self.n_clusters = data.get('n_clusters', self.n_clusters)
                print(f"Loaded collaborative model from {self.model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")

    def train(self):
        self.build_interaction_matrix()
        self.cluster_users()
        self.save_model()

if __name__ == '__main__':
    recommender = CollaborativeRecommender()
    recommender.train()

    print("\n" + "="*60)
    print("Testing Collaborative Recommendations")
    print("="*60)

    for user_id in ['000001', '000002', '000003']:
        print(f"\nTop 5 recommendations for User {user_id} (Cluster {recommender.user_clusters.get(user_id, 'N/A')}):")
        recommendations = recommender.recommend(user_id, n=5)
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec['product_name']} ({rec['product_code']}) - Score: {rec['cluster_score']:.2f}")
