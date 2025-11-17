import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / 'src'))

from rl_recommender import RLRecommender
from collaborative_recommender import CollaborativeRecommender
import csv
from collections import defaultdict

class UnifiedRecommender:
    def __init__(self):
        self.rl_model = None
        self.collab_model = None
        self.product_points = {}
        self.user_brand_prefs = defaultdict(dict)
        self.products = []
        self.product_dict = {}

        self.load_all_models()

    def load_all_models(self):
        try:
            self.rl_model = RLRecommender(
                products_csv=str(BASE_DIR / 'data' / 'products.csv'),
                interactions_csv=str(BASE_DIR / 'data' / 'interactions.csv'),
                product_points_csv=str(BASE_DIR / 'data' / 'product_points.csv'),
                model_path=str(BASE_DIR / 'models' / 'rl_model.json')
            )

            self.collab_model = CollaborativeRecommender(
                products_csv=str(BASE_DIR / 'data' / 'products.csv'),
                interactions_csv=str(BASE_DIR / 'data' / 'interactions.csv'),
                model_path=str(BASE_DIR / 'models' / 'collaborative_model.json')
            )

            if self.collab_model.interaction_matrix is None:
                self.collab_model.build_interaction_matrix()

            self.load_product_points()

            self.load_brand_preferences()

            self.load_products()

            print("✓ All models loaded successfully")

        except Exception as e:
            print(f"Error loading models: {e}")

    def load_product_points(self):
        points_csv = BASE_DIR / 'data' / 'product_points.csv'
        if points_csv.exists():
            with open(points_csv, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.product_points[row['product_code']] = int(row['points'])

    def load_brand_preferences(self):
        prefs_csv = BASE_DIR / 'data' / 'user_brand_preference.csv'
        if prefs_csv.exists():
            with open(prefs_csv, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    user_id = row['user_id']
                    brand = row['brand']
                    score = int(row['preference_score'])
                    self.user_brand_prefs[user_id][brand] = score

    def load_products(self):
        products_csv = BASE_DIR / 'data' / 'products.csv'
        with open(products_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.products.append(row)
                self.product_dict[row['product_code']] = row

    def retrain_models(self):
        print("🔄 Retraining models with latest interactions...")

        try:
            if self.rl_model:
                self.rl_model.train_from_history()
                self.rl_model.save_model()

            if self.collab_model:
                self.collab_model.build_interaction_matrix()
                self.collab_model.train()
                self.collab_model.save_model()

            self.load_product_points()
            self.load_brand_preferences()
            self.load_products()

            print("✓ Models retrained successfully")

        except Exception as e:
            print(f"Error retraining models: {e}")

    def get_recommendations(self, user_id, n=10, category=None, exclude_purchased=True):
        exclude_products = set()
        if exclude_purchased and self.rl_model:
            exclude_products = self.rl_model.get_user_purchased_products(user_id)

        user_has_history = False
        if self.rl_model and user_id in self.rl_model.q_table:
            user_has_history = len(self.rl_model.q_table[user_id]) > 0

        if not user_has_history:
            return self.get_top_products(n=n, category=category, exclude_products=exclude_products)

        product_scores = {}

        if self.rl_model:
            for product in self.products:
                product_code = product['product_code']

                if product_code in exclude_products:
                    continue

                if category and product['category'].lower() != category.lower():
                    continue

                rl_score = self.rl_model.get_product_score(user_id, product_code)
                product_scores[product_code] = {'rl': rl_score, 'collab': 0, 'points': 0, 'brand': 0, 'category': 0}

        if self.collab_model and user_id in self.collab_model.user_clusters:
            cluster_id = self.collab_model.user_clusters[user_id]
            cluster_recs = self.collab_model.get_cluster_popular_products(
                cluster_id,
                exclude_products=exclude_products,
                n=n*3
            )

            for rec in cluster_recs:
                product_code = rec['product_code']
                if product_code in product_scores or (category and rec['category'].lower() != category.lower()):
                    if product_code in product_scores:
                        product_scores[product_code]['collab'] = rec['cluster_score']

        for product_code in product_scores.keys():
            points = self.product_points.get(product_code, 0)
            product_scores[product_code]['points'] = points / 10

        user_brands = self.user_brand_prefs.get(user_id, {})
        for product_code in product_scores.keys():
            product = self.product_dict.get(product_code)
            if product and product['brand'] in user_brands:
                brand_score = user_brands[product['brand']] / 10
                product_scores[product_code]['brand'] = brand_score

        if category:
            for product_code in product_scores.keys():
                product = self.product_dict.get(product_code)
                if product and product['category'].lower() == category.lower():
                    product_scores[product_code]['category'] = 1.0

        final_scores = {}
        for product_code, scores in product_scores.items():
            final_score = (
                scores['rl'] * 3.0 +
                scores['collab'] * 3.0 +
                scores['category'] * 2.5 +
                scores['brand'] * 2.0 +
                scores['points'] * 1.5
            )
            final_scores[product_code] = final_score

        sorted_products = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)

        recommendations = []
        for product_code, score in sorted_products[:n]:
            product = self.product_dict[product_code]
            recommendations.append({
                'product_code': product_code,
                'product_name': product['product_name'],
                'category': product['category'],
                'brand': product['brand'],
                'price': product['price'],
                'score': score
            })

        return recommendations

    def get_top_products(self, n=10, category=None, exclude_products=None):
        if exclude_products is None:
            exclude_products = set()

        sorted_products = sorted(
            self.product_points.items(),
            key=lambda x: x[1],
            reverse=True
        )

        recommendations = []
        for product_code, points in sorted_products:
            if product_code in exclude_products:
                continue

            product = self.product_dict.get(product_code)
            if not product:
                continue

            if category and product['category'].lower() != category.lower():
                continue

            recommendations.append({
                'product_code': product_code,
                'product_name': product['product_name'],
                'category': product['category'],
                'brand': product['brand'],
                'price': product['price'],
                'score': points
            })

            if len(recommendations) >= n:
                break

        return recommendations

    def get_category_recommendations(self, user_id, category, n=10):
        exclude_products = set()
        if self.rl_model:
            exclude_products = self.rl_model.get_user_purchased_products(user_id)

        user_brands = self.user_brand_prefs.get(user_id, {})

        category_products = [
            p for p in self.products
            if p['category'].lower() == category.lower() and p['product_code'] not in exclude_products
        ]

        preferred_brand_products = []
        other_products = []

        for product in category_products:
            if product['brand'] in user_brands:
                preferred_brand_products.append(product)
            else:
                other_products.append(product)

        preferred_brand_products.sort(
            key=lambda p: user_brands.get(p['brand'], 0),
            reverse=True
        )

        other_products.sort(
            key=lambda p: self.product_points.get(p['product_code'], 0),
            reverse=True
        )

        combined = preferred_brand_products + other_products

        recommendations = []
        for product in combined[:n]:
            recommendations.append({
                'product_code': product['product_code'],
                'product_name': product['product_name'],
                'category': product['category'],
                'brand': product['brand'],
                'price': product['price'],
                'preferred_brand': product['brand'] in user_brands
            })

        return recommendations

unified_recommender = None

def get_unified_recommender():
    global unified_recommender
    if unified_recommender is None:
        unified_recommender = UnifiedRecommender()
    return unified_recommender

if __name__ == '__main__':
    recommender = UnifiedRecommender()

    print("\n" + "="*60)
    print("Testing Unified Recommender")
    print("="*60)

    print("\n📍 New User (000099) - Should see top products:")
    recs = recommender.get_recommendations('000099', n=5)
    for i, rec in enumerate(recs, 1):
        print(f"{i}. {rec['product_name']} - Score: {rec['score']:.2f}")

    print("\n📍 Existing User (000001) - Personalized recommendations:")
    recs = recommender.get_recommendations('000001', n=5)
    for i, rec in enumerate(recs, 1):
        print(f"{i}. {rec['product_name']} - Score: {rec['score']:.2f}")

    print("\n📍 Category search (Laptop) for User 000001:")
    recs = recommender.get_category_recommendations('000001', 'Laptop', n=5)
    for i, rec in enumerate(recs, 1):
        brand_marker = " ⭐ (Preferred Brand)" if rec.get('preferred_brand') else ""
        print(f"{i}. {rec['product_name']} - {rec['brand']}{brand_marker}")
