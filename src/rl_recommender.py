import numpy as np
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

class RLRecommender:
    def __init__(self,
                 products_csv='data/products.csv',
                 interactions_csv='data/interactions.csv',
                 product_points_csv='data/product_points.csv',
                 model_path='models/rl_model.json',
                 alpha=0.1,
                 gamma=0.9,
                 epsilon=0.2):

        self.products_csv = products_csv
        self.interactions_csv = interactions_csv
        self.product_points_csv = product_points_csv
        self.model_path = model_path

        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        self.q_table = defaultdict(lambda: defaultdict(float))

        self.products = []
        self.product_dict = {}
        self.product_points = {}

        self.load_products()
        self.load_product_points()
        self.load_model()

    def load_products(self):
        with open(self.products_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.products.append(row)
                self.product_dict[row['product_code']] = row

    def load_product_points(self):
        if os.path.exists(self.product_points_csv):
            with open(self.product_points_csv, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.product_points[row['product_code']] = int(row['points'])

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'r') as f:
                    data = json.load(f)
                    for user_id, products in data.items():
                        for product_code, q_value in products.items():
                            self.q_table[user_id][product_code] = q_value
                print(f"Loaded RL model from {self.model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")

    def save_model(self):
        data = {user_id: dict(products) for user_id, products in self.q_table.items()}

        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved RL model to {self.model_path}")

    def get_reward(self, event_type):
        rewards = {
            'view': 1,
            'cart': 3,
            'purchase': 5,
            'remove_cart': -2,
            'not_interested': -3
        }
        return rewards.get(event_type, 0)

    def update_q_value(self, user_id, product_code, reward):
        current_q = self.q_table[user_id][product_code]

        new_q = current_q + self.alpha * (reward - current_q)

        self.q_table[user_id][product_code] = new_q

        return new_q

    def learn_from_interaction(self, user_id, product_code, event_type):
        reward = self.get_reward(event_type)
        new_q = self.update_q_value(user_id, product_code, reward)

        print(f"RL Update: User {user_id}, Product {product_code}, Event {event_type}, Reward {reward}, New Q: {new_q:.2f}")

        return new_q

    def train_from_history(self):
        print("Training RL model from historical data...")

        interactions_count = 0
        with open(self.interactions_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                user_id = row['user_id']
                product_code = row['product_code']
                event_type = row['event_type']

                self.learn_from_interaction(user_id, product_code, event_type)
                interactions_count += 1

        print(f"Trained on {interactions_count} interactions")
        print(f"Learned preferences for {len(self.q_table)} users")

        self.save_model()

    def get_product_score(self, user_id, product_code):
        q_value = self.q_table[user_id].get(product_code, 0)
        popularity = self.product_points.get(product_code, 0)

        if user_id in self.q_table and self.q_table[user_id]:
            score = 0.7 * q_value + 0.3 * (popularity / 10)
        else:
            score = 0.3 * q_value + 0.7 * (popularity / 10)

        return score

    def recommend(self, user_id, n=10, exclude_products=None, category=None):
        if exclude_products is None:
            exclude_products = set()
        else:
            exclude_products = set(exclude_products)

        product_scores = []
        for product in self.products:
            product_code = product['product_code']

            if product_code in exclude_products:
                continue

            if category and product['category'].lower() != category.lower():
                continue

            score = self.get_product_score(user_id, product_code)

            if np.random.random() < self.epsilon:
                score += np.random.uniform(0, 5)

            product_scores.append((product_code, score, product))

        product_scores.sort(key=lambda x: x[1], reverse=True)

        recommendations = []
        for product_code, score, product in product_scores[:n]:
            recommendations.append({
                'product_code': product_code,
                'product_name': product['product_name'],
                'category': product['category'],
                'brand': product['brand'],
                'price': product['price'],
                'score': score
            })

        return recommendations

    def get_user_purchased_products(self, user_id):
        purchased = set()

        if os.path.exists(self.interactions_csv):
            with open(self.interactions_csv, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['user_id'] == user_id and row['event_type'] == 'purchase':
                        purchased.add(row['product_code'])

        return purchased

if __name__ == '__main__':
    recommender = RLRecommender()
    recommender.train_from_history()

    print("\n" + "="*60)
    print("Testing Recommendations")
    print("="*60)

    for user_id in ['000001', '000002', '000003']:
        print(f"\nTop 5 recommendations for User {user_id}:")
        recommendations = recommender.recommend(user_id, n=5)
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec['product_name']} ({rec['product_code']}) - Score: {rec['score']:.2f}")
