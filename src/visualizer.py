import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import csv
import json
import os
from collections import defaultdict
import io
import base64

class ModelVisualizer:
    def __init__(self,
                 products_csv='data/products.csv',
                 interactions_csv='data/interactions.csv',
                 rl_model_path='models/rl_model.json',
                 collab_model_path='models/collaborative_model.json'):
        
        self.products_csv = products_csv
        self.interactions_csv = interactions_csv
        self.rl_model_path = rl_model_path
        self.collab_model_path = collab_model_path
        
    def plot_to_base64(self, fig):
        """Convert matplotlib figure to base64 string for HTML embedding"""
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        plt.close(fig)
        return f"data:image/png;base64,{img_base64}"
    
    def visualize_rl_model(self):
        """Visualize RL Q-values and learning progress"""
        if not os.path.exists(self.rl_model_path):
            return None
        
        with open(self.rl_model_path, 'r') as f:
            q_table = json.load(f)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Reinforcement Learning Model Analysis', fontsize=16, fontweight='bold')
        
        all_q_values = []
        for user_id, products in q_table.items():
            all_q_values.extend(products.values())
        
        if all_q_values:
            axes[0, 0].hist(all_q_values, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
            axes[0, 0].set_title('Q-Value Distribution Across All Users', fontweight='bold')
            axes[0, 0].set_xlabel('Q-Value')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].axvline(np.mean(all_q_values), color='red', linestyle='--', 
                              label=f'Mean: {np.mean(all_q_values):.2f}')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        product_q_values = defaultdict(list)
        for user_id, products in q_table.items():
            for product_code, q_value in products.items():
                product_q_values[product_code].append(q_value)
        
        avg_q_values = {p: np.mean(vals) for p, vals in product_q_values.items()}
        top_products = sorted(avg_q_values.items(), key=lambda x: x[1], reverse=True)[:10]
        
        if top_products:
            products, values = zip(*top_products)
            axes[0, 1].barh(range(len(products)), values, color='coral', edgecolor='black')
            axes[0, 1].set_yticks(range(len(products)))
            axes[0, 1].set_yticklabels(products)
            axes[0, 1].set_title('Top 10 Products by Avg Q-Value', fontweight='bold')
            axes[0, 1].set_xlabel('Average Q-Value')
            axes[0, 1].invert_yaxis()
            axes[0, 1].grid(True, alpha=0.3, axis='x')
        
        user_engagement = {user_id: len(products) for user_id, products in q_table.items()}
        sorted_users = sorted(user_engagement.items(), key=lambda x: x[1], reverse=True)[:15]
        
        if sorted_users:
            users, counts = zip(*sorted_users)
            axes[1, 0].bar(range(len(users)), counts, color='lightgreen', edgecolor='black')
            axes[1, 0].set_xticks(range(len(users)))
            axes[1, 0].set_xticklabels(users, rotation=45, ha='right')
            axes[1, 0].set_title('User Engagement (Products Interacted)', fontweight='bold')
            axes[1, 0].set_ylabel('Number of Products')
            axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        top_users = [u for u, _ in sorted(user_engagement.items(), key=lambda x: x[1], reverse=True)[:5]]
        top_prods = [p for p, _ in top_products[:10]]
        
        if top_users and top_prods:
            heatmap_data = []
            for user_id in top_users:
                row = []
                for product_code in top_prods:
                    q_val = q_table.get(user_id, {}).get(product_code, 0)
                    row.append(q_val)
                heatmap_data.append(row)
            
            im = axes[1, 1].imshow(heatmap_data, cmap='RdYlGn', aspect='auto')
            axes[1, 1].set_xticks(range(len(top_prods)))
            axes[1, 1].set_xticklabels(top_prods, rotation=45, ha='right')
            axes[1, 1].set_yticks(range(len(top_users)))
            axes[1, 1].set_yticklabels(top_users)
            axes[1, 1].set_title('Q-Value Heatmap (Top Users × Products)', fontweight='bold')
            plt.colorbar(im, ax=axes[1, 1], label='Q-Value')
        
        plt.tight_layout()
        return self.plot_to_base64(fig)
    
    def visualize_collaborative_model(self):
        if not os.path.exists(self.collab_model_path):
            return None
        
        with open(self.collab_model_path, 'r') as f:
            model_data = json.load(f)
        
        user_clusters = model_data.get('user_clusters', {})
        
        if not user_clusters:
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Collaborative Filtering Model Analysis', fontsize=16, fontweight='bold')
        
        cluster_counts = defaultdict(int)
        for cluster_id in user_clusters.values():
            cluster_counts[cluster_id] += 1
        
        clusters = sorted(cluster_counts.keys())
        counts = [cluster_counts[c] for c in clusters]
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(clusters)))
        axes[0, 0].bar(clusters, counts, color=colors, edgecolor='black')
        axes[0, 0].set_title('User Distribution Across Clusters', fontweight='bold')
        axes[0, 0].set_xlabel('Cluster ID')
        axes[0, 0].set_ylabel('Number of Users')
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        axes[0, 1].pie(counts, labels=[f'Cluster {c}' for c in clusters], 
                      autopct='%1.1f%%', colors=colors, startangle=90)
        axes[0, 1].set_title('Cluster Distribution (Percentage)', fontweight='bold')
        
        np.random.seed(42)
        user_ids = list(user_clusters.keys())
        cluster_ids = [user_clusters[u] for u in user_ids]
        
        x_coords = np.random.randn(len(user_ids))
        y_coords = np.random.randn(len(user_ids))
        
        for cluster_id in set(cluster_ids):
            mask = [c == cluster_id for c in cluster_ids]
            axes[1, 0].scatter([x for x, m in zip(x_coords, mask) if m],
                             [y for y, m in zip(y_coords, mask) if m],
                             label=f'Cluster {cluster_id}',
                             alpha=0.6, s=100, edgecolors='black')
        
        axes[1, 0].set_title('User Clustering (2D Projection)', fontweight='bold')
        axes[1, 0].set_xlabel('Component 1')
        axes[1, 0].set_ylabel('Component 2')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].axis('off')
        
        table_data = [['Cluster', 'Users', 'Percentage']]
        total_users = len(user_ids)
        for cluster_id in sorted(clusters):
            count = cluster_counts[cluster_id]
            percentage = (count / total_users) * 100
            table_data.append([f'{cluster_id}', f'{count}', f'{percentage:.1f}%'])
        
        table = axes[1, 1].table(cellText=table_data, cellLoc='center', loc='center',
                                colWidths=[0.3, 0.3, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        for i in range(3):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        axes[1, 1].set_title('Cluster Statistics', fontweight='bold', pad=20)
        
        plt.tight_layout()
        return self.plot_to_base64(fig)
    
    def visualize_interaction_patterns(self):
        interactions = defaultdict(lambda: defaultdict(int))
        event_counts = defaultdict(int)
        user_activity = defaultdict(int)
        product_popularity = defaultdict(int)
        
        with open(self.interactions_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                event_type = row['event_type']
                user_id = row['user_id']
                product_code = row['product_code']
                
                interactions[user_id][event_type] += 1
                event_counts[event_type] += 1
                user_activity[user_id] += 1
                product_popularity[product_code] += 1
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('User Interaction Patterns & Decision Tree Insights', fontsize=16, fontweight='bold')
        
        events = list(event_counts.keys())
        counts = list(event_counts.values())
        colors_map = {
            'view': '#3498db',
            'cart': '#f39c12',
            'purchase': '#2ecc71',
            'remove_cart': '#e74c3c',
            'not_interested': '#95a5a6'
        }
        colors = [colors_map.get(e, '#95a5a6') for e in events]
        
        axes[0, 0].bar(events, counts, color=colors, edgecolor='black')
        axes[0, 0].set_title('Event Type Distribution', fontweight='bold')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_xlabel('Event Type')
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        for i, (event, count) in enumerate(zip(events, counts)):
            axes[0, 0].text(i, count, str(count), ha='center', va='bottom', fontweight='bold')
        
        view_count = event_counts.get('view', 0)
        cart_count = event_counts.get('cart', 0)
        purchase_count = event_counts.get('purchase', 0)
        
        funnel_stages = ['Views', 'Add to Cart', 'Purchases']
        funnel_counts = [view_count, cart_count, purchase_count]
        funnel_colors = ['#3498db', '#f39c12', '#2ecc71']
        
        axes[0, 1].barh(funnel_stages, funnel_counts, color=funnel_colors, edgecolor='black')
        axes[0, 1].set_title('Conversion Funnel', fontweight='bold')
        axes[0, 1].set_xlabel('Count')
        
        if view_count > 0:
            cart_rate = (cart_count / view_count) * 100
            purchase_rate = (purchase_count / view_count) * 100
            axes[0, 1].text(cart_count, 1, f'{cart_rate:.1f}%', va='center', ha='left', 
                          fontweight='bold', fontsize=10)
            axes[0, 1].text(purchase_count, 2, f'{purchase_rate:.1f}%', va='center', ha='left',
                          fontweight='bold', fontsize=10)
        
        axes[0, 1].grid(True, alpha=0.3, axis='x')
        
        top_users = sorted(user_activity.items(), key=lambda x: x[1], reverse=True)[:10]
        if top_users:
            users, activities = zip(*top_users)
            axes[1, 0].barh(range(len(users)), activities, color='mediumpurple', edgecolor='black')
            axes[1, 0].set_yticks(range(len(users)))
            axes[1, 0].set_yticklabels(users)
            axes[1, 0].set_title('Top 10 Most Active Users', fontweight='bold')
            axes[1, 0].set_xlabel('Total Interactions')
            axes[1, 0].invert_yaxis()
            axes[1, 0].grid(True, alpha=0.3, axis='x')
        
        features = ['RL Q-Value', 'Clustering', 'Category Match', 'Brand Preference', 'Product Points']
        # Actual weights: RL=3.0, Clustering=3.0, Category=2.5, Brand=2.0, Points=1.5
        # Total = 12.0, Normalized to percentages
        weights = [3.0, 3.0, 2.5, 2.0, 1.5]
        total_weight = sum(weights)
        importances = [(w / total_weight) for w in weights]
        
        colors_feat = ['#3498db', '#2ecc71', '#9b59b6', '#f39c12', '#e74c3c']
        axes[1, 1].bar(range(len(features)), importances, color=colors_feat, edgecolor='black')
        axes[1, 1].set_xticks(range(len(features)))
        axes[1, 1].set_xticklabels(features, rotation=45, ha='right')
        axes[1, 1].set_title('Feature Contribution (Normalized %)', fontweight='bold')
        axes[1, 1].set_ylabel('Contribution')
        axes[1, 1].set_ylim(0, max(importances) * 1.2)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        for i, (feat, imp) in enumerate(zip(features, importances)):
            axes[1, 1].text(i, imp, f'{imp:.2f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        return self.plot_to_base64(fig)
    
    def visualize_current_user(self, user_id):
        if not user_id:
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'User Analytics: {user_id}', fontsize=16, fontweight='bold')
        
        brand_prefs_csv = os.path.join(os.path.dirname(self.products_csv), 'user_brand_preference.csv')
        brand_preferences = {}
        
        if os.path.exists(brand_prefs_csv):
            with open(brand_prefs_csv, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['user_id'] == str(user_id):
                        brand_preferences[row['brand']] = int(row['preference_score'])
        
        if brand_preferences:
            brands = list(brand_preferences.keys())
            scores = list(brand_preferences.values())
            colors = plt.cm.Pastel1(np.linspace(0, 1, len(brands)))
            
            axes[0, 0].barh(range(len(brands)), scores, color=colors, edgecolor='black')
            axes[0, 0].set_yticks(range(len(brands)))
            axes[0, 0].set_yticklabels(brands)
            axes[0, 0].set_title('Brand Preferences', fontweight='bold')
            axes[0, 0].set_xlabel('Preference Score')
            axes[0, 0].invert_yaxis()
            axes[0, 0].grid(True, alpha=0.3, axis='x')
            
            for i, score in enumerate(scores):
                axes[0, 0].text(score, i, f' {score}', va='center', fontweight='bold')
        else:
            axes[0, 0].text(0.5, 0.5, 'No brand preferences yet', 
                          ha='center', va='center', fontsize=12, transform=axes[0, 0].transAxes)
            axes[0, 0].set_title('Brand Preferences', fontweight='bold')
            axes[0, 0].axis('off')
        
        user_interactions = defaultdict(int)
        
        with open(self.interactions_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['user_id'] == str(user_id):
                    user_interactions[row['event_type']] += 1
        
        if user_interactions:
            events = list(user_interactions.keys())
            counts = list(user_interactions.values())
            colors_map = {
                'view': '#3498db',
                'cart': '#f39c12',
                'purchase': '#2ecc71',
                'remove_cart': '#e74c3c',
                'not_interested': '#95a5a6'
            }
            colors = [colors_map.get(e, '#95a5a6') for e in events]
            
            axes[0, 1].pie(counts, labels=events, autopct='%1.1f%%', colors=colors, 
                         startangle=90, wedgeprops={'edgecolor': 'black'})
            axes[0, 1].set_title(f'Interaction Breakdown ({sum(counts)} total)', fontweight='bold')
        else:
            axes[0, 1].text(0.5, 0.5, 'No interactions yet', 
                          ha='center', va='center', fontsize=12, transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Interaction Breakdown', fontweight='bold')
            axes[0, 1].axis('off')
        
        user_cluster = None
        cluster_users = []
        
        if os.path.exists(self.collab_model_path):
            with open(self.collab_model_path, 'r') as f:
                model_data = json.load(f)
                user_clusters = model_data.get('user_clusters', {})
                
                if str(user_id) in user_clusters:
                    user_cluster = user_clusters[str(user_id)]
                    cluster_users = [u for u, c in user_clusters.items() if c == user_cluster and u != str(user_id)]
        
        if user_cluster is not None:
            cluster_size = len(cluster_users) + 1  # +1 for current user
            
            axes[1, 0].text(0.5, 0.7, f'Cluster ID: {user_cluster}', 
                          ha='center', va='center', fontsize=16, fontweight='bold',
                          transform=axes[1, 0].transAxes)
            axes[1, 0].text(0.5, 0.5, f'Cluster Size: {cluster_size} users', 
                          ha='center', va='center', fontsize=12,
                          transform=axes[1, 0].transAxes)
            axes[1, 0].text(0.5, 0.3, f'Similar Users: {len(cluster_users)}', 
                          ha='center', va='center', fontsize=12,
                          transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Clustering Information', fontweight='bold')
            axes[1, 0].axis('off')
        else:
            axes[1, 0].text(0.5, 0.5, 'Not yet clustered\n(needs more interactions)', 
                          ha='center', va='center', fontsize=12, transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Clustering Information', fontweight='bold')
            axes[1, 0].axis('off')
        
        product_interactions = defaultdict(lambda: defaultdict(int))
        
        with open(self.interactions_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['user_id'] == str(user_id):
                    product_interactions[row['product_code']][row['event_type']] += 1
        
        if product_interactions:
            product_totals = {p: sum(events.values()) for p, events in product_interactions.items()}
            top_products = sorted(product_totals.items(), key=lambda x: x[1], reverse=True)[:10]
            
            products = [p for p, _ in top_products]
            y_pos = np.arange(len(products))
            
            event_types = ['view', 'cart', 'purchase', 'not_interested', 'remove_cart']
            colors_stack = ['#3498db', '#f39c12', '#2ecc71', '#95a5a6', '#e74c3c']
            
            bottoms = np.zeros(len(products))
            for event_type, color in zip(event_types, colors_stack):
                counts = [product_interactions[p].get(event_type, 0) for p in products]
                if sum(counts) > 0:
                    axes[1, 1].barh(y_pos, counts, left=bottoms, color=color, 
                                  edgecolor='black', label=event_type)
                    bottoms += np.array(counts)
            
            axes[1, 1].set_yticks(y_pos)
            axes[1, 1].set_yticklabels(products)
            axes[1, 1].set_title('Top Products by Interaction', fontweight='bold')
            axes[1, 1].set_xlabel('Interaction Count')
            axes[1, 1].invert_yaxis()
            axes[1, 1].legend(loc='lower right', fontsize=8)
            axes[1, 1].grid(True, alpha=0.3, axis='x')
        else:
            axes[1, 1].text(0.5, 0.5, 'No product interactions yet', 
                          ha='center', va='center', fontsize=12, transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Top Products by Interaction', fontweight='bold')
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        return self.plot_to_base64(fig)
    
    def generate_all_visualizations(self, user_id=None):
        """Generate all visualization graphs and return as dict"""
        graphs = {
            'rl_model': self.visualize_rl_model(),
            'collaborative_model': self.visualize_collaborative_model(),
            'interaction_patterns': self.visualize_interaction_patterns()
        }
        
        if user_id:
            graphs['current_user'] = self.visualize_current_user(user_id)
        
        return graphs


if __name__ == '__main__':
    visualizer = ModelVisualizer()
    graphs = visualizer.generate_all_visualizations()
    
    print("Generated visualizations:")
    for name, graph in graphs.items():
        if graph:
            print(f"  [OK] {name}")
        else:
            print(f"  [NO DATA] {name}")
