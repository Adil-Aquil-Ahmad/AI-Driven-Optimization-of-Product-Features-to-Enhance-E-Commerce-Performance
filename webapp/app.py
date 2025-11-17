from flask import Flask, render_template, request, abort, redirect, url_for, flash, session
import pickle
import os
import csv
import subprocess
import time
from pathlib import Path
from passlib.hash import pbkdf2_sha256
import threading
import queue
import logging
from datetime import datetime

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET', 'dev-secret-for-demo')

BASE_DIR = Path(__file__).resolve().parents[1]
USERS_CSV = BASE_DIR / 'data' / 'users.csv'
INTERACTIONS_CSV = BASE_DIR / 'data' / 'interactions.csv'
PRODUCTS_CSV = BASE_DIR / 'data' / 'products.csv'

csv_lock = threading.Lock()

def find_user_by_email(email):
    with csv_lock:
        try:
            with open(USERS_CSV, newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['email'] == email:
                        return row
        except FileNotFoundError:
            return None
    return None

def find_user_by_id(user_id):
    with csv_lock:
        try:
            with open(USERS_CSV, newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['user_id'] == str(user_id):
                        return row
        except FileNotFoundError:
            return None
    return None

def create_user(email, password_hash, display_name):
    with csv_lock:
        max_id = 0
        try:
            with open(USERS_CSV, newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        uid = int(row['user_id'])
                        if uid > max_id:
                            max_id = uid
                    except (ValueError, KeyError):
                        pass
        except FileNotFoundError:
            pass
        new_id = str(max_id + 1).zfill(6)
        with open(USERS_CSV, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['user_id', 'email', 'password_hash', 'display_name'])
            writer.writerow({'user_id': new_id, 'email': email, 'password_hash': password_hash, 'display_name': display_name})
        return new_id

def append_interaction(user_id, product_code, event_type):
    with csv_lock:
        timestamp = datetime.now().isoformat()
        with open(INTERACTIONS_CSV, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['user_id', 'product_code', 'event_type', 'timestamp'])
            writer.writerow({'user_id': str(user_id), 'product_code': str(product_code), 'event_type': event_type, 'timestamp': timestamp})

def get_user_interactions(user_id):
    result = {'viewed': [], 'cart': [], 'purchased': []}
    with csv_lock:
        try:
            with open(INTERACTIONS_CSV, newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['user_id'] == str(user_id):
                        product_code = row['product_code']
                        event_type = row['event_type']
                        if event_type == 'view' and product_code not in result['viewed']:
                            result['viewed'].append(product_code)
                        elif event_type == 'cart' and product_code not in result['cart']:
                            result['cart'].append(product_code)
                        elif event_type == 'purchase' and product_code not in result['purchased']:
                            result['purchased'].append(product_code)
        except FileNotFoundError:
            pass
    return result

def remove_from_cart_csv(user_id, product_code):
    append_interaction(user_id, product_code, 'remove_cart')

def update_product_points(product_code, event_type):
    PRODUCT_POINTS_CSV = BASE_DIR / 'data' / 'product_points.csv'

    point_values = {
        'view': 1,
        'cart': 3,
        'purchase': 5,
        'remove_cart': -2,
        'not_interested': -1
    }

    points_delta = point_values.get(event_type, 0)
    if points_delta == 0:
        app.logger.debug(f"update_product_points: Unknown event_type={event_type}, skipping")
        return

    app.logger.info(f"Updating product points: {product_code} {event_type} delta={points_delta}")

    with csv_lock:
        product_points = {}
        try:
            with open(PRODUCT_POINTS_CSV, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    product_points[row['product_code']] = int(row['points'])
        except FileNotFoundError:
            app.logger.warning(f"Product points CSV not found, creating new one")

        current_points = product_points.get(str(product_code), 0)
        new_points = current_points + points_delta
        product_points[str(product_code)] = new_points

        app.logger.info(f"Product {product_code}: {current_points} -> {new_points}")

        with open(PRODUCT_POINTS_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['product_code', 'points'])
            writer.writeheader()
            for pc, pts in product_points.items():
                writer.writerow({'product_code': pc, 'points': pts})

def update_brand_preferences(user_id, product_code, event_type):
    if event_type not in ['cart', 'purchase']:
        return

    USER_BRAND_PREF_CSV = BASE_DIR / 'data' / 'user_brand_preference.csv'

    products = read_products()
    product = next((p for p in products if p['product_code'] == str(product_code)), None)
    if not product or 'brand' not in product:
        return

    brand = product['brand']

    pref_delta = 3 if event_type == 'purchase' else 1

    with csv_lock:
        brand_prefs = {}
        try:
            with open(USER_BRAND_PREF_CSV, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    uid = row['user_id']
                    if uid not in brand_prefs:
                        brand_prefs[uid] = {}
                    brand_prefs[uid][row['brand']] = int(row['preference_score'])
        except FileNotFoundError:
            pass

        if str(user_id) not in brand_prefs:
            brand_prefs[str(user_id)] = {}

        current_score = brand_prefs[str(user_id)].get(brand, 0)
        brand_prefs[str(user_id)][brand] = current_score + pref_delta

        with open(USER_BRAND_PREF_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['user_id', 'brand', 'preference_score'])
            writer.writeheader()
            for uid, brands in brand_prefs.items():
                for b, score in brands.items():
                    writer.writerow({'user_id': uid, 'brand': b, 'preference_score': score})

def get_all_interactions():
    interactions = []
    with csv_lock:
        try:
            with open(INTERACTIONS_CSV, newline='') as f:
                reader = csv.DictReader(f)
                interactions = list(reader)
        except FileNotFoundError:
            pass
    return interactions

retrain_queue = queue.Queue()
RETRAIN_DEBOUNCE = int(os.environ.get('RETRAIN_DEBOUNCE', '8'))

def enqueue_retrain(combined_path: Path, extra_args=None):
    job = {'combined': str(combined_path), 'args': extra_args or []}
    try:
        retrain_queue.put(job, block=False)
    except Exception:
        retrain_queue.put(job)

def _retrain_worker():
    logger = logging.getLogger('retrain')
    while True:
        try:
            job = retrain_queue.get()
            last_job = job
            t0 = time.time()
            while time.time() - t0 < RETRAIN_DEBOUNCE:
                try:
                    newer = retrain_queue.get(timeout=RETRAIN_DEBOUNCE - (time.time() - t0))
                    last_job = newer
                except queue.Empty:
                    break

            cmd = ['python3', 'src/train.py', '--interactions', str(last_job['combined']), '--top-products', '200', '--n-estimators', '100', '--n-clusters', '8', '--top-k', '10']
            if last_job.get('args'):
                cmd.extend(last_job['args'])
            logger.info('Starting background retrain: %s', ' '.join(cmd))
            try:
                subprocess.run(cmd, check=True)
                logger.info('Retrain finished successfully')
            except subprocess.CalledProcessError as e:
                logger.exception('Retrain subprocess failed: %s', e)
            except Exception:
                logger.exception('Unexpected error running retrain')
        except Exception:
            logging.getLogger('retrain').exception('Worker encountered error, continuing')

_worker_thread = threading.Thread(target=_retrain_worker, daemon=True, name='retrain-worker')
_worker_thread.start()

def load_models():
    try:
        with open('models/user_clusters.pkl', 'rb') as f:
            uc = pickle.load(f)
        with open('models/top_products_per_cluster.pkl', 'rb') as f:
            top_by_cluster = pickle.load(f)
        with open('models/top_products_list.pkl', 'rb') as f:
            top_products = pickle.load(f)
        try:
            with open('models/product_cooccurrence.pkl', 'rb') as f:
                prod_co = pickle.load(f)
        except Exception:
            prod_co = None
    except Exception:
        uc = None
        top_by_cluster = {}
        top_products = []
        prod_co = None
    return uc, top_by_cluster, top_products, prod_co

def compute_live_recommendations(user_id, top_k=10):
    uc, top_by_cluster, top_products, prod_co = load_models()
    products = read_products()
    prod_map = {str(p['product_code']): p for p in products}

    uid = str(user_id)
    interactions = get_user_interactions(uid)
    viewed = interactions.get('viewed', [])
    cart = interactions.get('cart', [])
    purchased = interactions.get('purchased', [])

    scores = {}

    if uc is not None:
        try:
            users = [str(u) for u in list(uc['users'])]
            if uid in users:
                idx = users.index(uid)
                cluster = int(uc['labels'][idx])
                cluster_list = top_by_cluster.get(cluster, [])
                for i, pid in enumerate(cluster_list):
                    pid = str(pid)
                    scores[pid] = scores.get(pid, 0.0) + (1.0 - i * 0.06)
        except Exception:
            pass

    def add_co_scores(source_pid, weight):
        try:
            if not prod_co:
                return
            prod_list = [str(p) for p in prod_co.get('products', [])]
            if source_pid not in prod_list:
                return
            idx = prod_list.index(source_pid)
            row = prod_co['co'][idx]
            for j, val in enumerate(row):
                if val <= 0:
                    continue
                other = str(prod_list[j])
                scores[other] = scores.get(other, 0.0) + float(val) * weight
        except Exception:
            return

    for p in purchased:
        add_co_scores(str(p), weight=7.0)
    for p in cart:
        add_co_scores(str(p), weight=3.0)
    for p in viewed:
        add_co_scores(str(p), weight=1.0)

    try:
        for i, p in enumerate(top_products[:50]):
            pid = str(p)
            scores[pid] = scores.get(pid, 0.0) + max(0.3, 1.0 - i * 0.02)
    except Exception:
        pass

    exclude = set(map(str, purchased + cart))
    ranked = [p for p, s in sorted(scores.items(), key=lambda x: -x[1]) if p not in exclude]
    return [r for r in ranked[:top_k]]

def write_combined_from_db(combined_path: Path):
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    interactions = get_all_interactions()

    event_weights = {'view': 1, 'cart': 3, 'purchase': 7, 'remove_cart': -1}
    user_product_event = {}

    for row in interactions:
        uid = row['user_id']
        pc = row['product_code']
        et = row['event_type']
        key = (uid, pc)

        if et == 'remove_cart':
            if key in user_product_event and user_product_event[key] == 'cart':
                del user_product_event[key]
            continue

        current_weight = event_weights.get(user_product_event.get(key, 'view'), 0)
        new_weight = event_weights.get(et, 0)

        if new_weight > current_weight:
            user_product_event[key] = et

    with open(combined_path, 'w', newline='') as out:
        out_writer = csv.writer(out)
        out_writer.writerow(['user_id', 'product_id', 'event_type'])
        for (uid, pc), et in user_product_event.items():
            out_writer.writerow([uid, pc, et])

    return combined_path

def read_products():
    products = []
    try:
        with open(PRODUCTS_CSV, newline='') as f:
            rdr = csv.DictReader(f)
            products = list(rdr)
    except Exception:
        pass
    return products

@app.route('/', methods=['GET', 'POST'])
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    products = read_products()
    active_user = session.get('user_id')

    recommendations = []
    try:
        from unified_recommender import get_unified_recommender
        recommender = get_unified_recommender()

        recommender.load_product_points()
        recommender.load_brand_preferences()

        if recommender.collab_model:
            recommender.collab_model.build_interaction_matrix()

        if active_user:
            uid = str(active_user)
            recs = recommender.get_recommendations(uid, n=12)
            recommendations = recs
    except Exception as e:
        app.logger.error(f"Error getting unified recommendations: {e}")
        recommendations = []

    return render_template('index.html', products=products, active_user=active_user, recommendations=recommendations)

@app.route('/user/<user_id>')
def user_page(user_id):
    uc, top_by_cluster, top_products, prod_co = load_models()
    if uc is None:
        products = read_products()
        return render_template('user.html', user_id=user_id, cluster=None, recommendations=[], co_recs=[], products=products)
    user_id_str = str(user_id)
    users = list(uc['users'])
    if user_id_str not in [str(u) for u in users]:
        products = read_products()
        return render_template('user.html', user_id=user_id_str, cluster=None, recommendations=[], co_recs=[], products=products)
    idx = [str(u) for u in users].index(user_id_str)
    cluster = int(uc['labels'][idx])
    recs = top_by_cluster.get(cluster, [])

    co_recs = []
    purchased = set()
    try:
        interactions = get_user_interactions(user_id_str)
        for p in interactions.get('purchased', []):
            purchased.add(p)
    except Exception:
        purchased = set()
    if prod_co and purchased:
        prod_list = prod_co.get('products', [])
        prod_to_idx = {int(p): i for i, p in enumerate(prod_list)}
        scores = {}
        for p in purchased:
            if p in prod_to_idx:
                row = prod_co['co'][prod_to_idx[p]]
                for j, val in enumerate(row):
                    if val > 0:
                        other = int(prod_list[j])
                        scores[other] = scores.get(other, 0) + float(val)
        co_recs = [p for p, _ in sorted(scores.items(), key=lambda x: -x[1])][:10]

    products = read_products()
    live_recs = compute_live_recommendations(user_id_str, top_k=12)

    prod_map = {str(p.get('product_code')): p for p in products}
    rec_products = [prod_map.get(str(pid)) for pid in recs]
    rec_products = [p for p in rec_products if p]
    live_products = [prod_map.get(str(pid)) for pid in live_recs]
    live_products = [p for p in live_products if p]
    co_products = [prod_map.get(str(pid)) for pid in co_recs]
    co_products = [p for p in co_products if p]

    return render_template('user.html', user_id=user_id_str, cluster=cluster, recommendations=rec_products, co_recs=co_products, products=products, live_recs=live_products)

@app.route('/action', methods=['POST'])
def action():
    try:
        app.logger.debug('action(): form keys=%s form=%s session_user=%s', list(request.form.keys()), {k: request.form.get(k) for k in request.form.keys()}, session.get('user_id'))
    except Exception:
        app.logger.exception('Failed to log action request form')
    user_id = request.form.get('user_id') or session.get('user_id')
    product_id = request.form.get('product_id')
    event_type = request.form.get('event_type')
    if not (user_id and product_id and event_type):
        flash('Missing fields', 'error')
        return redirect(url_for('index'))

    uid = str(user_id)
    if event_type == 'view':
        append_interaction(uid, product_id, 'view')
        app.logger.info("CSV append view user=%s product=%s", uid, product_id)
    elif event_type == 'cart':
        append_interaction(uid, product_id, 'cart')
        app.logger.info("CSV append cart user=%s product=%s", uid, product_id)
        try:
            scart = session.get('cart', [])
            if product_id not in scart:
                scart.append(product_id)
            session['cart'] = scart
            app.logger.debug('session.cart updated for user=%s: %s', uid, session.get('cart'))
        except Exception:
            app.logger.exception('Failed to update session cart for user=%s', uid)
    elif event_type == 'purchase':
        append_interaction(uid, product_id, 'purchase')
        app.logger.info("CSV append purchase user=%s product=%s", uid, product_id)
        try:
            scart = session.get('cart', [])
            if product_id in scart:
                scart = [p for p in scart if p != product_id]
            session['cart'] = scart
            app.logger.debug('session.cart after purchase for user=%s: %s', uid, session.get('cart'))
        except Exception:
            app.logger.exception('Failed to update session cart after purchase for user=%s', uid)
        redirect_url = url_for('user_page', user_id=uid)
    elif event_type == 'not_interested':
        append_interaction(uid, product_id, 'not_interested')
        app.logger.info("CSV append not_interested user=%s product=%s", uid, product_id)
        flash('Got it! We\'ll show you fewer products like this.', 'info')

    update_product_points(product_id, event_type)
    update_brand_preferences(uid, product_id, event_type)

    combined = write_combined_from_db(Path('models') / 'interaction_combined.csv')
    live = []
    try:
        from unified_recommender import get_unified_recommender
        recommender = get_unified_recommender()

        if recommender.rl_model:
            recommender.rl_model.learn_from_interaction(uid, product_id, event_type)
            recommender.rl_model.save_model()

        if recommender.collab_model:
            recommender.collab_model.build_interaction_matrix()
            recommender.collab_model.train()
            recommender.collab_model.save_model()

        recommender.load_product_points()
        recommender.load_brand_preferences()

        uid2 = session.get('user_id')
        if uid2:
            recs = recommender.get_recommendations(str(uid2), n=12)
            live = recs

        flash('Your action was saved. Recommendations updated!', 'info')
    except Exception as e:
        app.logger.error(f"Error updating recommendations: {e}")
        flash(f'Action saved.', 'info')

    if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.is_json or request.accept_mimetypes.accept_json:
        payload = {'status': 'ok', 'message': 'Saved', 'live_recs': live}
        try:
            if event_type == 'cart':
                payload['redirect'] = url_for('cart')
            elif event_type == 'purchase':
                payload['redirect'] = locals().get('redirect_url') or url_for('user_page', user_id=uid)
        except Exception:
            pass
        return payload

    return redirect(url_for('user_page', user_id=uid))

@app.route('/browse')
def browse():
    products = read_products()
    active_user = session.get('user_id')
    q = request.args.get('q')

    if q:
        ql = q.lower()

        categories = set(p.get('category', '').lower() for p in products)
        is_category_search = ql in categories

        if is_category_search and active_user:
            try:
                from unified_recommender import get_unified_recommender
                recommender = get_unified_recommender()

                recs = recommender.get_category_recommendations(str(active_user), q, n=50)

                products = []
                for rec in recs:
                    product = recommender.product_dict.get(rec['product_code'])
                    if product:
                        product_copy = dict(product)
                        product_copy['is_preferred_brand'] = rec.get('preferred_brand', False)
                        products.append(product_copy)
            except Exception as e:
                app.logger.error(f"Error in brand-aware search: {e}")
                products = [p for p in products if ql in str(p.get('product_name','')).lower() or ql in str(p.get('category','')).lower() or ql in str(p.get('brand','')).lower()]
        else:
            products = [p for p in products if ql in str(p.get('product_name','')).lower() or ql in str(p.get('category','')).lower() or ql in str(p.get('brand','')).lower()]

    if request.args.get('view') == 'simple':
        return render_template('products_simple.html', products=products)
    return render_template('browse.html', products=products, active_user=active_user)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET':
        return render_template('login.html')
    email = request.form.get('email')
    password = request.form.get('password')
    if not (email and password):
        flash('Missing email or password', 'error')
        return redirect(url_for('login'))
    user = find_user_by_email(email)
    if not user:
        flash('Invalid credentials', 'error')
        return redirect(url_for('login'))
    if not pbkdf2_sha256.verify(password, user.get('password_hash', '')):
        flash('Invalid credentials', 'error')
        return redirect(url_for('login'))
    session['user_id'] = user.get('user_id')
    session['display_name'] = user.get('display_name')
    try:
        interactions = get_user_interactions(user.get('user_id'))
        session['cart'] = interactions.get('cart', [])
    except Exception:
        session['cart'] = []
    return redirect(url_for('index'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'GET':
        return render_template('register.html')
    email = request.form.get('email')
    password = request.form.get('password')
    display_name = request.form.get('display_name') or ''
    if not (email and password):
        flash('Missing email or password', 'error')
        return redirect(url_for('register'))
    if find_user_by_email(email):
        flash('Email already registered', 'error')
        return redirect(url_for('register'))
    password_hash = pbkdf2_sha256.hash(password)
    new_user_id = create_user(email, password_hash, display_name)
    session['user_id'] = new_user_id
    session['display_name'] = display_name
    session['cart'] = []
    app.logger.info("New user registered: user_id=%s email=%s", new_user_id, email)
    return redirect(url_for('index'))

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('display_name', None)
    session.pop('cart', None)
    return redirect(url_for('login'))

@app.route('/product/<product_id>')
def product_detail(product_id):
    products = read_products()
    product = next((p for p in products if str(p.get('product_code')) == str(product_id)), None)
    active_user = session.get('user_id')
    cluster_recs = []
    co_recs = []
    uc, top_by_cluster, top_products, prod_co = load_models()
    if active_user and uc is not None:
        try:
            uid = str(active_user)
            users = [str(u) for u in list(uc['users'])]
            if uid in users:
                idx = users.index(uid)
                cluster = int(uc['labels'][idx])
                cluster_recs = top_by_cluster.get(cluster, [])
        except Exception:
            pass
    if prod_co:
        prod_list = prod_co.get('products', [])
        prod_to_idx = {str(p): i for i, p in enumerate(prod_list)}
        try:
            if product_id in prod_to_idx:
                row = prod_co['co'][prod_to_idx[product_id]]
                scored = [(prod_list[i], float(row[i])) for i in range(len(row)) if row[i] > 0]
                scored.sort(key=lambda x: -x[1])
                co_recs = [p for p, s in scored][:10]
        except Exception:
            pass
    return render_template('product.html', product=product or {'product_name': 'Unknown', 'category': '', 'price': ''}, active_user=active_user, cluster_recs=cluster_recs, co_recs=co_recs)

@app.route('/set_user', methods=['POST'])
def set_user():
    user_id = request.form.get('user_id')
    if user_id:
        session['user_id'] = user_id
    return redirect(url_for('index'))

@app.route('/cart')
def cart():
    cart_items = session.get('cart', [])
    products = read_products()
    items = [next((p for p in products if str(p.get('product_code')) == str(pid)), {'product_code': pid, 'product_name': 'Unknown', 'price': '0'}) for pid in cart_items]
    return render_template('cart.html', cart_items=items)

@app.route('/add_to_cart', methods=['POST'])
def add_to_cart():
    pid = request.form.get('product_id')
    if not pid:
        return redirect(url_for('browse'))
    cart = session.get('cart', [])
    if pid not in cart:
        cart.append(pid)
    session['cart'] = cart
    uid = session.get('user_id')
    if uid:
        append_interaction(str(uid), pid, 'cart')
        app.logger.info("CSV append add_to_cart user=%s product=%s", uid, pid)

        update_product_points(pid, 'cart')
        update_brand_preferences(uid, pid, 'cart')

        try:
            from unified_recommender import get_unified_recommender
            recommender = get_unified_recommender()

            if recommender.rl_model:
                recommender.rl_model.learn_from_interaction(str(uid), pid, 'cart')
                recommender.rl_model.save_model()

            if recommender.collab_model:
                recommender.collab_model.build_interaction_matrix()
                recommender.collab_model.train()
                recommender.collab_model.save_model()

            recommender.load_product_points()
            recommender.load_brand_preferences()

        except Exception as e:
            app.logger.error(f"Error retraining models in add_to_cart: {e}")

    if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.is_json or request.accept_mimetypes.accept_json:
        live = []
        try:
            if uid:
                from unified_recommender import get_unified_recommender
                recommender = get_unified_recommender()
                recs = recommender.get_recommendations(str(uid), n=12)
                live = recs
        except Exception:
            live = []
        return {'status': 'ok', 'message': 'Added to cart', 'live_recs': live}

    flash('Added to cart', 'success')
    ref = request.headers.get('Referer')
    if ref:
        return redirect(ref)
    return redirect(url_for('cart'))

@app.route('/api/live_recs')
def api_live_recs():
    user_id = request.args.get('user_id') or session.get('user_id')
    if not user_id:
        return {'live_recs': []}
    try:
        lr = compute_live_recommendations(str(user_id), top_k=12)
        products = read_products()
        prod_map = {str(p['product_code']): p for p in products}
        live = [prod_map.get(str(pid)) for pid in lr]
        live = [p for p in live if p]
    except Exception:
        live = []
    return {'live_recs': live}

@app.route('/remove_from_cart', methods=['POST'])
def remove_from_cart():
    pid = request.form.get('product_id')
    cart = session.get('cart', [])
    if pid in cart:
        cart.remove(pid)
    session['cart'] = cart
    uid = session.get('user_id')
    if uid:
        remove_from_cart_csv(str(uid), pid)
    return redirect(url_for('cart'))

@app.route('/checkout', methods=['POST'])
def checkout():
    user = session.get('user_id')
    cart_items = session.get('cart', [])
    if not user or not cart_items:
        return redirect(url_for('cart'))
    uid = str(user)
    for pid in cart_items:
        append_interaction(uid, pid, 'purchase')
        app.logger.info("CSV append checkout purchase user=%s product=%s", uid, pid)
        update_product_points(pid, 'purchase')
        update_brand_preferences(uid, pid, 'purchase')

    session['cart'] = []

    try:
        from unified_recommender import get_unified_recommender
        recommender = get_unified_recommender()

        if recommender.rl_model:
            for pid in cart_items:
                recommender.rl_model.learn_from_interaction(uid, pid, 'purchase')
            recommender.rl_model.save_model()

        if recommender.collab_model:
            recommender.collab_model.build_interaction_matrix()
            recommender.collab_model.train()
            recommender.collab_model.save_model()

        recommender.load_product_points()
        recommender.load_brand_preferences()

        flash('Checkout completed! Recommendations updated.', 'success')
    except Exception as e:
        app.logger.error(f"Error retraining after checkout: {e}")
        flash('Checkout completed.', 'success')

    return redirect(url_for('user_page', user_id=user))

@app.route('/debug/user_interactions')
def debug_user_interactions():
    secret = request.args.get('debug_secret')
    allowed = (request.remote_addr in ('127.0.0.1', '::1')) or (secret and secret == os.environ.get('DEBUG_SECRET'))
    if not allowed:
        return {'error': 'forbidden'}, 403
    user_id = request.args.get('user_id') or session.get('user_id')
    if not user_id:
        return {'error': 'missing user_id'}, 400
    interactions = get_user_interactions(str(user_id))
    return {'user_id': str(user_id), 'interactions': interactions}

@app.route('/analytics')
def analytics():
    import sys
    sys.path.insert(0, str(BASE_DIR / 'src'))

    try:
        from visualizer import ModelVisualizer

        current_user = session.get('user_id')

        visualizer = ModelVisualizer(
            products_csv=str(PRODUCTS_CSV),
            interactions_csv=str(INTERACTIONS_CSV),
            rl_model_path=str(BASE_DIR / 'models' / 'rl_model.json'),
            collab_model_path=str(BASE_DIR / 'models' / 'collaborative_model.json')
        )

        graphs = visualizer.generate_all_visualizations(user_id=current_user)

        return render_template('analytics.html',
                             graphs=graphs,
                             user_id=current_user)
    except Exception as e:
        app.logger.error(f"Analytics error: {e}")
        import traceback
        traceback.print_exc()
        return render_template('analytics.html',
                             graphs={},
                             error=str(e),
                             user_id=session.get('user_id'))

if __name__ == '__main__':
    app.run(debug=True)
