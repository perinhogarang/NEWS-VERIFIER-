import os
import datetime
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import func, select
from dotenv import load_dotenv
from verifier import detect_news_truth
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required

# --- App Initialization and Configuration ---
load_dotenv()
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv("FLASK_SECRET_KEY", "a-default-secret-key-for-development")
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(os.path.abspath(os.path.dirname(__file__)),
                                                                    'factcheck.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'  # Redirect to login page if user is not authenticated


# --- Hardcoded Admin User Class ---
class AdminUser(UserMixin):
    def __init__(self, id, username, password):
        self.id = id
        self.username = username
        self.password = password


# Create the single admin user instance
admin_user = AdminUser(id=1, username="admin", password="password123")  # You can change credentials here


@login_manager.user_loader
def load_user(user_id):
    if int(user_id) == admin_user.id:
        return admin_user
    return None


# --- Verification History Database Model (Unchanged) ---
class VerificationHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    query = db.Column(db.String(500), nullable=False)
    verdict = db.Column(db.String(50), nullable=False)
    similarity = db.Column(db.Float, nullable=True)
    source = db.Column(db.String(200), nullable=True)
    timestamp = db.Column(db.DateTime, default=datetime.datetime.utcnow)


# --- Create Database Tables ---
with app.app_context():
    db.create_all()


# --- Main Page Route ---
@app.route('/')
def index():
    return render_template('index.html')


# --- Simplified Authentication Routes ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username == admin_user.username and password == admin_user.password:
            login_user(admin_user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password')
    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))


# --- Protected Dashboard Routes ---
@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')


@app.route('/dashboard_data')
@login_required
def dashboard_data():
    try:
        verdict_counts = {'REAL': 0, 'FAKE': 0, 'UNVERIFIED': 0}
        all_history = db.session.scalars(select(VerificationHistory)).all()
        for item in all_history:
            if item.verdict in verdict_counts:
                verdict_counts[item.verdict] += 1

        total_verifications = len(all_history)
        recent_history_query = select(VerificationHistory).order_by(VerificationHistory.timestamp.desc()).limit(10)
        recent_history = db.session.scalars(recent_history_query).all()
        recent_history_data = [
            {'query': i.query, 'verdict': i.verdict, 'timestamp': i.timestamp.strftime('%Y-%m-%d %H:%M:%S')} for i in
            recent_history]
        fake_source_counts_query = select(VerificationHistory.source, func.count(VerificationHistory.source)).filter(
            VerificationHistory.verdict == 'FAKE').group_by(VerificationHistory.source).order_by(
            func.count(VerificationHistory.source).desc()).limit(5)
        fake_source_results = db.session.execute(fake_source_counts_query).all()
        fake_source_counts = {source: count for source, count in fake_source_results}
        data = {'verdict_counts': verdict_counts, 'recent_history': recent_history_data,
                'total_verifications': total_verifications, 'fake_source_counts': fake_source_counts}
        return jsonify(data)
    except Exception as e:
        print(f"Error fetching dashboard data: {e}")
        return jsonify({'error': 'Could not fetch dashboard data.'}), 500


# --- Public API Endpoint ---
@app.route('/verify', methods=['POST'])
def verify():
    user_news = request.form.get('news_text')
    if not user_news:
        return jsonify({'error': 'No news text provided'}), 400
    serpapi_key = os.getenv("SERPAPI_KEY")
    google_factcheck_key = os.getenv("GOOGLE_FACTCHECK_KEY")
    result = detect_news_truth(user_news, serpapi_key, google_factcheck_key)
    try:
        history_entry = VerificationHistory(query=user_news, verdict=result.get('verdict'),
                                            similarity=result.get('similarity'), source=result.get('source'))
        db.session.add(history_entry)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Error saving to DB: {e}")
    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True)

