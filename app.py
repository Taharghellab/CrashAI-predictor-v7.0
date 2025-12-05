import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from flask import Flask, request, jsonify, render_template, session, make_response
from flask_socketio import SocketIO, emit
from flask_cors import CORS
from flask_session import Session
import redis
import joblib
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import tensorflow as tf
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. الإعدادات الأساسية لـ Railway
# ==========================================
app = Flask(__name__, static_folder='static', template_folder='templates')

# إعدادات Railway (يتم تعيينها تلقائياً)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-key-change-in-production')
app.config['SESSION_TYPE'] = 'redis'
app.config['SESSION_PERMANENT'] = False
app.config['SESSION_USE_SIGNER'] = True
app.config['SESSION_REDIS'] = redis.from_url(os.environ.get('REDIS_URL', 'redis://localhost:6379'))
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=7)

# CORS إعدادات متقدمة
CORS(app, 
    resources={
        r"/*": {
            "origins": [
                "http://localhost:3000",
                "http://localhost:8080",
                "https://*.railway.app",
                "https://*.vercel.app",
                "*"  # للتطوير - غير آمن للإنتاج
            ],
            "methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization", "X-Requested-With"],
            "supports_credentials": True,
            "expose_headers": ["Content-Type", "Authorization"]
        }
    }
)

Session(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# ==========================================
# 2. مدير النماذج الذكية
# ==========================================
class ModelManager:
    def __init__(self):
        self.models = {}
        self.model_performance = {}
        self.load_or_create_models()
    
    def load_or_create_models(self):
        """تحميل النماذج الموجودة أو إنشاء جديدة"""
        try:
            # XGBoost Model
            self.models['xgboost'] = joblib.load('models/xgboost_model.pkl')
        except:
            self.models['xgboost'] = XGBRegressor(n_estimators=100, random_state=42)
            
        try:
            # Random Forest
            self.models['random_forest'] = joblib.load('models/random_forest.pkl')
        except:
            self.models['random_forest'] = RandomForestRegressor(n_estimators=50, random_state=42)
        
        # LSTM Model
        self.models['lstm'] = self.create_lstm_model()
        
        print("✅ All models loaded/created successfully")
    
    def create_lstm_model(self):
        """إنشاء نموذج LSTM"""
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(5, 4)),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def predict(self, features):
        """التنبؤ باستخدام جميع النماذج"""
        predictions = {}
        
        # تحويل الميزات للأشكال المناسبة
        xgb_features = np.array(features).reshape(1, -1)
        lstm_features = np.array(features).reshape(1, 5, 4)
        
        # تنبؤ XGBoost
        predictions['xgboost'] = float(self.models['xgboost'].predict(xgb_features)[0])
        
        # تنبؤ Random Forest
        predictions['random_forest'] = float(self.models['random_forest'].predict(xgb_features)[0])
        
        # تنبؤ LSTM
        predictions['lstm'] = float(self.models['lstm'].predict(lstm_features, verbose=0)[0][0])
        
        # المتوسط المرجح
        final_prediction = np.mean(list(predictions.values()))
        
        return {
            'final': max(1.01, final_prediction),
            'details': predictions,
            'confidence': self.calculate_confidence(predictions)
        }
    
    def calculate_confidence(self, predictions):
        """حساب ثقة التنبؤ"""
        values = list(predictions.values())
        std = np.std(values)
        confidence = max(10, 100 - (std * 100))
        return min(99, confidence)
    
    def train(self, X, y, model_type='all'):
        """تدريب النماذج"""
        if model_type == 'all' or model_type == 'xgboost':
            self.models['xgboost'].fit(X, y)
            joblib.dump(self.models['xgboost'], 'models/xgboost_model.pkl')
        
        if model_type == 'all' or model_type == 'random_forest':
            self.models['random_forest'].fit(X, y)
            joblib.dump(self.models['random_forest'], 'models/random_forest.pkl')
        
        if model_type == 'all' or model_type == 'lstm':
            self.models['lstm'].fit(X, y, epochs=10, verbose=0, batch_size=32)

model_manager = ModelManager()

# ==========================================
# 3. نظام المراقبة والتتبع
# ==========================================
class GameObserver:
    def __init__(self):
        self.history = []
        self.performance = {
            'total_rounds': 0,
            'correct_predictions': 0,
            'accuracy': 0,
            'learning_progress': []
        }
    
    def record_round(self, game_data, prediction, actual_result):
        """تسجيل جولة جديدة"""
        round_data = {
            'id': len(self.history) + 1,
            'timestamp': datetime.now().isoformat(),
            'game_data': game_data,
            'prediction': prediction,
            'actual': actual_result,
            'is_correct': abs(prediction - actual_result) < 0.5  # هامش خطأ 0.5x
        }
        
        self.history.append(round_data)
        self.update_performance(round_data)
        
        # إشعار WebSocket
        socketio.emit('new_round', round_data)
        
        # تحديث النماذج كل 10 جولات
        if len(self.history) % 10 == 0:
            self.retrain_models()
        
        return round_data
    
    def update_performance(self, round_data):
        """تحديث أداء النظام"""
        self.performance['total_rounds'] += 1
        if round_data['is_correct']:
            self.performance['correct_predictions'] += 1
        
        accuracy = (self.performance['correct_predictions'] / 
                   self.performance['total_rounds']) * 100
        self.performance['accuracy'] = accuracy
        
        self.performance['learning_progress'].append({
            'round': self.performance['total_rounds'],
            'accuracy': accuracy,
            'timestamp': datetime.now().isoformat()
        })
        
        # حفظ آخر 100 نقطة فقط
        if len(self.performance['learning_progress']) > 100:
            self.performance['learning_progress'] = self.performance['learning_progress'][-100:]

observer = GameObserver()

# ==========================================
# 4. واجهات API الرئيسية
# ==========================================
@app.route('/')
def index():
    """الصفحة الرئيسية"""
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    """لوحة التحكم"""
    return render_template('dashboard.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """التنبؤ بجولة جديدة"""
    try:
        data = request.json
        
        # استخراج البيانات
        players = data.get('players', [0, 0, 0, 0, 0])
        multipliers = data.get('multipliers', [1.0, 1.0, 1.0, 1.0, 1.0])
        total_bets = data.get('total_bets', 0)
        
        # تحضير الميزات
        features = self.prepare_features(players, multipliers, total_bets)
        
        # التنبؤ
        prediction = model_manager.predict(features)
        
        # إضافة بيانات إضافية
        prediction['timestamp'] = datetime.now().isoformat()
        prediction['features_used'] = features.tolist()
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'system_info': {
                'total_rounds': observer.performance['total_rounds'],
                'accuracy': observer.performance['accuracy']
            }
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/record', methods=['POST'])
def record_result():
    """تسجيل نتيجة الجولة"""
    try:
        data = request.json
        
        round_data = observer.record_round(
            data['game_data'],
            data['prediction'],
            data['actual_result']
        )
        
        return jsonify({
            'success': True,
            'round': round_data,
            'performance': observer.performance
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/performance', methods=['GET'])
def get_performance():
    """الحصول على أداء النظام"""
    return jsonify({
        'success': True,
        'performance': observer.performance,
        'recent_history': observer.history[-10:] if observer.history else []
    })

@app.route('/api/export', methods=['GET'])
def export_data():
    """تصدير جميع البيانات"""
    df = pd.DataFrame(observer.history)
    
    # تحويل لـ JSON
    json_data = df.to_json(orient='records', date_format='iso')
    
    response = make_response(json_data)
    response.headers['Content-Type'] = 'application/json'
    response.headers['Content-Disposition'] = 'attachment; filename=crash_data.json'
    
    return response

# ==========================================
# 5. WebSocket Events
# ==========================================
@socketio.on('connect')
def handle_connect():
    """اتصال WebSocket جديد"""
    print(f"Client connected: {request.sid}")
    emit('connected', {'message': 'Connected to Crash AI Observer', 'time': datetime.now().isoformat()})

@socketio.on('get_live_data')
def handle_live_data():
    """إرسال بيانات حية"""
    emit('live_update', {
        'performance': observer.performance,
        'recent_predictions': observer.history[-5:] if observer.history else []
    })

@socketio.on('disconnect')
def handle_disconnect():
    """انفصال WebSocket"""
    print(f"Client disconnected: {request.sid}")

# ==========================================
# 6. وظائف المساعدة
# ==========================================
def prepare_features(players, multipliers, total_bets):
    """تحضير الميزات للنماذج"""
    # ميزات أساسية
    avg_players = np.mean(players)
    avg_multiplier = np.mean(multipliers)
    volatility = np.std(multipliers) if len(multipliers) > 1 else 0
    player_trend = (players[-1] - players[0]) / (players[0] + 1e-6) if len(players) > 1 else 0
    
    # ميزات مشتقة
    features = np.array([[
        avg_players / 10000.0,
        avg_multiplier / 10.0,
        volatility,
        player_trend,
        total_bets / 100000.0,
        len(players),
        np.max(multipliers) if multipliers else 0,
        np.min(multipliers) if multipliers else 0,
        datetime.now().hour / 24.0,
        datetime.now().weekday() / 7.0
    ]])
    
    return features[:, :4]  # أول 4 ميزات للنماذج البسيطة

# ==========================================
# 7. تشغيل التطبيق
# ==========================================
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    
    # إنشاء المجلدات المطلوبة
    os.makedirs('models', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    
    print(f"🚀 Server starting on port {port}")
    print(f"📊 Dashboard: http://localhost:{port}")
    print(f"🔧 API Base: http://localhost:{port}/api")
    
    socketio.run(app, host='0.0.0.0', port=port, debug=False)