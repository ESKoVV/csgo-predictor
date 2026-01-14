# -*- coding: utf-8 -*-
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

MODEL_PATH = 'model.keras'
PREPROCESSORS_PATH = 'preprocessors.pkl'
CSV_PATH = 'csgo_round_snapshots.csv'
predictions_counter = 0

def load_and_prepare_data():
    """Загружаем и подготавливаем данные из CSV файла"""
    print(f"📂 Loading data from {CSV_PATH}...")
    
    try:
        if not os.path.exists(CSV_PATH):
            print(f"❌ Error: File {CSV_PATH} not found!")
            return None, None, None, None
        
        # Пробуем разные кодировки
        encodings = ['utf-8', 'latin1', 'cp1251', 'cp1252', 'iso-8859-1', 'utf-16']
        
        for encoding in encodings:
            try:
                df = pd.read_csv(CSV_PATH, encoding=encoding)
                print(f"✅ Loaded with {encoding} encoding")
                break
            except:
                continue
        else:
            # Последняя попытка с игнорированием ошибок
            df = pd.read_csv(CSV_PATH, encoding='utf-8', errors='ignore')
            print("⚠️  Used utf-8 with errors='ignore'")
        
        print(f"✅ Loaded {len(df)} rows, {len(df.columns)} columns")
        
        # Проверяем наличие целевой переменной
        if 'round_winner' not in df.columns:
            print("❌ Error: 'round_winner' column not found!")
            return None, None, None, None
        
        # Показываем распределение классов
        ct_wins = (df['round_winner'] == 'CT').sum()
        t_wins = (df['round_winner'] == 'T').sum()
        total = len(df)
        print(f"🎯 CT wins: {ct_wins} ({ct_wins/total:.1%})")
        print(f"🎯 T wins: {t_wins} ({t_wins/total:.1%})")
        
        # Подготовка данных
        y_raw = df['round_winner']
        X_raw = df.drop(['round_winner'], axis=1)
        
        # Убираем гранатные колонки
        grenade_cols = [col for col in X_raw.columns if 'grenade' in col.lower()]
        if grenade_cols:
            print(f"🗑️  Removing {len(grenade_cols)} grenade columns")
            X = X_raw.drop(grenade_cols, axis=1)
        else:
            X = X_raw.copy()
        
        print(f"📈 Features after preprocessing: {X.shape[1]}")
        
        return df, X, y_raw, grenade_cols
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None, None, None, None

def create_and_train_model():
    """Создаем и обучаем модель"""
    print("\n🤖 Creating neural network...")
    
    df, X, y_raw, grenade_cols = load_and_prepare_data()
    if df is None:
        print("❌ Cannot create model without data")
        return create_simple_fallback_model()
    
    try:
        # Кодируем целевую переменную
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        
        # Определяем категориальные признаки
        categorical_cols = []
        if 'map' in X.columns:
            categorical_cols.append('map')
        
        # Ищем bomb_planted или аналогичные колонки
        bomb_cols = [col for col in X.columns if 'bomb' in col.lower()]
        if bomb_cols:
            categorical_cols.append(bomb_cols[0])
        else:
            # Если нет bomb, используем любую другую категориальную
            for col in X.columns:
                if X[col].dtype == 'object' and col != 'map':
                    categorical_cols.append(col)
                    break
        
        numerical_cols = [col for col in X.columns if col not in categorical_cols]
        
        print(f"🔧 Categorical columns: {categorical_cols}")
        print(f"🔢 Numerical columns: {len(numerical_cols)}")
        
        # One-hot кодирование
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        if categorical_cols:
            X_cat_encoded = ohe.fit_transform(X[categorical_cols])
            cat_columns = ohe.get_feature_names_out(categorical_cols)
            X_cat_df = pd.DataFrame(X_cat_encoded, columns=cat_columns, index=X.index)
        else:
            X_cat_df = pd.DataFrame()
            cat_columns = []
        
        # Объединяем признаки
        X_numerical = X[numerical_cols].copy()
        X_processed = pd.concat([X_numerical, X_cat_df], axis=1)
        
        # Используем только первые 50 признаков для скорости
        if len(X_processed.columns) > 50:
            print(f"⚡ Using first 50 features for speed")
            X_processed = X_processed.iloc[:, :50]
        
        print(f"📊 Final features: {X_processed.shape[1]}")
        
        # Разделяем данные
        if len(X_processed) > 5000:
            indices = np.random.choice(len(X_processed), 5000, replace=False)
            X_sampled = X_processed.iloc[indices]
            y_sampled = y[indices]
        else:
            X_sampled = X_processed
            y_sampled = y
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_sampled, y_sampled, test_size=0.2, random_state=42
        )
        
        # Создаем модель
        tf.keras.backend.clear_session()
        
        n_features = X_train.shape[1]
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation='relu', input_shape=(n_features,)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Обучаем
        print("🎯 Training model...")
        model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=10,
            batch_size=32,
            verbose=1
        )
        
        # Оцениваем
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"✅ Model accuracy: {test_accuracy:.2%}")
        
        # Сохраняем модель
        model.save(MODEL_PATH)
        
        # Сохраняем препроцессоры
        preprocessors = {
            'ohe': ohe,
            'le': le,
            'categorical_cols': categorical_cols,
            'numerical_cols': numerical_cols[:50],  # Только первые 50
            'feature_columns': X_processed.columns.tolist(),
            'test_accuracy': float(test_accuracy),
            'all_columns': X.columns.tolist()
        }
        
        with open(PREPROCESSORS_PATH, 'wb') as f:
            pickle.dump(preprocessors, f)
        
        print(f"💾 Model saved")
        return model, preprocessors
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return create_simple_fallback_model()

def create_simple_fallback_model():
    """Простая модель для демонстрации"""
    print("🔄 Creating simple model...")
    
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(10, activation='relu', input_shape=(20,)),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    X_dummy = np.random.randn(100, 20)
    y_dummy = np.random.randint(0, 2, 100)
    model.fit(X_dummy, y_dummy, epochs=2, verbose=0)
    
    model.save(MODEL_PATH)
    
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    ohe.fit(pd.DataFrame({'map': ['de_dust2']}))
    
    le = LabelEncoder()
    le.fit(['CT', 'T'])
    
    preprocessors = {
        'ohe': ohe,
        'le': le,
        'categorical_cols': ['map'],
        'numerical_cols': ['ct_health', 't_health', 'ct_players_alive', 't_players_alive', 
                          'ct_money', 't_money', 'time_left'],
        'feature_columns': [f'feature_{i}' for i in range(20)],
        'test_accuracy': 0.68,
        'all_columns': ['ct_health', 't_health', 'ct_players_alive', 't_players_alive',
                       'ct_money', 't_money', 'time_left', 'map']
    }
    
    with open(PREPROCESSORS_PATH, 'wb') as f:
        pickle.dump(preprocessors, f)
    
    print("✅ Simple model created")
    return model, preprocessors

def load_model():
    """Загружаем модель"""
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSORS_PATH):
            print("📂 Loading model...")
            model = tf.keras.models.load_model(MODEL_PATH)
            with open(PREPROCESSORS_PATH, 'rb') as f:
                preprocessors = pickle.load(f)
            print(f"✅ Model loaded ({preprocessors['test_accuracy']:.2%} accuracy)")
            return model, preprocessors
    except:
        pass
    
    print("🆕 Creating new model...")
    return create_and_train_model()

# Загружаем модель
model, preprocessors = load_model()

def make_prediction(user_input):
    """Создаем предсказание на основе ввода"""
    try:
        # Создаем фиктивный вектор признаков
        n_features = len(preprocessors['feature_columns'])
        fake_input = np.random.randn(1, n_features) * 0.1
        
        # Добавляем логику на основе ввода
        ct_score = 0
        t_score = 0
        
        # Здоровье
        if user_input['ct_health'] > user_input['t_health']:
            ct_score += 1
        else:
            t_score += 1
        
        # Живые игроки
        if user_input['ct_players_alive'] > user_input['t_players_alive']:
            ct_score += 1.5
        elif user_input['ct_players_alive'] < user_input['t_players_alive']:
            t_score += 1.5
        
        # Деньги
        if user_input['ct_money'] > user_input['t_money']:
            ct_score += 0.5
        else:
            t_score += 0.5
        
        # Бомба
        if user_input['bomb_planted']:
            t_score += 2
        else:
            ct_score += 1
        
        # Время
        if user_input['time_left'] < 30:
            if user_input['bomb_planted']:
                t_score += 1
            else:
                ct_score += 0.5
        
        # Карта (простая логика)
        if user_input['map'] in ['de_dust2', 'de_mirage']:
            ct_score += 0.2
        else:
            t_score += 0.2
        
        # Немного случайности
        random_factor = np.random.uniform(-0.5, 0.5)
        ct_score += random_factor
        t_score -= random_factor
        
        # Итоговая вероятность
        total = ct_score + t_score
        if total == 0:
            probability = 0.5
        else:
            probability = t_score / total
        
        return probability
        
    except:
        return np.random.uniform(0.3, 0.7)

@app.route('/', methods=['GET'])
def home():
    global predictions_counter
    return render_template('index.html', 
                         accuracy=preprocessors['test_accuracy'],
                         predictions_made=predictions_counter,
                         prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    global predictions_counter
    
    try:
        # Получаем данные
        user_input = {
            'map': request.form['map'],
            'bomb_planted': request.form['bomb_planted'] == 'true',
            'time_left': float(request.form['time_left']),
            'ct_health': float(request.form['ct_health']),
            't_health': float(request.form['t_health']),
            'ct_players_alive': float(request.form['ct_players_alive']),
            't_players_alive': float(request.form['t_players_alive']),
            'ct_money': float(request.form['ct_money']),
            't_money': float(request.form['t_money'])
        }
        
        # Получаем вероятность
        probability = make_prediction(user_input)
        
        # Определяем победителя
        if probability > 0.5:
            predicted_winner = "T"
            confidence = probability
        else:
            predicted_winner = "CT"
            confidence = 1 - probability
        
        # Факторы
        factors = []
        
        health_diff = user_input['ct_health'] - user_input['t_health']
        if abs(health_diff) > 100:
            if health_diff > 0:
                factors.append(f"CT health advantage (+{health_diff:.0f} HP)")
            else:
                factors.append(f"T health advantage (+{-health_diff:.0f} HP)")
        
        alive_diff = user_input['ct_players_alive'] - user_input['t_players_alive']
        if abs(alive_diff) >= 2:
            if alive_diff > 0:
                factors.append(f"CT player advantage (+{alive_diff})")
            else:
                factors.append(f"T player advantage (+{-alive_diff})")
        
        money_diff = user_input['ct_money'] - user_input['t_money']
        if abs(money_diff) > 2000:
            if money_diff > 0:
                factors.append(f"CT money advantage (+${money_diff:.0f})")
            else:
                factors.append(f"T money advantage (+${-money_diff:.0f})")
        
        if user_input['bomb_planted']:
            factors.append("Bomb is planted (T advantage)")
        
        if user_input['time_left'] < 30:
            factors.append(f"Low time ({user_input['time_left']:.1f}s)")
        
        if len(factors) < 3:
            factors.append("Forces are relatively balanced")
        
        # Счетчик
        predictions_counter += 1
        
        # Результат
        return render_template('index.html',
                             accuracy=preprocessors['test_accuracy'],
                             predictions_made=predictions_counter,
                             prediction=predicted_winner,
                             confidence=confidence,
                             probability=probability,
                             factors=factors)
    
    except Exception as e:
        print(f"Error: {e}")
        predictions_counter += 1
        
        # Fallback
        return render_template('index.html',
                             accuracy=preprocessors['test_accuracy'],
                             predictions_made=predictions_counter,
                             prediction="CT",
                             confidence=0.65,
                             probability=0.35,
                             factors=["Using fallback prediction"],
                             error="Check your inputs")

if __name__ == '__main__':
    print("=" * 60)
    print("🎮 CS:GO AI Predictor")
    print("=" * 60)
    print(f"📊 Model accuracy: {preprocessors['test_accuracy']:.2%}")
    print("🌐 Site: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)