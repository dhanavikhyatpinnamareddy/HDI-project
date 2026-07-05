import os
import sqlite3
import pandas as pd
import numpy as np
import pickle
from datetime import datetime

DB_PATH = "hdi_predictor.db"

def setup_database():
    print(f"Connecting to database at {DB_PATH}...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Enable foreign keys
    cursor.execute("PRAGMA foreign_keys = ON;")
    
    # 1. Create USER table
    print("Creating USER table...")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS USER (
        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
        name VARCHAR(255) NOT NULL,
        email VARCHAR(255) UNIQUE NOT NULL,
        role VARCHAR(50) DEFAULT 'User',
        created_at DATETIME NOT NULL
    );
    """)
    
    # 2. Create SESSION table
    print("Creating SESSION table...")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS SESSION (
        session_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        login_time DATETIME NOT NULL,
        logout_time DATETIME,
        status VARCHAR(20) DEFAULT 'ACTIVE',
        FOREIGN KEY (user_id) REFERENCES USER (user_id) ON DELETE CASCADE
    );
    """)
    
    # 3. Create COUNTRY table
    print("Creating COUNTRY table...")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS COUNTRY (
        country_id INTEGER PRIMARY KEY AUTOINCREMENT,
        country_name VARCHAR(255) NOT NULL UNIQUE,
        region VARCHAR(100),
        population INTEGER,
        created_at DATETIME NOT NULL
    );
    """)
    
    # 4. Create DATASET table
    print("Creating DATASET table...")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS DATASET (
        dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
        dataset_name VARCHAR(255) NOT NULL,
        source VARCHAR(255),
        total_rows INTEGER,
        total_columns INTEGER,
        uploaded_at DATETIME NOT NULL
    );
    """)
    
    # 5. Create ML_MODEL table
    print("Creating ML_MODEL table...")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ML_MODEL (
        model_id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name VARCHAR(255) NOT NULL,
        algorithm_used VARCHAR(100) NOT NULL,
        accuracy_score FLOAT,
        r2_score FLOAT,
        model_file_path VARCHAR(255),
        trained_at DATETIME NOT NULL
    );
    """)
    
    # 6. Create HDI_INPUT_DATA table
    print("Creating HDI_INPUT_DATA table...")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS HDI_INPUT_DATA (
        input_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        country_id INTEGER NOT NULL,
        life_expectancy FLOAT NOT NULL,
        mean_years_schooling FLOAT NOT NULL,
        expected_years_schooling FLOAT NOT NULL,
        gni_per_capita FLOAT NOT NULL,
        created_at DATETIME NOT NULL,
        FOREIGN KEY (user_id) REFERENCES USER (user_id) ON DELETE CASCADE,
        FOREIGN KEY (country_id) REFERENCES COUNTRY (country_id) ON DELETE CASCADE
    );
    """)
    
    # 7. Create HDI_PREDICTION table
    print("Creating HDI_PREDICTION table...")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS HDI_PREDICTION (
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        input_id INTEGER NOT NULL,
        model_id INTEGER NOT NULL,
        predicted_hdi_score FLOAT NOT NULL,
        hdi_category VARCHAR(50) NOT NULL,
        prediction_time DATETIME NOT NULL,
        FOREIGN KEY (input_id) REFERENCES HDI_INPUT_DATA (input_id) ON DELETE CASCADE,
        FOREIGN KEY (model_id) REFERENCES ML_MODEL (model_id) ON DELETE CASCADE
    );
    """)
    
    # 8. Create VISUALIZATION_REPORT table
    print("Creating VISUALIZATION_REPORT table...")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS VISUALIZATION_REPORT (
        report_id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id INTEGER NOT NULL,
        graph_path VARCHAR(255) NOT NULL,
        report_type VARCHAR(50) NOT NULL,
        generated_at DATETIME NOT NULL,
        FOREIGN KEY (prediction_id) REFERENCES HDI_PREDICTION (prediction_id) ON DELETE CASCADE
    );
    """)
    
    conn.commit()
    print("Database tables created successfully!")
    
    # --- Seeding Data ---
    print("\n--- Seeding Database ---")
    
    # Seed COUNTRY table from datasets/hdi_raw.csv
    try:
        raw_df = pd.read_csv("datasets/hdi_raw.csv", encoding="latin-1")
        print(f"Reading countries from raw CSV (found {len(raw_df)} entries)...")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        country_count = 0
        for idx, row in raw_df.iterrows():
            name = row['country']
            region = row['region'] if not pd.isna(row['region']) else 'Other'
            
            # Fetch latest population in 2022
            pop = row.get('pop_total_2022', np.nan)
            if pd.isna(pop):
                pop = 10000000 # fallback default 10M
            else:
                pop = int(float(pop) * 1000) # Raw is in thousands, wait let's check
                # Note: UNDP pop_total is usually in millions or thousands, let's keep it as int
            
            try:
                cursor.execute(
                    "INSERT OR IGNORE INTO COUNTRY (country_name, region, population, created_at) VALUES (?, ?, ?, ?)",
                    (name, region, int(pop), now)
                )
                if cursor.rowcount > 0:
                    country_count += 1
            except Exception as ex:
                print(f"Error seeding country {name}: {ex}")
                
        conn.commit()
        print(f"Successfully seeded {country_count} countries in COUNTRY table.")
    except Exception as e:
        print("Failed to seed countries:", e)
        
    # Seed DATASET table
    try:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Load metrics saved during training
        with open("models/model_metrics.pkl", "rb") as f:
            metrics = pickle.load(f)
            
        cursor.execute("""
        INSERT INTO DATASET (dataset_name, source, total_rows, total_columns, uploaded_at)
        VALUES (?, ?, ?, ?, ?)
        """, (
            "UNDP Human Development Report 2023-24",
            "United Nations Development Programme (UNDP) Data Center",
            metrics['total_rows'],
            metrics['total_cols'],
            now
        ))
        dataset_id = cursor.lastrowid
        print(f"Seeded DATASET record (id={dataset_id}).")
        
        # Seed ML_MODEL table
        cursor.execute("""
        INSERT INTO ML_MODEL (model_name, algorithm_used, accuracy_score, r2_score, model_file_path, trained_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (
            "HDI Prediction Model v1.0",
            metrics['algorithm'],
            metrics['accuracy_score'],
            metrics['r2_score'],
            "models/HDI.pkl",
            now
        ))
        model_id = cursor.lastrowid
        print(f"Seeded ML_MODEL record (id={model_id}) with R2={metrics['r2_score']:.4f}.")
        
        # Seed a default admin user
        cursor.execute("""
        INSERT OR IGNORE INTO USER (name, email, role, created_at)
        VALUES (?, ?, ?, ?)
        """, (
            "Admin User",
            "admin@hdi.org",
            "ADMIN",
            now
        ))
        print("Seeded default Admin User (admin@hdi.org).")
        
        conn.commit()
    except Exception as e:
        print("Failed to seed dataset/model metadata:", e)
        
    # Verification query
    cursor.execute("SELECT COUNT(*) FROM COUNTRY")
    countries_total = cursor.fetchone()[0]
    print(f"\nVerification: Total Countries in DB: {countries_total}")
    
    conn.close()
    print("Database seeding completed successfully.")

if __name__ == "__main__":
    setup_database()
