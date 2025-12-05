import pandas as pd

def verify_dip():
    print("🕵️ Auditing 'cleaned_history.csv'...")
    try:
        # Check standard local path first
        df = pd.read_csv('data/cleaned_history.csv')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    except FileNotFoundError:
        # Fallback for safety
        try:
            df = pd.read_csv('../data/cleaned_history.csv')
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        except:
            print("❌ File not found! Ensure you run this from the project root (bp2/).")
            return

    # Extract Hour
    df['hour'] = df['timestamp'].dt.hour
    
    # Calculate Average BP for Day vs Night
    # Day: 10 AM - 6 PM
    # Night: 1 AM - 4 AM
    day_bp = df[df['hour'].between(10, 18)]['systolic'].mean()
    night_bp = df[df['hour'].between(1, 4)]['systolic'].mean()
    
    print("\n📊 DATA AUDIT RESULTS")
    print(f"   Avg Day BP (10 AM - 6 PM):  {day_bp:.1f} mmHg")
    print(f"   Avg Night BP (1 AM - 4 AM): {night_bp:.1f} mmHg")
    print("-" * 30)
    
    diff = day_bp - night_bp
    
    if diff < 2:
        print("❌ FAILED: Night BP is same as Day. The 'Dip' logic is NOT applied.")
        print("   Reason: src/train_new.py is likely not using the new preprocessor.")
    else:
        print(f"✅ SUCCESS: Night BP is {diff:.1f} mmHg lower.")
        print("   The data is correct. If Dashboard is wrong, clear cache.")

if __name__ == "__main__":
    verify_dip()