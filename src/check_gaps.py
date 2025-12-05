import pandas as pd
from datetime import timedelta
# Reuse your existing fetcher to get the absolute latest data
from train_new import fetch_and_merge_data

def find_gaps():
    print("1. 🔌 Fetching latest data from database...")
    df = fetch_and_merge_data()
    
    # Ensure it's sorted
    df = df.sort_values('timestamp')
    
    # Calculate the time difference between consecutive rows
    # diff() calculates: Row(N) - Row(N-1)
    df['time_diff'] = df['timestamp'].diff()
    
    # Define a "Gap" (e.g., any break longer than 2 hours)
    GAP_THRESHOLD = timedelta(hours=2)
    
    # Filter for rows where the gap is huge
    gaps = df[df['time_diff'] > GAP_THRESHOLD].copy()
    
    print("\n" + "="*50)
    print(f"🔎 FOUND {len(gaps)} MAJOR DATA GAPS (> 2 Hours)")
    print("="*50)
    
    if gaps.empty:
        print("✅ Amazing! You have continuous data (no big gaps).")
    else:
        print(f"{'Start of Gap (Last Reading)':<30} | {'End of Gap (Next Reading)':<30} | {'Duration':<15}")
        print("-" * 80)
        
        for index, row in gaps.iterrows():
            # The 'end' of the gap is the current row's timestamp
            gap_end = row['timestamp']
            
            # The 'start' of the gap was the PREVIOUS row's timestamp
            # We can find it by subtracting the difference from the end
            gap_start = gap_end - row['time_diff']
            
            duration = str(row['time_diff']).replace(" days", "d")
            
            print(f"{str(gap_start):<30} | {str(gap_end):<30} | {duration:<15}")

if __name__ == "__main__":
    find_gaps()