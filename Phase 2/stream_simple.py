import pandas as pd
import time

# Public dataset: Online Shoppers Purchasing Intention (UCI, 12,330 rows)
df = pd.read_csv("online_shoppers_intention.csv")

# Simulate a sensor sending live data: one row (session) every half second
for i, row in df.iterrows():
    print(i, row.to_dict())      # one "sensor reading"
    time.sleep(0.5)              # wait half a second, like a real device
