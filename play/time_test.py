import datetime

start_datetime = datetime.datetime.now()
print(start_datetime)
print(f"开始时间: {start_datetime.strftime('%Y-%m-%d_%H:%M:%S')}")
i = 1
while True:
    i+=1
    if i > 10000000:
        break
print(datetime.datetime.now() - start_datetime)


import time
start_time = time.time()
print(start_time)
i = 1
while True:
    i+=1
    if i > 10000000:
        break
print(time.time() - start_time)

import pandas as pd
start_pd_time = pd.Timestamp.now()
print(start_pd_time)
i = 1
while True:
    i+=1
    if i > 10000000:
        break
print(pd.Timestamp.now() - start_pd_time)